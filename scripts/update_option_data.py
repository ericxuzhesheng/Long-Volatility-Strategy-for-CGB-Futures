"""Tushare CFFEX option daily chains and causally selected 1-minute histories."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
import json
from pathlib import Path
import sys
import threading
import time
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.update_minute_data import error_text, read_token

PRODUCTS = ["IO", "HO", "MO"]
PRICES = ["open", "high", "low", "close"]
REGULAR_TIMES = list(pd.date_range("2000-01-01 09:31", "2000-01-01 11:30", freq="min").strftime("%H:%M")) + list(
    pd.date_range("2000-01-01 13:01", "2000-01-01 15:00", freq="min").strftime("%H:%M"))


def clean_bars(raw, minute=False, contract=None):
    """Keep zero quotes explicitly; quarantine malformed OHLC and duplicate keys."""
    x = raw.copy()
    time_column = "trade_time" if minute else "trade_date"
    required = ["ts_code", time_column, *PRICES, "vol", "oi"]
    if not set(required).issubset(x):
        raise ValueError(f"Missing option fields: {sorted(set(required) - set(x))}")
    if contract and not x.ts_code.eq(contract).all():
        raise ValueError("Minute API returned a different option contract")
    x[time_column] = pd.to_datetime(x[time_column].astype(str), errors="coerce", format=None if minute else "%Y%m%d")
    for column in [*PRICES, "vol", "oi"]:
        x[column] = pd.to_numeric(x[column], errors="coerce")
    valid = x[time_column].notna() & x.ts_code.str.match(r"^(IO|HO|MO)\d{4}-[CP]-\d+\.CFX$", na=False)
    valid &= np.isfinite(x[[*PRICES, "vol", "oi"]]).all(axis=1) & x[[*PRICES, "vol", "oi"]].ge(0).all(axis=1)
    valid &= x.high.ge(x[["open", "close", "low"]].max(axis=1)) & x.low.le(x[["open", "close", "high"]].min(axis=1))
    duplicate = x.duplicated(["ts_code", time_column], keep=False)
    bad = x.loc[~valid | duplicate].copy()
    bad["reason"] = np.where(duplicate.loc[bad.index], "duplicate_key", "invalid_time_ohlc_volume_or_oi")
    good = x.loc[valid & ~duplicate].copy()
    good["product"] = good.ts_code.str.extract(r"^([A-Z]+)")[0]
    good["source"] = "tushare.opt_mins" if minute else "tushare.opt_daily"
    good["zero_price"] = good[PRICES].eq(0).any(axis=1)
    return good.sort_values(["ts_code", time_column]).reset_index(drop=True), bad


def select_minutes(daily, contracts, open_dates, start, end, top_n=1):
    """Previous open date volume ranks, within product and call/put; no forward fill."""
    dates = pd.Series(pd.DatetimeIndex(open_dates).sort_values())
    next_day = pd.DataFrame({"selected_from": dates.iloc[:-1].to_numpy(), "trade_date": dates.iloc[1:].to_numpy()})
    x = daily.rename(columns={"trade_date": "selected_from", "vol": "previous_volume", "oi": "previous_open_interest"})
    x = x.merge(next_day, on="selected_from", how="inner").merge(contracts, on="ts_code", how="left", validate="many_to_one", suffixes=("", "_contract"))
    if x.call_put.isna().any():
        raise ValueError("Daily observations have no matching option metadata")
    x = x.loc[x.trade_date.between(pd.Timestamp(start), pd.Timestamp(end)) & x.previous_volume.gt(0)
              & ~x.zero_price & x.trade_date.ge(x.list_date) & x.trade_date.le(x.delist_date)].copy()
    x = x.sort_values(["trade_date", "product", "call_put", "previous_volume", "previous_open_interest", "ts_code"],
                      ascending=[True, True, True, False, False, True])
    x = x.groupby(["trade_date", "product", "call_put"], sort=False).head(top_n)
    return x[["trade_date", "selected_from", "product", "call_put", "ts_code", "exercise_price", "maturity_date",
              "previous_volume", "previous_open_interest"]].reset_index(drop=True)


def capped_daily(fetch, start, end):
    """Split a range if it hits the documented 15,000-row cap."""
    raw = fetch(start, end)
    if len(raw) < 15000:
        return raw
    if start == end:
        raise ValueError("Daily row cap reached within one date")
    midpoint = start + pd.Timedelta(days=(end - start).days // 2)
    return pd.concat([capped_daily(fetch, start, midpoint), capped_daily(fetch, midpoint + pd.Timedelta(days=1), end)], ignore_index=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start", default="2019-12-23", help="Daily full-chain start")
    parser.add_argument("--minute-start", default="2023-04-21")
    parser.add_argument("--end", default=datetime.now(ZoneInfo("Asia/Shanghai")).date().isoformat())
    parser.add_argument("--top-n", type=int, default=1, help="Previous-volume leaders per product and call/put")
    parser.add_argument("--token-file")
    parser.add_argument("--token-line", type=int)
    parser.add_argument("--refresh", action="store_true")
    args = parser.parse_args(argv)
    start, minute_start, end = map(pd.Timestamp, [args.start, args.minute_start, args.end])
    if not start <= minute_start <= end or args.top_n < 1:
        parser.error("Need start <= minute-start <= end and top-n >= 1")
    import tushare as ts
    pro = ts.pro_api(read_token(args.token_file, args.token_line), timeout=30)
    root = ROOT / "data/market/options"; out = ROOT / "results/option_data"
    for folder in ["metadata", "cache/daily", "cache/minutes", "daily", "minutes", "quality"]:
        (root / folder).mkdir(parents=True, exist_ok=True)
    out.mkdir(parents=True, exist_ok=True)
    now = datetime.now(ZoneInfo("Asia/Shanghai"))
    requests = []; failures = []; lock = threading.Lock(); last_call = [0.]

    def request(api, **params):
        for attempt in range(3):
            with lock:
                time.sleep(max(0., last_call[0] + .22 - time.monotonic()))
                last_call[0] = time.monotonic()
            try:
                data = getattr(pro, api)(**params)
                requests.append({"api": api, "params": params, "rows": len(data), "status": "ok"})
                return data
            except Exception as exc:
                message = error_text(exc)
                if attempt < 2 and any(w in message.lower() for w in ["timeout", "connection", "429", "502", "503", "504"]):
                    time.sleep(1 + attempt)
                    continue
                requests.append({"api": api, "params": params, "status": "error", "error": message})
                raise RuntimeError(message) from None

    basic = request("opt_basic", exchange="CFFEX")
    basic.to_parquet(root / "metadata/contracts_raw.parquet", index=False)
    contracts = basic.loc[basic.ts_code.str.match(r"^(IO|HO|MO)\d{4}-[CP]-\d+\.CFX$", na=False)].copy()
    if contracts.ts_code.duplicated().any():
        raise ValueError("Duplicate option metadata")
    for col in ["list_date", "delist_date", "maturity_date"]:
        contracts[col] = pd.to_datetime(contracts[col].astype(str), format="%Y%m%d", errors="raise")
    contracts.to_parquet(root / "metadata/contracts.parquet", index=False)
    cal = request("trade_cal", exchange="CFFEX", start_date=(start - pd.Timedelta(days=10)).strftime("%Y%m%d"), end_date=end.strftime("%Y%m%d"))
    dates = pd.to_datetime(cal.loc[cal.is_open.eq(1), "cal_date"].astype(str), format="%Y%m%d").sort_values()
    dates = dates.loc[(dates.dt.date < now.date()) | ((dates.dt.date == now.date()) & (now.hour >= 16))]
    if dates.empty:
        raise ValueError("No completed trading dates")
    deadline = dates.max(); cal.to_csv(root / "metadata/calendar.csv", index=False)

    def fetch_daily(a, b):
        cache = root / "cache/daily" / f"CFFEX_{a:%Y%m%d}_{b:%Y%m%d}.parquet"
        if cache.exists() and not args.refresh:
            raw = pd.read_parquet(cache)
            requests.append({"api": "opt_daily", "cache": cache.name, "rows": len(raw), "status": "cache"})
            return raw
        raw = request("opt_daily", exchange="CFFEX", start_date=a.strftime("%Y%m%d"), end_date=b.strftime("%Y%m%d"))
        if len(raw) < 15000:
            raw.to_parquet(cache, index=False)
        return raw

    blocks = [(a, min(a + pd.Timedelta(days=13), deadline)) for a in pd.date_range(start, deadline, freq="14D")]
    daily_parts = []
    with ThreadPoolExecutor(max_workers=3) as pool:
        work = {pool.submit(capped_daily, fetch_daily, a, b): (a, b) for a, b in blocks}
        for i, future in enumerate(as_completed(work), 1):
            a, b = work[future]
            try:
                daily_parts.append(future.result())
            except Exception as exc:
                failures.append({"frequency": "daily", "start": str(a.date()), "end": str(b.date()), "error": error_text(exc)})
            if i % 20 == 0 or i == len(work):
                print(f"Daily blocks {i}/{len(work)}", flush=True)
    if not daily_parts:
        raise ValueError("No daily option data obtained")
    daily, rejected = clean_bars(pd.concat(daily_parts, ignore_index=True))
    rejected.to_parquet(root / "quality/invalid_daily.parquet", index=False)
    for product in PRODUCTS:
        daily.loc[daily["product"].eq(product)].to_parquet(root / f"daily/{product}.parquet", index=False)
    selection = select_minutes(daily, contracts, dates, minute_start, deadline, args.top_n)
    selection.to_parquet(root / "metadata/minute_selection.parquet", index=False)
    print(f"Daily clean rows: {len(daily):,}; selected contract-dates: {len(selection):,}; latest date {deadline.date()}", flush=True)

    def fetch_minutes(contract, span):
        parts = []; invalid = []
        for a in pd.date_range(span["min"], span["max"], freq="28D"):
            b = min(a + pd.Timedelta(days=27), span["max"])
            cache = root / "cache/minutes" / f"{contract}_{a:%Y%m%d}_{b:%Y%m%d}.parquet"
            try:
                if cache.exists() and not args.refresh:
                    raw = pd.read_parquet(cache)
                    requests.append({"api": "opt_mins", "cache": cache.name, "rows": len(raw), "status": "cache"})
                else:
                    raw = request("opt_mins", ts_code=contract, freq="1min", start_date=f"{a.date()} 00:00:00", end_date=f"{b.date()} 23:59:59")
                    if len(raw) >= 8000:
                        raise ValueError("Minute row cap reached")
                    raw.to_parquet(cache, index=False)
                good, bad = clean_bars(raw, minute=True, contract=contract)
                good["trade_date"] = good.trade_time.dt.normalize()
                # Retain only dates selected using the previous day's chain.
                good = good.merge(selection.loc[selection.ts_code.eq(contract), ["trade_date", "ts_code", "selected_from"]], on=["trade_date", "ts_code"], how="inner")
                parts.append(good); invalid.append(bad)
            except Exception as exc:
                failures.append({"frequency": "1min", "contract": contract, "start": str(a.date()), "end": str(b.date()), "error": error_text(exc)})
        return parts, invalid

    minute_parts = []; minute_invalid = []
    spans = selection.groupby("ts_code").trade_date.agg(["min", "max"])
    with ThreadPoolExecutor(max_workers=3) as pool:
        work = {pool.submit(fetch_minutes, contract, span): contract for contract, span in spans.iterrows()}
        for i, future in enumerate(as_completed(work), 1):
            parts, bad = future.result(); minute_parts.extend(parts); minute_invalid.extend(bad)
            if i % 25 == 0 or i == len(work):
                print(f"Minute contracts {i}/{len(work)}", flush=True)
    minute = pd.concat(minute_parts, ignore_index=True) if minute_parts else pd.DataFrame(columns=["product", "trade_time", "ts_code", "trade_date", "zero_price", "vol"])
    if minute.duplicated(["ts_code", "trade_time"]).any():
        raise ValueError("Overlapping minute cache keys")
    pd.concat(minute_invalid, ignore_index=True).to_parquet(root / "quality/invalid_minutes.parquet", index=False)
    minute["regular_session"] = minute.trade_time.dt.strftime("%H:%M").isin(REGULAR_TIMES)
    observed = minute.groupby(["ts_code", "trade_date"]).agg(rows=("trade_time", "size"), regular_rows=("regular_session", "sum"))
    quality = selection.merge(observed, on=["ts_code", "trade_date"], how="left")
    quality[["rows", "regular_rows"]] = quality[["rows", "regular_rows"]].fillna(0).astype(int)
    quality["complete_regular_grid"] = quality.regular_rows.eq(240)
    quality.to_parquet(root / "quality/minute_sessions.parquet", index=False)
    coverage = []
    for product in PRODUCTS:
        d = daily.loc[daily["product"].eq(product)]; m = minute.loc[minute["product"].eq(product)].sort_values(["trade_time", "ts_code"])
        m.to_parquet(root / f"minutes/{product}_selected_1min.parquet", index=False)
        q = quality.loc[quality["product"].eq(product)]
        coverage.append({"product": product, "daily_rows": len(d), "daily_contracts": d.ts_code.nunique(), "daily_start": str(d.trade_date.min().date()), "daily_end": str(d.trade_date.max().date()),
                         "minute_rows": len(m), "minute_contracts": m.ts_code.nunique(), "minute_start": str(m.trade_time.min()), "minute_end": str(m.trade_time.max()),
                         "selected_contract_dates": len(q), "complete_contract_dates": int(q.complete_regular_grid.sum()), "missing_contract_dates": int(q.rows.eq(0).sum()),
                         "zero_volume_minutes": int(m.vol.eq(0).sum()), "zero_price_minutes": int(m.zero_price.sum())})
    daily_dates = set(daily.trade_date)
    missing_daily = [str(d.date()) for d in dates if d >= start and d not in daily_dates]
    status = "complete" if not failures and not missing_daily and quality.complete_regular_grid.all() and len(minute) else "partial"
    receipt = {"status": status, "retrieved_at": now.isoformat(), "frequency": ["daily", "1min"], "latest_completed_trade_date": str(deadline.date()),
               "daily_scope": "all returned CFFEX IO/HO/MO contracts, including expired contracts", "minute_scope": f"previous open-date volume top {args.top_n} per product and call/put; positive quotes and volume; target-date listed; not full chain or matched straddles",
               "requested_daily_start": str(start.date()), "requested_minute_start": str(minute_start.date()), "requested_end": str(end.date()), "tushare_version": ts.__version__,
               "sources": {"contracts": "https://tushare.pro/document/2?doc_id=158", "daily": "https://tushare.pro/document/2?doc_id=159", "minute": "https://tushare.pro/document/2?doc_id=341"},
               "coverage": coverage, "invalid_daily_rows": len(rejected), "invalid_minute_rows": sum(len(x) for x in minute_invalid), "missing_daily_dates": missing_daily, "failures": failures,
               "amount_units": "opt_daily documents 10,000 CNY; opt_mins unit unspecified in documentation; preserved without conversion", "interpretation": "observed option OHLC, not bid/ask or guaranteed executable premiums; cannot stand in for Treasury-futures options", "requests": requests}
    (root / "manifest.json").write_text(json.dumps(receipt, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    public = {k: v for k, v in receipt.items() if k != "requests"}
    (out / "provenance.json").write_text(json.dumps(public, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    pd.DataFrame(coverage).to_csv(out / "coverage.csv", index=False)
    text = "# Tushare 期权数据采集\n\n" + f"状态：**{status}**。最近完成交易日 {deadline.date()}。全部数据来自 Tushare，原始缓存、合约属性、逐日选择和质量明细保留在本地 `data/market/options/`，不纳入 Git。\n\n"
    text += pd.DataFrame(coverage).to_markdown(index=False) + "\n\n日线为 IO/HO/MO 历史全链；分钟按前一交易日成交量分别选择认购/认沽，不保证同一行权价，不是全链或完整跨式组合。零报价与零成交仍保留并标记。完整规则分钟网格为每日240根，09:30快照另有标记。OHLC没有bid/ask，不能视为实际买入卖出的成交价格。股指期权不能代替国债期货期权。\n\n"
    text += f"隔离日线 {len(rejected):,} 行、分钟 {sum(len(x) for x in minute_invalid):,} 行；缺日线日期 {len(missing_daily)} 个，失败片段 {len(failures)} 个。范围和失败见[采集记录](provenance.json)。\n\n"
    text += '运行 `python scripts/verify_option_data.py` 后生成[跨频质量报告](quality.md)及[验证记录](verification.json)。09:30 快照可能沿用前收盘，尤其零成交时不能当作实际开盘成交；质量报告分别核对包含快照与仅规则分钟的价格。\n\n'
    text += '```bash\npython scripts/update_option_data.py --token-file "D:/Python/tushare token.txt" --token-line 1\npython scripts/verify_option_data.py\n```\n\n`--minute-start` 可指定更早开始日，`--top-n` 可扩大每日样本。已完成缓存复用，`--refresh` 重拉。原四品种国债期货研究入口保持现有数据范围。\n'
    (out / "report.md").write_text(text, encoding="utf-8")
    print(pd.DataFrame(coverage).to_string(index=False), flush=True)
    print(f"Option acquisition status: {status}; failures={len(failures)}, missing daily dates={len(missing_daily)}", flush=True)
    if status != "complete":
        raise SystemExit("Partial option acquisition; inspect manifest and quality before research")


if __name__ == "__main__":
    main()
