"""Acquire Tushare CSI 2000 index and benchmark-linked ETF histories."""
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

INDEX = "932000.CSI"
PRICES = ["open", "high", "low", "close"]
REGULAR_TIMES = list(pd.date_range("2000-01-01 09:31", "2000-01-01 11:30", freq="min").strftime("%H:%M")) + list(
    pd.date_range("2000-01-01 13:01", "2000-01-01 15:00", freq="min").strftime("%H:%M"))


def clean_bars(raw, code, api, minute=False):
    """Preserve provider units and add explicit common-unit columns."""
    key = "trade_time" if minute else "trade_date"
    required = ["ts_code", key, *PRICES, "vol", "amount"]
    if not set(required).issubset(raw):
        raise ValueError(f"Missing fields: {sorted(set(required) - set(raw))}")
    if not raw.ts_code.eq(code).all():
        raise ValueError("API returned a different asset")
    x = raw.copy()
    x[key] = pd.to_datetime(x[key].astype(str), format=None if minute else "%Y%m%d", errors="coerce")
    for col in [*PRICES, "vol", "amount"]:
        x[col] = pd.to_numeric(x[col], errors="coerce")
    valid = x[key].notna() & np.isfinite(x[[*PRICES, "vol", "amount"]]).all(axis=1)
    valid &= x[PRICES].gt(0).all(axis=1) & x[["vol", "amount"]].ge(0).all(axis=1)
    valid &= x.high.ge(x[["open", "close", "low"]].max(axis=1)) & x.low.le(x[["open", "close", "high"]].min(axis=1))
    duplicates = x.duplicated(["ts_code", key], keep=False)
    bad = x.loc[~valid | duplicates].copy()
    bad["reason"] = np.where(duplicates.loc[bad.index], "duplicate_key", "invalid_time_ohlc_volume_or_amount")
    good = x.loc[valid & ~duplicates].sort_values(key).reset_index(drop=True)
    good["source"] = f"tushare.{api}"
    good["volume_shares"] = good.vol * (1 if minute else 100)
    good["amount_cny"] = good.amount * (1 if minute else 1000)
    return good, bad


def capped_range(fetch, start, end, cap):
    raw = fetch(start, end)
    if len(raw) < cap:
        return raw
    if start == end:
        raise ValueError("Row cap reached within one date")
    middle = start + pd.Timedelta(days=(end - start).days // 2)
    return pd.concat([capped_range(fetch, start, middle, cap),
                      capped_range(fetch, middle + pd.Timedelta(days=1), end, cap)], ignore_index=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--end", default=datetime.now(ZoneInfo("Asia/Shanghai")).date().isoformat())
    parser.add_argument("--token-file")
    parser.add_argument("--token-line", type=int)
    parser.add_argument("--refresh", action="store_true")
    args = parser.parse_args(argv)
    import tushare as ts
    pro = ts.pro_api(read_token(args.token_file, args.token_line), timeout=30)
    root, out = ROOT / "data/market/csi2000", ROOT / "results/csi2000_data"
    for folder in ["metadata", "cache", "daily", "minutes", "adjustments", "quality"]:
        (root / folder).mkdir(parents=True, exist_ok=True)
    out.mkdir(parents=True, exist_ok=True)
    now = datetime.now(ZoneInfo("Asia/Shanghai"))
    requests, failures, unavailable = [], [], []
    lock, last_call = threading.Lock(), [0.]

    def request(api, **params):
        for attempt in range(3):
            with lock:
                time.sleep(max(0., last_call[0] + .25 - time.monotonic()))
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

    index = request("index_basic", ts_code=INDEX, market="CSI")
    if len(index) != 1 or index.iloc[0].ts_code != INDEX:
        raise ValueError("CSI 2000 metadata missing or ambiguous")
    index.to_parquet(root / "metadata/index.parquet", index=False)
    etfs = request("etf_basic", index_code=INDEX)
    if etfs.empty or len(etfs) >= 5000 or etfs.ts_code.duplicated().any() or not etfs.index_code.eq(INDEX).all():
        raise ValueError("ETF metadata missing, capped, duplicated or wrong benchmark")
    etfs["enhanced_strategy"] = etfs.cname.str.contains("增强", na=False)
    etfs.to_parquet(root / "metadata/etfs.parquet", index=False)
    etfs.to_csv(out / "etfs.csv", index=False)
    base = pd.to_datetime(str(index.iloc[0].base_date), format="%Y%m%d")
    published = pd.to_datetime(str(index.iloc[0].list_date), format="%Y%m%d")
    cal = request("trade_cal", exchange="SSE", start_date=f"{base:%Y%m%d}", end_date=pd.Timestamp(args.end).strftime("%Y%m%d"))
    dates = pd.to_datetime(cal.loc[cal.is_open.eq(1), "cal_date"].astype(str), format="%Y%m%d").sort_values()
    dates = dates.loc[(dates.dt.date < now.date()) | ((dates.dt.date == now.date()) & (now.hour >= 21))]
    if dates.empty:
        raise ValueError("No completed trading dates")
    deadline = dates.max()
    cal.to_csv(root / "metadata/calendar.csv", index=False)

    def cached_range(api, code, a, b, minute=False, cap=5000):
        def fetch(start, end):
            cache = root / "cache" / f"{api}_{code}_{start:%Y%m%d}_{end:%Y%m%d}.parquet"
            if cache.exists() and not args.refresh:
                data = pd.read_parquet(cache)
                # Empty responses may be transient; do not make a missing range permanent.
                if not data.empty:
                    requests.append({"api": api, "cache": cache.name, "rows": len(data), "status": "cache"})
                    return data
            params = {"ts_code": code, "start_date": f"{start.date()} 00:00:00" if minute else f"{start:%Y%m%d}",
                      "end_date": f"{end.date()} 23:59:59" if minute else f"{end:%Y%m%d}"}
            if minute:
                params["freq"] = "1min"
            data = request(api, **params)
            if len(data) < cap:
                data.to_parquet(cache, index=False)
            return data
        return capped_range(fetch, a, b, cap)

    # A single permission probe avoids failing every index minute block.
    try:
        probe = request("idx_mins", ts_code=INDEX, freq="1min", start_date=f"{deadline.date()} 00:00:00", end_date=f"{deadline.date()} 23:59:59")
        probe.to_parquet(root / "metadata/index_minute_probe.parquet", index=False)
        index_minutes = not probe.empty
        if not index_minutes:
            unavailable.append({"asset": INDEX, "api": "idx_mins", "reason": "No rows returned for latest completed date"})
    except RuntimeError as exc:
        index_minutes = False
        unavailable.append({"asset": INDEX, "api": "idx_mins", "reason": error_text(exc)})

    def acquire(code, name, kind, listed, delisted=None):
        start = base if kind == "index" else listed
        end = min(deadline, delisted) if delisted is not None else deadline
        if start > end:
            return {"ts_code": code, "name": name, "kind": kind, "status": "not_yet_listed"}
        daily_api, minute_api = ("index_daily", "idx_mins") if kind == "index" else ("fund_daily", "etf_mins")
        raw = cached_range(daily_api, code, start, end)
        daily, bad_daily = clean_bars(raw, code, daily_api)
        daily["pre_publication_history"] = daily.trade_date.lt(published) if kind == "index" else False
        daily.to_parquet(root / f"daily/{code}.parquet", index=False)
        bad_daily.to_parquet(root / f"quality/{code}_invalid_daily.parquet", index=False)
        expected = dates.loc[dates.between(start, end)]
        daily_missing = sorted(set(expected) - set(daily.trade_date))
        minute_parts, invalid_parts = [], []
        if kind == "etf" or index_minutes:
            for a in pd.date_range(max(start, published) if kind == "index" else start, end, freq="28D"):
                b = min(a + pd.Timedelta(days=27), end)
                try:
                    raw = cached_range(minute_api, code, a, b, minute=True, cap=8000)
                    good, bad = clean_bars(raw, code, minute_api, minute=True)
                    if not good.trade_time.between(a, b + pd.Timedelta(days=1) - pd.Timedelta(seconds=1)).all():
                        raise ValueError("Minute API returned dates outside requested range")
                    minute_parts.append(good); invalid_parts.append(bad)
                except Exception as exc:
                    failures.append({"ts_code": code, "api": minute_api, "start": str(a.date()), "end": str(b.date()), "error": error_text(exc)})
        minute = pd.concat(minute_parts, ignore_index=True) if minute_parts else pd.DataFrame(columns=["ts_code", "trade_time", *PRICES, "vol", "amount", "volume_shares", "amount_cny", "source"])
        if minute.duplicated(["ts_code", "trade_time"]).any():
            raise ValueError("Overlapping minute keys")
        minute["trade_time"] = pd.to_datetime(minute.trade_time)
        minute = minute.sort_values("trade_time")
        minute["trade_date"] = pd.to_datetime(minute.trade_time).dt.normalize()
        minute["regular_session"] = pd.to_datetime(minute.trade_time).dt.strftime("%H:%M").isin(REGULAR_TIMES)
        minute.to_parquet(root / f"minutes/{code}_1min.parquet", index=False)
        invalid = pd.concat(invalid_parts, ignore_index=True) if invalid_parts else pd.DataFrame()
        invalid.to_parquet(root / f"quality/{code}_invalid_minutes.parquet", index=False)
        observed = minute.groupby("trade_date").agg(rows=("trade_time", "size"), regular_rows=("regular_session", "sum"))
        sessions = pd.DataFrame({"trade_date": expected}).merge(observed, on="trade_date", how="left").fillna({"rows": 0, "regular_rows": 0})
        sessions.to_parquet(root / f"quality/{code}_sessions.parquet", index=False)
        if kind == "etf":
            factors = cached_range("fund_adj", code, start, end, cap=2000)
            factors.to_parquet(root / f"adjustments/{code}.parquet", index=False)
        else:
            factors = pd.DataFrame()
        return {"ts_code": code, "name": name, "kind": kind, "daily_rows": len(daily),
                "daily_start": str(daily.trade_date.min().date()) if len(daily) else None,
                "daily_end": str(daily.trade_date.max().date()) if len(daily) else None,
                "minute_rows": len(minute), "minute_start": str(minute.trade_time.min()) if len(minute) else None,
                "minute_end": str(minute.trade_time.max()) if len(minute) else None,
                "daily_missing_dates": [str(d.date()) for d in daily_missing], "regular_complete_days": int(sessions.regular_rows.eq(240).sum()),
                "minute_missing_days": int(sessions.rows.eq(0).sum()) if kind == "etf" or index_minutes else None,
                "minute_incomplete_days": int(sessions.regular_rows.ne(240).sum()) if kind == "etf" or index_minutes else None,
                "invalid_daily_rows": len(bad_daily), "invalid_minute_rows": len(invalid),
                "zero_volume_minutes": int(minute.vol.eq(0).sum()), "adjustment_rows": len(factors)}

    assets = [(INDEX, str(index.iloc[0]["name"]), "index", published, None)]
    for row in etfs.itertuples(index=False):
        assets.append((row.ts_code, row.csname, "etf", pd.to_datetime(row.list_date, format="%Y%m%d"), None))
    coverage = []
    with ThreadPoolExecutor(max_workers=3) as pool:
        work = {pool.submit(acquire, *asset): asset[0] for asset in assets}
        for i, future in enumerate(as_completed(work), 1):
            code = work[future]
            try:
                item = future.result(); coverage.append(item)
                print(f"Assets {i}/{len(work)}: {code}, daily={item.get('daily_rows', 0):,}, minute={item.get('minute_rows', 0):,}", flush=True)
            except Exception as exc:
                failures.append({"ts_code": code, "error": error_text(exc)})
                print(f"Assets {i}/{len(work)}: {code}, failed: {error_text(exc)}", flush=True)
    coverage.sort(key=lambda row: row["ts_code"])
    gaps = any(row.get("daily_missing_dates") or row.get("minute_incomplete_days") or row.get("invalid_daily_rows") or row.get("invalid_minute_rows") for row in coverage)
    status = "partial" if failures or gaps else "available_data_complete"
    receipt = {"status": status, "retrieved_at": now.isoformat(), "completed_at": datetime.now(ZoneInfo("Asia/Shanghai")).isoformat(),
               "latest_completed_trade_date": str(deadline.date()), "index": INDEX, "index_publication_date": str(published.date()),
               "etf_scope": "Tushare etf_basic snapshot with benchmark 932000.CSI; includes enhanced strategies; not a point-in-time historical universe",
               "tushare_version": ts.__version__, "coverage": coverage, "unavailable": unavailable, "failures": failures,
               "units": {"daily": "vol in lots, amount in 1,000 CNY; added shares=vol*100, CNY=amount*1000", "minute": "vol in shares, amount in CNY; raw values unchanged"},
               "interpretation": "Index history before publication is back-calculated, not tradable. Spot index/ETF data have no derivative open interest or bid/ask. ETF prices remain unadjusted; factors stored separately.",
               "sources": {"index_metadata": "https://tushare.pro/document/2?doc_id=94", "index_daily": "https://tushare.pro/document/2?doc_id=95",
                           "index_minutes": "https://tushare.pro/document/2?doc_id=419", "etfs": "https://tushare.pro/document/2?doc_id=385",
                           "etf_daily": "https://tushare.pro/document/2?doc_id=127", "etf_minutes": "https://tushare.pro/document/2?doc_id=387", "fund_adj": "https://tushare.pro/document/2?doc_id=199"},
               "requests": requests}
    (root / "manifest.json").write_text(json.dumps(receipt, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    (out / "provenance.json").write_text(json.dumps({k: v for k, v in receipt.items() if k != "requests"}, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    table = pd.DataFrame(coverage)
    table.drop(columns=["daily_missing_dates"], errors="ignore").to_csv(out / "coverage.csv", index=False)
    report = f"# 中证2000与相关ETF行情\n\n采集状态：**{status}**；最近完成交易日 {deadline.date()}；来源均为 Tushare。\n\n"
    etf_coverage = table.loc[table.kind.eq("etf")]
    report += f"本次保存指数完整OHLC日线 **{int(table.loc[table.kind.eq('index'), 'daily_rows'].sum()):,}** 条、{len(etf_coverage)}只ETF日线 **{int(etf_coverage.daily_rows.sum()):,}** 条及一分钟 **{int(etf_coverage.minute_rows.sum()):,}** 条；ETF复权因子 **{int(etf_coverage.adjustment_rows.sum()):,}** 条。\n\n"
    report += f"下载失败片段 {len(failures)} 个，ETF完整规则分钟交易日 {int(etf_coverage.regular_complete_days.sum()):,} 个；缺日线日期 {sum(len(x['daily_missing_dates']) for x in coverage)} 个、隔离日线 {int(table.invalid_daily_rows.sum())} 条。不可用接口与源数据缺口保留，详见质量报告。\n\n"
    report += table[["ts_code", "name", "kind", "daily_rows", "daily_start", "daily_end", "minute_rows", "minute_start", "minute_end"]].to_markdown(index=False) + "\n\n"
    report += f"中证2000指数 {INDEX} 于 {published.date()} 发布，发布以前的日线是回溯计算历史。ETF采用本次基础资料中基准指数为中证2000的产品名单，包含增强策略ETF；不能把现有名单当作过去每个日期均已可选的投资范围。\n\n"
    report += "日线原始成交量单位为手、金额为千元；分钟分别为股、元。保留原字段并增加 `volume_shares` 与 `amount_cny`。ETF保留未复权报价，复权因子单独存储。数据没有bid/ask或期权持仓量；指数不是可直接交易的资产。\n\n"
    report += "分钟保留09:30快照并标记规则交易网格（09:31–11:30、13:01–15:00，共240根），缺失和无效数据不填补。原始缓存与Parquet存于本地 `data/market/csi2000/`，不纳入Git。范围、失败和不可用接口见[来源记录](provenance.json)；验证结果见[质量报告](quality.md)。\n\n"
    report += "不可用接口：\n\n" + ("\n".join(f"- {row['asset']} / {row['api']}：{row['reason']}" for row in unavailable) or "无") + "\n\n"
    report += '```bash\npython scripts/update_csi2000_data.py --token-file "D:/Python/tushare token.txt" --token-line 1\npython scripts/verify_csi2000_data.py\n```\n\n默认复用非空历史缓存，空响应重新请求；`--refresh` 重拉。available_data_complete仅表示可访问数据的请求及网格完成，不表示指数分钟也已取得。partial可能包含源数据缺失，并不等于全部下载失败，详见来源和质量记录。\n'
    (out / "report.md").write_text(report, encoding="utf-8")
    print(f"CSI 2000 acquisition: {status}; unavailable={len(unavailable)}, failures={len(failures)}", flush=True)
    if status == "partial":
        raise SystemExit("Partial acquisition: inspect provenance and quality before research")


if __name__ == "__main__":
    main()
