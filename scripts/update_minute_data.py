"""Fetch concrete-contract 1-minute histories with Tushare and AKShare receipts."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
import json
import os
from pathlib import Path
import re
import sys
import threading
import time
from zoneinfo import ZoneInfo

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.minute_data import PRODUCTS, lagged_mapping, merge_sources, normalize, research_series, session_quality


def read_token(token_file=None, token_line=None):
    if token_file:
        lines = Path(token_file).read_text(encoding="utf-8-sig").splitlines()
        if token_line:
            lines = [lines[token_line - 1]]
        values = set(re.findall(r"(?<![A-Za-z0-9_])[A-Za-z0-9]{40,128}(?![A-Za-z0-9_])", "\n".join(lines)))
        if len(values) != 1:
            raise ValueError("Choose one credential with --token-line; token file is data, never executed")
        return values.pop()
    token = os.environ.get("TUSHARE_TOKEN", "").strip()
    if not token:
        raise ValueError("Set TUSHARE_TOKEN or pass a local --token-file")
    return token


def error_text(error):
    return re.sub(r"[A-Za-z0-9]{40,128}", "[credential redacted]", str(error))[:1000]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start", default="2023-04-21")
    parser.add_argument("--end", default=datetime.now(ZoneInfo("Asia/Shanghai")).date().isoformat())
    parser.add_argument("--products", nargs="+", choices=list(PRODUCTS), default=list(PRODUCTS))
    parser.add_argument("--token-file")
    parser.add_argument("--token-line", type=int)
    parser.add_argument("--refresh", action="store_true", help="Refetch completed historical chunks")
    args = parser.parse_args(argv)
    start, end = pd.Timestamp(args.start), pd.Timestamp(args.end)
    if start > end:
        parser.error("start must not be after end")
    import tushare as ts
    import akshare as ak
    token = read_token(args.token_file, args.token_line)
    pro = ts.pro_api(token, timeout=30)
    root = ROOT / "data" / "market"
    for folder in ["metadata", "cache/minutes", "raw/tushare", "raw/akshare", "quality", "research"]:
        (root / folder).mkdir(parents=True, exist_ok=True)
    receipts = []; lock = threading.Lock(); last_call = [0.]

    def request(api, fn, **params):
        for attempt in range(3):
            with lock:
                delay = max(0., last_call[0] + .20 - time.monotonic())
                if delay:
                    time.sleep(delay)
                last_call[0] = time.monotonic()
            try:
                data = fn(**params)
                receipts.append({"api": api, "params": params, "rows": len(data), "status": "ok"})
                return data
            except Exception as exc:
                message = error_text(exc)
                transient = any(w in message.lower() for w in ["timeout", "connection", "429", "502", "503", "504"])
                if transient and attempt < 2:
                    time.sleep(1 + attempt)
                    continue
                receipts.append({"api": api, "params": params, "status": "error", "error": message})
                raise RuntimeError(message) from None

    calendar = request("trade_cal", pro.trade_cal, exchange="CFFEX",
                       start_date=(start - pd.Timedelta(days=30)).strftime("%Y%m%d"), end_date=end.strftime("%Y%m%d"))
    calendar = calendar.sort_values("cal_date").reset_index(drop=True)
    now = datetime.now(ZoneInfo("Asia/Shanghai"))
    closed = calendar.loc[calendar.is_open.eq(1)].copy()
    dates = pd.to_datetime(closed.cal_date.astype(str), format="%Y%m%d")
    closed = closed.loc[(dates.dt.date < now.date()) | ((dates.dt.date == now.date()) & (now.hour >= 16))]
    if closed.empty:
        raise ValueError("No completed exchange trading day in requested interval")
    deadline = pd.to_datetime(closed.cal_date.astype(str), format="%Y%m%d").max()
    calendar = calendar.loc[calendar.cal_date.astype(str) <= deadline.strftime("%Y%m%d")]
    calendar.to_csv(root / "metadata/trading_calendar.csv", index=False)
    expected = pd.DatetimeIndex(pd.to_datetime(calendar.loc[calendar.is_open.eq(1), "cal_date"].astype(str), format="%Y%m%d"))
    expected = expected[(expected >= start) & (expected <= deadline)]
    contracts = request("fut_basic", pro.fut_basic, exchange="CFFEX", fut_type="1")
    contracts = contracts.loc[contracts.ts_code.str.fullmatch(r"(?:TS|TF|T|TL)\d{4}\.CFX")]
    contracts.to_csv(root / "metadata/contracts.csv", index=False)
    maps = {}
    for product in args.products:
        mapping = request("fut_mapping", pro.fut_mapping, ts_code=PRODUCTS[product],
                          start_date=(start - pd.Timedelta(days=30)).strftime("%Y%m%d"), end_date=deadline.strftime("%Y%m%d"))
        mapping.to_csv(root / f"metadata/mapping_{product}.csv", index=False)
        active = lagged_mapping(mapping, calendar, product)
        active = active.loc[active.trade_date.between(start, deadline)]
        if active.empty:
            raise ValueError(f"No valid concrete mappings for {product}")
        active.to_csv(root / f"metadata/effective_mapping_{product}.csv", index=False)
        maps[product] = active
    print(f"Latest completed CFFEX date: {deadline.date()}; requested start: {start.date()}", flush=True)

    def fetch_product(product):
        mapping = maps[product]; parts = []; daily_parts = []; invalid = []; failures = []
        groups = mapping.groupby("source_contract").trade_date.agg(["min", "max"])
        for contract, span in groups.iterrows():
            cursor = span["min"]; number = 0
            while cursor <= span["max"]:
                chunk_end = min(cursor + pd.Timedelta(days=27), span["max"])
                cache = root / "cache/minutes" / f"{contract}_{cursor:%Y%m%d}_{chunk_end:%Y%m%d}.parquet"
                try:
                    if cache.exists() and not args.refresh:
                        raw = pd.read_parquet(cache)
                        receipts.append({"api": "ft_mins", "contract": contract, "rows": len(raw), "status": "cache"})
                    else:
                        raw = request("ft_mins", pro.ft_mins, ts_code=contract, freq="1min",
                                      start_date=f"{cursor.date()} 00:00:00", end_date=f"{chunk_end.date()} 23:59:59")
                        if len(raw) >= 8000:
                            raise ValueError("Provider row cap reached; shorten this chunk")
                        raw.to_parquet(cache, index=False)
                    good, bad = normalize(raw, product, "tushare", contract)
                    parts.append(good); invalid.append(bad)
                except Exception as exc:
                    failures.append({"contract": contract, "start": str(cursor.date()), "end": str(chunk_end.date()), "error": error_text(exc)})
                    if "权限" in str(exc) or "permission" in str(exc).lower():
                        break
                number += 1; cursor = chunk_end + pd.Timedelta(days=1)
            daily_cache = root / "raw/tushare" / f"daily_{contract}.parquet"
            try:
                daily = request("fut_daily", pro.fut_daily, ts_code=contract,
                                start_date=(span["min"] - pd.Timedelta(days=180)).strftime("%Y%m%d"), end_date=deadline.strftime("%Y%m%d"))
                daily.to_parquet(daily_cache, index=False)
                daily_parts.append(daily)
            except Exception as exc:
                failures.append({"contract": contract, "daily_error": error_text(exc)})
            print(f"{product}: {contract}, {number} minute chunks", flush=True)
        primary = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=normalize(pd.DataFrame(), product, "tushare", groups.index[-1])[0].columns)
        primary = primary.drop_duplicates(["source_contract", "datetime"], keep="last")
        primary.to_parquet(root / f"raw/tushare/{product}_1min.parquet", index=False)
        current = str(mapping.iloc[-1].source_contract)
        secondary = primary.iloc[:0].copy()
        try:
            raw = request("futures_zh_minute_sina", ak.futures_zh_minute_sina, symbol=current.split(".")[0], period="1")
            raw.to_parquet(root / f"raw/akshare/{product}_latest_1min.parquet", index=False)
            secondary, bad = normalize(raw, product, "akshare", current)
            invalid.append(bad)
            raw_daily = request("futures_zh_daily_sina", ak.futures_zh_daily_sina, symbol=current.split(".")[0])
            raw_daily.to_parquet(root / f"raw/akshare/{product}_latest_daily.parquet", index=False)
        except Exception as exc:
            failures.append({"contract": current, "akshare_error": error_text(exc)})
        merged, crosscheck = merge_sources(primary, secondary)
        crosscheck.to_csv(root / f"quality/cross_source_{product}.csv", index=False)
        continuous = research_series(merged, mapping)
        continuous.to_parquet(root / f"research/{product}_1min.parquet", index=False)
        pd.concat(invalid, ignore_index=True).to_csv(root / f"quality/invalid_rows_{product}.csv", index=False)
        daily = pd.concat(daily_parts, ignore_index=True).drop_duplicates(["ts_code", "trade_date"])
        daily["trade_date"] = pd.to_datetime(daily.trade_date.astype(str), format="%Y%m%d")
        daily.sort_values(["ts_code", "trade_date"]).to_parquet(root / f"metadata/daily_{product}.parquet", index=False)
        quality = session_quality(continuous, expected)
        quality.to_csv(root / f"quality/sessions_{product}.csv", index=False)
        summary = {"product": product, "current_contract": current, "minute_rows": len(continuous),
                   "start": str(continuous.datetime.min()), "end": str(continuous.datetime.max()),
                   "expected_days": len(expected), "complete_days": int(quality.complete.sum()),
                   "missing_days": int(quality.rows.eq(0).sum()), "partial_days": int((quality.rows.gt(0) & ~quality.complete).sum()),
                   "tushare_rows": len(primary), "akshare_rows": len(secondary),
                   "cross_source_overlap": len(crosscheck),
                   "cross_source_max_price_difference": float(crosscheck.max_price_difference.max()) if not crosscheck.empty else None,
                   "rolls": int(continuous.roll_flag.sum()), "failed_segments": failures,
                   "latest_date_present": not continuous.empty and continuous.datetime.max().normalize() == deadline,
                   "latest_session_complete": bool(quality.loc[quality.date.eq(deadline), "complete"].all())}
        print(f"{product}: {len(continuous)} minute bars, {summary['complete_days']} complete dates; end {summary['end']}", flush=True)
        return summary

    summaries = []; failures = []
    with ThreadPoolExecutor(max_workers=3) as pool:
        work = {pool.submit(fetch_product, p): p for p in args.products}
        for future in as_completed(work):
            try:
                summaries.append(future.result())
            except Exception as exc:
                failures.append({"product": work[future], "error": error_text(exc)})
    manifest = {"retrieved_at": now.isoformat(), "frequency": "1min", "timezone": "Asia/Shanghai",
                "requested_start": str(start.date()), "requested_end": str(end.date()), "latest_completed_trade_date": str(deadline.date()),
                "mapping_policy": "previous trading day's mapping; never use same-day final dominant selection",
                "research_source_policy": "Tushare only; AKShare crosschecks, never fills missing bars",
                "minute_timestamp_policy": "provider labels retained; 09:30 auction snapshots stored raw, research grid 09:31-11:30/13:01-15:15",
                "sources": {"tushare": "https://tushare.pro/document/2?doc_id=313", "akshare": "https://akshare.akfamily.xyz/data/futures/futures.html"},
                "versions": {"tushare": ts.__version__, "akshare": ak.__version__},
                "products": sorted(summaries, key=lambda r: list(PRODUCTS).index(r["product"])), "product_errors": failures,
                "requests": receipts}
    (root / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    pd.DataFrame(summaries).drop(columns="failed_segments", errors="ignore").to_csv(root / "coverage.csv", index=False)
    if failures or not all(x["latest_date_present"] for x in summaries):
        raise SystemExit("Incomplete update; inspect data/market/manifest.json")
    print("Data acquisition finished; coverage.csv preserves all missing and partial dates.", flush=True)


if __name__ == "__main__":
    main()
