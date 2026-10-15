"""Independently audit CSI 2000/ETF source, units, dates and cross-frequency bars."""
from datetime import datetime
import json
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
PRICES = ["open", "high", "low", "close"]


def main():
    root, out = ROOT / "data/market/csi2000", ROOT / "results/csi2000_data"
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    catalog = pd.read_parquet(root / "metadata/etfs.parquet").set_index("ts_code")
    index = pd.read_parquet(root / "metadata/index.parquet").iloc[0]
    base, published = [pd.to_datetime(value, format="%Y%m%d") for value in [index.base_date, index.list_date]]
    deadline = pd.Timestamp(manifest["latest_completed_trade_date"])
    quality = []
    for row in manifest["coverage"]:
        code, kind = row["ts_code"], row["kind"]
        daily = pd.read_parquet(root / f"daily/{code}.parquet")
        minute = pd.read_parquet(root / f"minutes/{code}_1min.parquet")
        minute["trade_time"] = pd.to_datetime(minute.trade_time)
        assert len(daily) == row["daily_rows"] and len(minute) == row["minute_rows"]
        assert not daily.duplicated(["ts_code", "trade_date"]).any()
        assert not minute.duplicated(["ts_code", "trade_time"]).any()
        assert daily.ts_code.eq(code).all() and minute.ts_code.eq(code).all()
        daily_api, minute_api = ("index_daily", "idx_mins") if kind == "index" else ("fund_daily", "etf_mins")
        assert daily.source.eq(f"tushare.{daily_api}").all() and minute.source.eq(f"tushare.{minute_api}").all()
        for data, volume_scale, amount_scale in [(daily, 100, 1000), (minute, 1, 1)]:
            assert np.isfinite(data[PRICES + ["vol", "amount"]].to_numpy(dtype=float)).all()
            assert data[PRICES].gt(0).all(axis=None) and data[["vol", "amount"]].ge(0).all(axis=None)
            assert np.allclose(data.volume_shares.to_numpy(dtype=float), data.vol.to_numpy(dtype=float) * volume_scale)
            assert np.allclose(data.amount_cny.to_numpy(dtype=float), data.amount.to_numpy(dtype=float) * amount_scale)
        start = base if kind == "index" else pd.to_datetime(catalog.loc[code, "list_date"], format="%Y%m%d")
        assert daily.trade_date.between(start, deadline).all()
        assert minute.trade_date.between(start, deadline).all()
        assert minute.trade_date.equals(minute.trade_time.dt.normalize())
        assert minute.trade_time.dt.second.eq(0).all()
        assert minute.trade_time.dt.microsecond.eq(0).all()
        clock = minute.trade_time.dt.strftime("%H:%M")
        regular = clock.between("09:31", "11:30") | clock.between("13:01", "15:00")
        assert minute.regular_session.equals(regular)
        if kind == "index":
            assert daily.pre_publication_history.equals(daily.trade_date.lt(published))
            factors = pd.DataFrame()
        else:
            assert catalog.loc[code, "index_code"] == manifest["index"]
            assert not daily.pre_publication_history.any()
            factors = pd.read_parquet(root / f"adjustments/{code}.parquet")
            assert len(factors) == row["adjustment_rows"]
            assert factors.ts_code.eq(code).all() and not factors.duplicated(["ts_code", "trade_date"]).any()
            assert np.isfinite(factors.adj_factor).all() and factors.adj_factor.gt(0).all()
            factors["trade_date"] = pd.to_datetime(factors.trade_date.astype(str), format="%Y%m%d")
        sessions = pd.read_parquet(root / f"quality/{code}_sessions.parquet")
        observed = minute.groupby("trade_date").agg(rows=("trade_time", "size"), regular_rows=("regular_session", "sum"))
        checked = sessions.merge(observed, on="trade_date", how="left", suffixes=("_saved", "_observed")).fillna(0)
        assert checked.rows_saved.eq(checked.rows_observed).all()
        assert checked.regular_rows_saved.eq(checked.regular_rows_observed).all()
        assert checked.regular_rows_observed.le(240).all()
        if kind == "etf":
            assert int(checked.rows_observed.eq(0).sum()) == row["minute_missing_days"]
        stats = {"ts_code": code, "name": row["name"], "daily_rows": len(daily), "minute_rows": len(minute),
                 "daily_missing_days": len(row["daily_missing_dates"]), "invalid_daily_rows": row["invalid_daily_rows"],
                 "complete_regular_days": int(checked.regular_rows_observed.eq(240).sum()),
                 "missing_minute_days": row["minute_missing_days"],
                 "zero_volume_days": int(minute.groupby("trade_date").vol.sum().eq(0).sum()),
                 "minute_dates_without_daily": len(set(minute.trade_date) - set(daily.trade_date)),
                 "adjustment_missing_daily_dates": len(set(daily.trade_date) - set(factors.trade_date)) if kind == "etf" else None,
                 "compared_dates": 0, "ohlc_mismatch_dates": 0, "close_mismatch_dates": 0, "max_close_diff": 0.,
                 "volume_mismatch_dates": 0, "max_volume_shares_diff": 0., "max_amount_cny_diff": 0.}
        if len(minute):
            aggregate = minute.groupby("trade_date").agg(open=("open", "first"), high=("high", "max"), low=("low", "min"),
                                                        close=("close", "last"), volume_shares=("volume_shares", "sum"), amount_cny=("amount_cny", "sum"))
            comparison = aggregate.merge(daily, on="trade_date", suffixes=("_minute", "_daily"), how="inner", validate="one_to_one")
            differences = {col: (comparison[f"{col}_minute"] - comparison[f"{col}_daily"]).abs() for col in PRICES + ["volume_shares", "amount_cny"]}
            for col, values in differences.items():
                comparison[f"{col}_absolute_diff"] = values
            comparison.to_parquet(root / f"quality/{code}_minute_daily.parquet", index=False)
            stats.update(compared_dates=len(comparison), ohlc_mismatch_dates=int(pd.DataFrame({col: differences[col] for col in PRICES}).gt(1e-8).any(axis=1).sum()),
                         close_mismatch_dates=int(differences["close"].gt(1e-8).sum()), max_close_diff=float(differences["close"].max()),
                         volume_mismatch_dates=int(differences["volume_shares"].gt(.01).sum()), max_volume_shares_diff=float(differences["volume_shares"].max()),
                         max_amount_cny_diff=float(differences["amount_cny"].max()))
        quality.append(stats)
    table = pd.DataFrame(quality)
    table.to_csv(out / "quality_summary.csv", index=False)
    receipt = {"status": "passed", "verified_at": datetime.now(ZoneInfo("Asia/Shanghai")).isoformat(),
               "acquisition_status": manifest["status"], "assets": len(quality), "daily_rows": int(table.daily_rows.sum()),
               "minute_rows": int(table.minute_rows.sum()), "invalid_daily_rows": int(table.invalid_daily_rows.sum()),
               "index_minute_unavailable": any(x["asset"] == manifest["index"] for x in manifest["unavailable"]),
               "checks": ["row counts, unique asset/date keys and provider source", "daily/minute volume and amount units",
                          "metadata benchmark, publication and listing bounds", "positive finite prices and nonnegative activity",
                          "minute timestamps, saved session coverage and fund adjustment factors", "minute to daily differences retained without overwriting"],
               "limitations": "Structural audit passed; source discrepancies and unavailable index minutes remain. Passing does not imply executable quotes or historical universe completeness."}
    (out / "verification.json").write_text(json.dumps(receipt, ensure_ascii=False, indent=2), encoding="utf-8")
    report = "# 中证2000行情质量核对\n\n结构、来源、时间、单位及复权因子验证通过。缺口和价格差异仍保留，不填补。指数分钟不可用状态见[采集来源](provenance.json)。\n\n"
    report += table[["ts_code", "name", "daily_rows", "minute_rows", "daily_missing_days", "missing_minute_days", "zero_volume_days", "close_mismatch_dates"]].to_markdown(index=False) + "\n\n"
    report += "其他逐标的统计包括OHLC、成交量及金额的跨频差异和复权因子缺失，见[质量统计表](quality_summary.csv)。\n\n"
    report += f"共对照 **{int(table.compared_dates.sum()):,}** 个日期，收盘价差异日期 **{int(table.close_mismatch_dates.sum()):,}** 个；包含09:30快照聚合的OHLC差异日期 **{int(table.ohlc_mismatch_dates.sum()):,}** 个、成交量差异日期 **{int(table.volume_mismatch_dates.sum()):,}** 个。复权因子缺失日线日期 **{int(table.adjustment_missing_daily_dates.sum()):,}** 个。\n\n"
    report += "指数2013-12-31基准日仅有收盘1000点，open/high/low缺失，原始记录留在缓存及隔离文件，不计入完整OHLC日线。发布前历史为回溯计算。\n\n"
    report += "跨频比较保留09:30快照，成交量统一到股、金额到元；差异逐日明细在本地quality目录。minute=日内聚合，daily=供应商日线，差异不自动判断某一方错误。日线金额本身有精度限制。\n\n"
    report += '复算命令：`python scripts/verify_csi2000_data.py`。验证通过表示列出的结构检查通过，不能证明每根报价可以交易。\n'
    (out / "quality.md").write_text(report, encoding="utf-8")
    print(json.dumps(receipt, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
