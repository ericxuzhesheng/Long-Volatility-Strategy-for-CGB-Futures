"""Audit option source/selection and reconcile minute OHLC/volume/OI with daily."""
from datetime import datetime
import json
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def main():
    root = ROOT / "data/market/options"; out = ROOT / "results/option_data"
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    selection = pd.read_parquet(root / "metadata/minute_selection.parquet")
    metadata = pd.read_parquet(root / "metadata/contracts.parquet")
    assert selection.selected_from.lt(selection.trade_date).all()
    calendar = pd.read_csv(root / "metadata/calendar.csv", dtype={"cal_date": str})
    dates = pd.to_datetime(calendar.loc[calendar.is_open.eq(1), "cal_date"], format="%Y%m%d").sort_values().reset_index(drop=True)
    previous = dict(zip(dates.iloc[1:], dates.iloc[:-1]))
    assert selection.apply(lambda r: previous[r.trade_date] == r.selected_from, axis=1).all()
    rows = []
    for record in manifest["coverage"]:
        product = record["product"]
        daily = pd.read_parquet(root / f"daily/{product}.parquet")
        minute = pd.read_parquet(root / f"minutes/{product}_selected_1min.parquet")
        assert daily.source.eq("tushare.opt_daily").all() and minute.source.eq("tushare.opt_mins").all()
        assert not daily.duplicated(["ts_code", "trade_date"]).any()
        assert not minute.duplicated(["ts_code", "trade_time"]).any()
        assert len(daily) == record["daily_rows"] and len(minute) == record["minute_rows"]
        assert minute.trade_time.dt.normalize().eq(minute.trade_date).all()
        assert minute.selected_from.lt(minute.trade_date).all()
        attrs = metadata[["ts_code", "list_date", "delist_date", "call_put", "exercise_price", "opt_multiplier"]]
        listed = minute[["ts_code", "trade_date"]].drop_duplicates().merge(attrs, on="ts_code", validate="many_to_one")
        assert listed.trade_date.ge(listed.list_date).all() and listed.trade_date.le(listed.delist_date).all()
        chosen = selection.loc[selection["product"].eq(product)]
        prior = chosen.merge(daily[["ts_code", "trade_date", "vol", "oi"]], left_on=["ts_code", "selected_from"], right_on=["ts_code", "trade_date"], validate="many_to_one", suffixes=("", "_daily"))
        assert len(prior) == len(chosen)
        np.testing.assert_allclose(prior.previous_volume, prior.vol, atol=0)
        np.testing.assert_allclose(prior.previous_open_interest, prior.oi, atol=0)
        order = minute.sort_values(["ts_code", "trade_time"])
        aggregated = order.groupby(["ts_code", "trade_date"]).agg(open=("open", "first"), high=("high", "max"), low=("low", "min"),
                                                                  close=("close", "last"), vol=("vol", "sum"), oi=("oi", "last"))
        compared = aggregated.reset_index().merge(daily, on=["ts_code", "trade_date"], suffixes=("_minute", "_daily"), validate="one_to_one")
        fields = ["open", "high", "low", "close", "vol", "oi"]
        for f in fields:
            compared[f + "_difference"] = compared[f + "_minute"] - compared[f + "_daily"]
        deltas = compared[[f + "_difference" for f in fields]].abs()
        regular = minute.loc[minute.regular_session].copy()
        assert regular.trade_time.dt.second.eq(0).all() and regular.trade_time.dt.microsecond.eq(0).all()
        distinct = regular.groupby(["ts_code", "trade_date"]).trade_time.nunique()
        assert distinct.le(240).all()
        regular_daily = regular.sort_values("trade_time").groupby(["ts_code", "trade_date"]).agg(
            open=("open", "first"), high=("high", "max"), low=("low", "min"), close=("close", "last"))
        compared = compared.merge(regular_daily.add_suffix("_regular").reset_index(), on=["ts_code", "trade_date"], validate="one_to_one")
        for f in fields[:4]:
            compared[f + "_regular_difference"] = compared[f + "_regular"] - compared[f + "_daily"]
        regular_deltas = compared[[f + "_regular_difference" for f in fields[:4]]].abs()
        compared.to_parquet(root / f"quality/minute_daily_{product}.parquet", index=False)
        rows.append({"product": product, "verified_daily_rows": len(daily), "verified_minute_rows": len(minute),
                     "matched_minute_daily_dates": len(compared), "minute_dates_without_daily": len(aggregated) - len(compared),
                     "cross_frequency_mismatched_dates": int(deltas.gt(1e-7).any(axis=1).sum()),
                     "max_ohlc_difference_including_snapshot": float(deltas[[f + "_difference" for f in fields[:4]]].max().max()),
                     "regular_ohlc_mismatched_dates": int(regular_deltas.gt(1e-7).any(axis=1).sum()),
                     "regular_open_mismatched_dates": int(regular_deltas.open_regular_difference.gt(1e-7).sum()),
                     "regular_close_mismatched_dates": int(regular_deltas.close_regular_difference.gt(1e-7).sum()),
                     "max_regular_ohlc_difference": float(regular_deltas.max().max()),
                     "max_volume_difference": float(deltas.vol_difference.max()), "max_oi_difference": float(deltas.oi_difference.max()),
                     "zero_volume_minute_fraction": float(minute.vol.eq(0).mean()), "zero_price_minute_fraction": float(minute.zero_price.mean())})
    result = {"status": "passed", "verified_at": datetime.now(ZoneInfo("Asia/Shanghai")).isoformat(),
              "acquisition_status": manifest["status"], "scope": "source labels, unique keys, counts, contract lifetimes, previous-open-date selection inputs, minute/daily comparison",
              "limits": "cross-frequency agreement is diagnostic, not proof of executable option prices, accurate IV, or complete market-wide minute coverage", "products": rows}
    (out / "verification.json").write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    pd.DataFrame(rows).to_csv(out / "quality_summary.csv", index=False)
    text = "# 期权数据核对\n\n源标签、唯一键、合约生命周期、前一交易日选择依据和记录数量已核对。分钟按时间重建每日 OHLC、成交量和最后持仓量，与 Tushare 日线比较；差异保留在本地，不回写价格。\n\n09:30 源快照可能仍沿用前收盘价格，尤其零成交时不能当作实际开盘成交。分别报告包含快照的聚合与仅 09:31–15:00 规则分钟的 OHLC；即使排除快照，开盘和高低价仍有非零差异。\n\n"
    text += pd.DataFrame(rows).to_markdown(index=False, floatfmt=".8f")
    text += "\n\n两种频率可能存在供应商差异；同源比较不能证明行情真实可成交。零成交、零报价保持源记录。完整盘口、买卖价差、成交队列、订单延迟和市场 IV 不在此次验证范围内。\n"
    (out / "quality.md").write_text(text, encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
