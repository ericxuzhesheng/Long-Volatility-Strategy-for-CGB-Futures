"""Independently reconstruct price/inventory cashflows and audit source agreement."""
from __future__ import annotations

from datetime import datetime
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def main():
    out = ROOT / "results/minute_dynamic_hedging"; root = ROOT / "data/market"
    episodes = pd.read_csv(out / "episodes.csv", parse_dates=["date"])
    summary = pd.read_csv(out / "summary.csv")
    receipt = json.loads((out / "provenance.json").read_text(encoding="utf-8"))
    winner = receipt["selected_policy"]["name"]
    checks = []; quality = []
    snapshots = pd.read_csv(out / "market_and_greeks.csv", parse_dates=["date"])
    for product in receipt["products"]:
        x = pd.read_parquet(out / f"ledger_{product}.parquet")
        prior = x.units_close.shift(fill_value=0)
        previous_close = x.close.shift(fill_value=x.open.iloc[0])
        gross = prior * (x.open - previous_close) + x.units * (x.close - x.open)
        turnover = (x.units - prior).abs() * x.open + (x.units - x.units_close).abs() * x.close
        cost = turnover / 10000
        np.testing.assert_allclose(gross, x.gross_futures_pnl, atol=1e-12)
        np.testing.assert_allclose(turnover, x.turnover, atol=1e-12)
        np.testing.assert_allclose(cost, x.cost, atol=1e-12)
        cash = x.initial_model_premium + (gross - cost).groupby(x.date).cumsum()
        np.testing.assert_allclose(cash, x.replication_cash, atol=1e-12)
        assert x.units.abs().le(1 + 1e-12).all()
        grouped = x.groupby("date", sort=True)
        assert grouped.size().eq(255).all() and grouped.source_contract.nunique().eq(1).all()
        assert grouped.units_close.last().eq(0).all()
        initial = grouped.first()
        np.testing.assert_allclose(initial.units, initial.model_sigma.map(lambda s: math.erf(s / (2 * math.sqrt(2 * 252)))), atol=1e-12)
        changes = (x.units - prior).abs().gt(1e-12) & x.decision_time.notna()
        np.testing.assert_allclose(x.loc[changes, "units"], x.model_delta.shift().loc[changes], atol=1e-12)
        final = grouped.last()
        payoff = (final.close - final.strike).abs()
        error = final.replication_cash - payoff
        np.testing.assert_allclose(final.model_price, payoff, atol=1e-12)
        candidate = episodes.loc[episodes["product"].eq(product) & episodes.policy.eq(winner)
                                 & episodes.cost_bps.eq(1) & episodes.split.eq("holdout")].set_index("date").sort_index()
        np.testing.assert_allclose(error, candidate.replication_error, atol=1e-11)
        bps = error / final.strike * 10000
        row = summary.loc[summary["product"].eq(product) & summary.policy.eq(winner)
                          & summary.cost_bps.eq(1) & summary.split.eq("holdout")].iloc[0]
        np.testing.assert_allclose([bps.mean(), np.sqrt(np.mean(bps ** 2)), bps.abs().mean()],
                                  [row.mean_error_bps, row.rmse_error_bps, row.mae_error_bps], atol=1e-10)
        checks.append({"product": product, "reconstructed_bars": len(x), "reconstructed_days": len(final),
                       "cash_and_statistics": "passed"})
        bars = pd.read_parquet(root / f"research/{product}_1min.parquet")
        daily = pd.read_parquet(root / f"metadata/daily_{product}.parquet")
        public = pd.read_parquet(root / f"raw/akshare/{product}_latest_daily.parquet")
        public["trade_date"] = pd.to_datetime(public["date"])
        contract = str(snapshots.loc[snapshots["product"].eq(product), "contract"].iloc[0])
        compared = daily.loc[daily.ts_code.eq(contract)].merge(public, on="trade_date", suffixes=("_ts", "_ak"))
        fields = ["open", "high", "low", "close"]
        for f in fields:
            compared[f + "_difference"] = compared[f + "_ts"] - compared[f + "_ak"]
        compared.to_csv(out / f"public_daily_comparison_{product}.csv", index=False)
        cross = pd.read_csv(out / f"minute_daily_reconciliation_{product}.csv")
        quality.append({"product": product, "minute_rows": len(bars), "zero_volume_minutes": int(bars.volume.eq(0).sum()),
            "zero_volume_fraction": float(bars.volume.eq(0).mean()),
            "minute_daily_open_differences": int(cross.open_difference.abs().gt(1e-7).sum()),
            "minute_daily_close_differences": int(cross.close_difference.abs().gt(1e-7).sum()),
            "minute_daily_volume_differences": int(cross.volume_difference.abs().gt(1e-7).sum()),
            "public_daily_common_dates": len(compared),
            "public_daily_max_ohlc_difference": float(compared[[f + "_difference" for f in fields]].abs().max().max())})
        mask = snapshots["product"].eq(product)
        date = snapshots.loc[mask, "date"].iloc[0]
        daily_close = daily.loc[daily.ts_code.eq(contract) & daily.trade_date.eq(date), "close"].iloc[0]
        snapshots.loc[mask, "daily_close"] = daily_close
        snapshots.loc[mask, "daily_minus_minute_close"] = daily_close - snapshots.loc[mask, "close"]
    # Recalculate training objective without calling the strategy selection function.
    train = episodes.loc[episodes.date.between("2024-01-01", "2024-12-31") & episodes.cost_bps.eq(1)]
    common = set.intersection(*[set(train.loc[train["product"].eq(p), "date"]) for p in receipt["products"]])
    scores = []
    for policy in receipt["policies"]:
        values = []
        for product in receipt["products"]:
            e = train.loc[train["product"].eq(product) & train.policy.eq(policy["name"]) & train.date.isin(common), "error_bps"]
            values.append(float(np.mean(e ** 2)))
        scores.append((float(np.sqrt(np.mean(values))), policy["name"]))
    training = pd.read_csv(out / "training_selection.csv").set_index("policy")
    for score, name in scores:
        np.testing.assert_allclose(score, training.loc[name, "training_rmse_bps"], atol=1e-10)
    assert sorted(scores)[0][1] == winner
    result = {"status": "passed", "verified_at": datetime.now().astimezone().isoformat(),
              "scope": "all selected 1-bp holdout cashflows reconstructed from prices/units; all five training scores independently recomputed",
              "products": checks, "common_training_dates": len(common), "training_candidates": len(scores)}
    (out / "verification.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    q = pd.DataFrame(quality); q.to_csv(out / "data_quality.csv", index=False)
    snapshots.to_csv(out / "market_and_greeks.csv", index=False)
    text = """# 数据质量与验证范围

分钟时间网格完整，价格/成交量字段通过基本校验，但不能据此证明供应商价格准确或订单可成交。两源近期 OHLC 存在差异，分钟/日线不完全一致；详细记录保留，未平均或按日线改写分钟价格。

以下包括零成交分钟、分钟与日线的开盘/收盘/成交量差异，以及当前实际合约公开日线的核对。完整跨频记录还包含高低价、持仓差异。比例是小数，零成交分钟仍保留原记录，理想化按下一开盘成交不能作为实盘执行证据。

""" + q.to_markdown(index=False, floatfmt=".8f")
    text += f"\n\n独立复算所选策略 {sum(c['reconstructed_bars'] for c in checks):,} 根后段 K 线的价格/库存损益、开平换手、现金、到期支付及日统计；五个训练候选在 {len(common)} 个共同日期的评分复算一致。验证通过只针对上述计算，未确认期权价格、隐含波动率、整数张数、保证金、真实成交或全历史外部来源真实性。\n"
    text += "\n```bash\npython scripts/verify_minute_research.py\n```\n"
    (out / "data_quality.md").write_text(text, encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
