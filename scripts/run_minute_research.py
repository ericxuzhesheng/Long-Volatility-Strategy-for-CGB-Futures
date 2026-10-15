"""Four-product, 1-minute synthetic straddle replication and risk research."""
from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.dynamic_hedging import POLICIES, daily_sigma, prepare_day, replicate, score_policies, sigma_before, straddle_greeks
from src.minute_data import PRODUCTS


def reconcile_daily(root, product):
    minute = pd.read_parquet(root / f"raw/tushare/{product}_1min.parquet").sort_values("datetime")
    minute["trade_date"] = minute.datetime.dt.normalize()
    grouped = minute.groupby(["source_contract", "trade_date"]).agg(
        open=("open", "first"), high=("high", "max"), low=("low", "min"), close=("close", "last"),
        volume=("volume", "sum"), open_interest=("open_interest", "last")).reset_index()
    daily = pd.read_parquet(root / f"metadata/daily_{product}.parquet").rename(columns={"ts_code": "source_contract", "vol": "volume", "oi": "open_interest"})
    comparison = grouped.merge(daily, on=["source_contract", "trade_date"], suffixes=("_minute", "_daily"))
    columns = ["open", "high", "low", "close", "volume", "open_interest"]
    for column in columns:
        comparison[column + "_difference"] = comparison[column + "_minute"] - comparison[column + "_daily"]
    return comparison[["source_contract", "trade_date", *[c + "_difference" for c in columns]]]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--contract", choices=["ALL", *PRODUCTS], default="ALL")
    args = parser.parse_args(argv)
    products = list(PRODUCTS) if args.contract == "ALL" else [args.contract]
    root = ROOT / "data/market"; out = ROOT / "results/minute_dynamic_hedging"
    out.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    metadata = pd.read_csv(root / "metadata/contracts.csv").set_index("ts_code")
    episodes = []; prepared_days = {}; skipped = []; snapshots = []; reconciliation = []; coverage = []
    for product in products:
        bars = pd.read_parquet(root / f"research/{product}_1min.parquet")
        if bars.empty or not bars.source.eq("tushare").all():
            raise ValueError(f"{product}: research requires nonempty Tushare-only bars")
        daily = pd.read_parquet(root / f"metadata/daily_{product}.parquet")
        calibration = daily_sigma(daily)
        calibration.to_csv(out / f"daily_risk_{product}.csv", index=False)
        quality = pd.read_csv(root / f"quality/sessions_{product}.csv", parse_dates=["date"])
        good_dates = set(quality.loc[quality.complete.eq(True), "date"])
        days = []
        for date, group in bars.groupby(bars.datetime.dt.normalize(), sort=True):
            contract = str(group.source_contract.iloc[0]); sigma = sigma_before(calibration, contract, date)
            if date not in good_dates or sigma is None:
                skipped.append({"product": product, "date": date, "reason": "incomplete_session" if date not in good_dates else "daily_volatility_warmup"})
                continue
            p = prepare_day(group, sigma); days.append((date, p))
            multiplier = float(metadata.loc[contract, "multiplier"])
            for policy in POLICIES:
                base, _ = replicate(p, policy, cost_bps=0)
                for cost in [0, 1, 3]:
                    fee = base["turnover"] * cost / 10000
                    error = base["model_premium"] + base["futures_gain"] - fee - base["payoff"]
                    episodes.append({**base, "cost_bps": cost, "cost": fee, "replication_error": error,
                        "replication_cost": base["payoff"] - base["futures_gain"] + fee,
                        "error_bps": error / base["strike"] * 10000, "cost_notional_bps": fee / base["strike"] * 10000,
                        "product": product, "date": date, "source_contract": contract,
                        "contract_multiplier": multiplier, "error_cny": error * multiplier,
                        "split": "train" if pd.Timestamp("2024-01-01") <= date <= pd.Timestamp("2024-12-31") else ("holdout" if date >= pd.Timestamp("2025-01-01") else "early_context")})
        prepared_days[product] = days
        if not days:
            raise ValueError(f"No complete warmed-up episodes for {product}")
        date, p = days[-1]; last = p["bars"].iloc[-1]
        d = daily.loc[daily.ts_code.eq(last.source_contract) & daily.trade_date.eq(date)].iloc[0]
        g = straddle_greeks(p["strike"], p["strike"], p["sigma"], 1 / 252)
        multiplier = float(metadata.loc[last.source_contract, "multiplier"])
        snapshots.append({"product": product, "date": date, "contract": last.source_contract,
            "last_minute": str(last.datetime), "close": last.close, "daily_close": float(d.close),
            "daily_minus_minute_close": float(d.close) - last.close, "daily_volume": float(d.vol), "open_interest": float(d.oi),
            "prior_daily_sigma": p["sigma"], "opening_strike": p["strike"], "model_premium_cny": float(g["price"]) * multiplier,
            "model_delta": float(g["delta"]), "model_gamma": float(g["gamma"]),
            "model_vega_per_vol_point_cny": float(g["vega"]) * .01 * multiplier,
            "model_theta_per_trading_day_cny": float(g["theta"]) / 252 * multiplier})
        match = reconcile_daily(root, product)
        match.to_csv(out / f"minute_daily_reconciliation_{product}.csv", index=False)
        mismatch = (match.filter(like="_difference").abs() > 1e-7).any(axis=1)
        reconciliation.append({"product": product, "matched_contract_dates": len(match), "mismatched_dates": int(mismatch.sum()),
            "max_ohlc_difference": float(match[[c + "_difference" for c in ["open", "high", "low", "close"]]].abs().max().max()),
            "max_volume_difference": float(match.volume_difference.abs().max())})
        coverage.append({**next(x for x in manifest["products"] if x["product"] == product), "eligible_replication_days": len(days)})
        print(f"{product}: {len(days)} complete warmed-up day episodes, five policies, three costs", flush=True)
    frame = pd.DataFrame(episodes); frame.to_csv(out / "episodes.csv", index=False)
    winner, training = score_policies(frame); training.to_csv(out / "training_selection.csv", index=False)
    pd.DataFrame(skipped).to_csv(out / "skipped_episodes.csv", index=False)
    pd.DataFrame(coverage).drop(columns="failed_segments").to_csv(out / "data_coverage.csv", index=False)
    pd.DataFrame(snapshots).to_csv(out / "market_and_greeks.csv", index=False)
    pd.DataFrame(reconciliation).to_csv(out / "reconciliation_summary.csv", index=False)
    rows = []
    for (product, split, policy, cost), part in frame.groupby(["product", "split", "policy", "cost_bps"]):
        rows.append({"product": product, "split": split, "policy": policy, "cost_bps": cost, "days": len(part),
            "start": str(part.date.min().date()), "end": str(part.date.max().date()), "mean_error_bps": float(part.error_bps.mean()),
            "rmse_error_bps": float(np.sqrt(np.mean(part.error_bps ** 2))), "mae_error_bps": float(part.error_bps.abs().mean()),
            "p95_abs_error_bps": float(part.error_bps.abs().quantile(.95)), "mean_cost_notional_bps": float(part.cost_notional_bps.mean()),
            "mean_hedge_trades": float(part.hedge_trades.mean()), "selected": policy == winner})
    summary = pd.DataFrame(rows); summary.to_csv(out / "summary.csv", index=False)
    selected = next(p for p in POLICIES if p.name == winner)
    fig, axes = plt.subplots(2, 2, figsize=(12, 7))
    for ax, product in zip(axes.flat, products):
        saved = []
        for date, p in prepared_days[product]:
            if date < pd.Timestamp("2025-01-01"):
                continue
            _, ledger = replicate(p, selected, 1, ledger=True)
            ledger["product"] = product; ledger["date"] = date; ledger["model_sigma"] = p["sigma"]
            ledger["strike"] = p["strike"]; ledger["initial_model_premium"] = p["premium"]
            saved.append(ledger)
        pd.concat(saved, ignore_index=True).to_parquet(out / f"ledger_{product}.parquet", index=False)
        for policy in dict.fromkeys(["every_1min", winner]):
            part = frame.loc[frame["product"].eq(product) & frame.split.eq("holdout") & frame.policy.eq(policy) & frame.cost_bps.eq(1)]
            ax.plot(part.date, part.error_bps, linewidth=.7, alpha=.8, label=policy)
        ax.axhline(0, color="black", linewidth=.6); ax.set(title=f"{product}: daily replication error, 1 bp/side", ylabel="bp of opening futures notional")
        ax.grid(alpha=.2); ax.legend(fontsize=8)
    for ax in axes.flat[len(products):]: ax.set_visible(False)
    fig.autofmt_xdate(); fig.tight_layout(); fig.savefig(out / "replication_errors.png", dpi=150); plt.close(fig)
    provenance = {"frequency": "1min", "products": products, "latest_completed_trade_date": manifest["latest_completed_trade_date"],
        "research_source_policy": "Tushare only; AKShare crosschecks, never fills missing bars",
        "data_retrieved_at": manifest["retrieved_at"], "data_sources": manifest["sources"], "coverage": coverage,
        "book": "Nassim Nicholas Taleb, Dynamic Hedging, Wiley, 1997; risk framework, not a literal book strategy reproduction",
        "model": "zero-rate Black-76 European straddle; one-day trading-time expiry; theoretical initial cash; no market option trades or IV",
        "sigma": "same-concrete-contract daily return EWM std; span/minimum 20; sqrt(252); floor 0.001; strictly prior date",
        "policies": [asdict(p) for p in POLICIES], "selection": "lowest equal-market common-date training RMSE after 1 bp; deterministic name tie break",
        "train_start": "2024-01-01", "train_end": "2024-12-31", "holdout_start": "2025-01-01", "selected_policy": asdict(selected),
        "execution": "opening initial delta; previous close Greeks to next open; lunch inventory and gap PnL; final close liquidation",
        "quantities": "fractional futures; multiplier from fut_basic; costs 0/1/3 bp; no interest or margin model",
        "reconciliation": reconciliation, "interpretation": "replication error and cost, not market long-volatility PnL; retrospective evaluation"}
    (out / "provenance.json").write_text(json.dumps(provenance, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    display = summary.loc[summary.split.eq("holdout") & summary.selected & summary.cost_bps.eq(1)]
    cov = pd.DataFrame(coverage)[["product", "start", "end", "minute_rows", "complete_days", "eligible_replication_days", "cross_source_overlap", "cross_source_max_price_difference"]]
    report = f"""# 四品种 1 分钟数据与 Dynamic Hedging 研究

最新已完成交易日 **{manifest['latest_completed_trade_date']}**。共 {sum(c['minute_rows'] for c in coverage):,} 根研究 K 线；每完整日 255 根，09:30 集合竞价快照另存原始文件。使用前一交易日主力映射，不跨合约计算损益。TL 上市首日无前日映射，研究从 2023-04-24 开始。

{cov.to_markdown(index=False)}

研究行情仅使用 Tushare，AKShare 只作交叉核对，不补齐 Tushare 缺失分钟。AKShare 每品种近期重合 1,023 根，OHLC 有非零差异；明细在本地 `data/market/quality/`，未平均价格消除分歧。交叉核对不等于确认全历史真实。以下跨频核对包含开盘集合竞价，比较 Tushare 分钟聚合与逐合约日线的 OHLC、成交量、最后持仓量；同源一致性不等于独立验证。

独立验证生成的[数据质量报告](data_quality.md)列出零成交分钟比例与 AKShare 日线核对；[验证记录](verification.json)注明现金流重建范围。完整网格不保证真实可成交，以下结果依赖供应商报价及理想化执行。

{pd.DataFrame(reconciliation).to_markdown(index=False)}

## 模型与训练期优化
以 Taleb《Dynamic Hedging》的 Greeks 和离散对冲风险框架组织研究，采用零利率 Black-76 复制日内 ATM 跨式。**没有实际期权报价和市场 IV，复制现金初值是理论价格，误差不能解释为实盘利润。** 模型、公式、书籍与来源及执行约定见 [方法说明](../../docs/dynamic_hedging.md)。

仅在 2024 年共同日期，按四品种等权的 1 bp 扣费复制误差 RMSE 选参；2023 年作前期背景，2025 年起后段检验。声明每 1/5/15 交易分钟、Delta 偏离 0.05/0.10 共 5 个候选，选中 **{winner}**，不使用后段结果换参数。这是回溯检验，不能称为严格前瞻或未见样本外。

{training.to_markdown(index=False, floatfmt='.6f')}

## 所选规则后段：1 bp/边
误差、RMSE、MAE、P95 单位为开盘期货名义价值的 bp，不是收益率或保证金回报。0/1/3 bp 为费用和滑点情景，未核验真实成交、整数张数、保证金追加或计算延迟。午休持仓计跳空，日末结算并平仓。当前 sigma 为前日及之前同合约日线收益的 20 日 EWM 年化标准差，不是 IV。

{display.to_markdown(index=False, floatfmt='.6f')}

![所选规则与逐分钟对照](replication_errors.png)

候选/三档费用全量结果在 `episodes.csv`、`summary.csv`；所选后段逐分钟账本在 `ledger_*.parquet`，含 Delta/Gamma/Vega/Theta、模型价值、复制现金、开平换手。最新行情与模型 Greeks、每日风险估计、暖启动不足的剔除记录和数据覆盖均已保存。

## 复现
Token 从本地文件或环境变量读取；原始数据、分钟数据和逐分钟账本默认不纳入 Git。

```bash
python scripts/update_minute_data.py --token-file "D:/Python/tushare token.txt" --token-line 1
python scripts/run_minute_research.py --contract ALL
python scripts/verify_minute_research.py
python -m pytest -q -p no:cacheprovider tests
```

更新器按 28 个日历日分块缓存；重复运行复用已完成块、补新增块，`--refresh` 才重拉。本地 `data/market/manifest.json` 保存请求、失败、版本、来源及实际时间。Excel 工作簿已移除，既有修复和突破实验报告保留供审计，当前默认使用四品种 1 分钟复制研究。
"""
    (out / "report.md").write_text(report, encoding="utf-8")
    print(f"Training-only selected policy: {winner}", flush=True)
    print(display.to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
