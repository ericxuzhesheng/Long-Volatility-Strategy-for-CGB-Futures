"""Six declared configurations; training-only selection and costed later evaluation."""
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
from src.book_volatility import BookConfig, execute_book, features, select_candidate
from src.data_loader import DataLoader
from src.validated_backtest import daily_pnl, execute, make_features, metrics, quality_gate

TRAIN_START = "2024-04-01"
TRAIN_END = "2024-12-31"
TEST_START = "2025-01-01"
HORIZONS = [(20, 40, 80), (40, 80, 160)]
BUFFERS = [0., .10, .20]
SOURCES = {
    "book_resources": "https://www.systematicmoney.org/leveraged-trading-resources",
    "breakout_reference": "https://github.com/robcarver17/pysystemtrade/blob/master/systems/provided/rules/breakout.py",
    "position_opening": "https://docs.google.com/spreadsheets/d/1di2F0HR_Ca3uPOreb6knbFS_ojo-Y1Zn9DTcsAVVJdk/edit",
    "position_adjustment": "https://docs.google.com/spreadsheets/d/1R9ylwxy8TlPaQtGsOxPF3r85JBpMROo8DVM3OsvQjfs/edit",
}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--contract", choices=["ALL", "T", "TL"], default="ALL", help="Training and evaluation universe")
    args = parser.parse_args(argv)
    out = ROOT / "results" / "book_strategy_20261004"
    out.mkdir(parents=True, exist_ok=True)
    configs = {c.name: c for h in HORIZONS for b in BUFFERS for c in [BookConfig(horizons=h, buffer=b)]}
    candidates = {name: {} for name in configs}
    feature_cache = {}; clean_cache = {}; provenance = {}
    for contract, filename in [("T", "10年国债期货_5min_3年.xlsx"), ("TL", "30年国债期货_5min_2年.xlsx")]:
        if args.contract not in {"ALL", contract}:
            continue
        raw = DataLoader(str(ROOT / filename), sheet_name="Sheet1").load_data(preserve_quality_issues=True)
        clean, rejected = quality_gate(raw)
        clean_cache[contract] = clean
        rejected.to_csv(out / f"rejected_dates_{contract}.csv", index=False)
        provenance[contract] = {"input": filename, "raw_rows": len(raw), "accepted_rows": len(clean),
            "raw_start": str(raw.datetime.min()), "raw_end": str(raw.datetime.max()),
            "accepted_start": str(clean.datetime.min()), "accepted_end": str(clean.datetime.max()),
            "rejected_dates": len(rejected), "rejected_rows": int(rejected.rows.sum())}
        for horizons in HORIZONS:
            f = features(clean, BookConfig(horizons=horizons))
            f = f.loc[f.datetime >= TRAIN_START].reset_index(drop=True)
            feature_cache[contract, horizons] = f
            for buffer in BUFFERS:
                config = BookConfig(horizons=horizons, buffer=buffer)
                d = daily_pnl(execute_book(f, config, cost_bps=1))
                candidates[config.name][contract] = d
        print(f"{contract}: accepted {len(clean)} bars; evaluated six declared configurations", flush=True)
    winner, training = select_candidate(candidates, TRAIN_START, TRAIN_END)
    selected = configs[winner]
    training.to_csv(out / "training_selection.csv", index=False)
    rows = []; daily_outputs = {}
    for contract, clean in clean_cache.items():
        pnl_matrix = pd.DataFrame({n: ds[contract].net_pnl for n, ds in candidates.items()})
        pnl_matrix.to_csv(out / f"candidate_daily_pnl_{contract}.csv", index_label="date")
        equity = 1 + pnl_matrix.cumsum()
        (pnl_matrix / equity.shift(fill_value=1)).to_csv(out / f"candidate_daily_returns_{contract}.csv", index_label="date")
        selected_features = feature_cache[contract, selected.horizons]
        selected_features.to_csv(out / f"features_{contract}.csv.gz", index=False, compression="gzip")
        settings = [("selected", selected, cost, selected_features) for cost in [0, 1, 3]]
        settings.append(("same_horizon_no_buffer", BookConfig(horizons=selected.horizons, buffer=0), 1, selected_features))
        default = BookConfig()
        settings.append(("fixed_book_default", default, 1, feature_cache[contract, default.horizons]))
        fixed = selected_features.copy()
        fixed["target_notional"] = (fixed.forecast / 10).clip(-1, 1).where(fixed.annualized_vol.notna())
        fixed["average_notional"] = 1.
        settings.append(("same_forecast_fixed_notional", selected, 1, fixed))
        for label, config, cost, f in settings:
            for split, start, end in [("train", TRAIN_START, TRAIN_END), ("holdout", TEST_START, "2100-01-01")]:
                subset = f.loc[(f.datetime >= start) & (f.datetime < pd.Timestamp(end) + pd.Timedelta(days=1))].reset_index(drop=True)
                ledger = execute_book(subset, config, cost)
                d = daily_pnl(ledger)
                d.to_csv(out / f"daily_{contract}_{label}_{cost}bps_{split}.csv", index_label="date")
                if split == "holdout":
                    daily_outputs[contract, label, cost] = d
                    if label == "selected":
                        ledger.to_csv(out / f"ledger_{contract}_{cost}bps.csv.gz", index=False, compression="gzip")
                rows.append({"contract": contract, "split": split, "strategy": label, "candidate": config.name,
                             "cost_bps": cost, "start": str(d.index.min().date()), "end": str(d.index.max().date()),
                             **metrics(d.net_pnl), "gross_pnl": float(d.gross_pnl.sum()),
                             "total_cost": float(d.cost.sum()), "turnover": float(d.turnover.sum())})
        # Matched dates, execution and cost: a fixed old-rule comparator, no new old-rule search.
        old_params = {"window_days": 60, "vol_smooth_period": 5, "q_low_risk": .3,
                      "q_neutral_high": .8, "sig_vol_high": .9, "sig_speed_high": .9,
                      "sig_speed_low": .4, "risk_speed_cap": .9}
        old = make_features(clean, old_params)
        old = old.loc[old.datetime >= TEST_START].reset_index(drop=True)
        d = daily_pnl(execute(old, cost_bps=1))
        d.to_csv(out / f"daily_{contract}_old_fixed_1bps_holdout.csv", index_label="date")
        daily_outputs[contract, "old_fixed", 1] = d
        rows.append({"contract": contract, "split": "holdout", "strategy": "old_fixed",
                     "candidate": "window60_smooth5", "cost_bps": 1,
                     "start": str(d.index.min().date()), "end": str(d.index.max().date()),
                     **metrics(d.net_pnl), "gross_pnl": float(d.gross_pnl.sum()),
                     "total_cost": float(d.cost.sum()), "turnover": float(d.turnover.sum())})
    summary = pd.DataFrame(rows)
    summary.to_csv(out / "summary.csv", index=False)
    receipt = {"book": "Robert Carver, Leveraged Trading, Harriman House, 2019, chapters 6, 8, 10",
               "sources": SOURCES, "source_access_date": "2026-10-04", "contracts": provenance,
               "train_start": TRAIN_START, "train_end": TRAIN_END, "holdout_start": TEST_START,
               "candidate_grid": [asdict(c) for c in configs.values()], "selected": asdict(selected),
               "selection": "equal-capital common-date pooled training daily equity-return Sharpe at 1 bp; within 0.10 of best, minimize training turnover, then name",
               "training_selection_universe": list(clean_cache), "cost_bps_per_side": [0, 1, 3],
               "initial_capital": 1., "reinvestment": False,
               "risk_estimator": "20 accepted-session spans of intraday return EWM std; minimum 5 sessions; annual factor 252*51",
               "validation_status": "retrospective temporal split; source snapshot previously observed; no pristine or prospective holdout",
               "source_status": "unknown vendor/roll adjustment; fractional quantity; no margin, integer lots, actual fill or interest model",
               "adaptation": "5-minute rather than daily horizons; gap-excluded return index; flat lunch/overnight; fixed initial capital; notional cap and volatility floor"}
    (out / "provenance.json").write_text(json.dumps(receipt, ensure_ascii=False, indent=2), encoding="utf-8")
    fig, axes = plt.subplots(1, len(clean_cache), figsize=(6 * len(clean_cache), 4), squeeze=False)
    for ax, contract in zip(axes.flat, clean_cache):
        for label in ["selected", "same_horizon_no_buffer", "old_fixed"]:
            d = daily_outputs[contract, label, 1]
            ax.plot(d.index, 1 + d.net_pnl.cumsum(), label=label)
        ax.set(title=f"{contract}: later period, 1 bp per side", ylabel="Equity / initial capital")
        ax.legend(fontsize=8); ax.grid(alpha=.2)
    fig.autofmt_xdate(); fig.tight_layout(); fig.savefig(out / "holdout_equity.png", dpi=150); plt.close(fig)
    display = summary.loc[summary.split.eq("holdout"), ["contract", "strategy", "cost_bps", "days", "annualized_return", "sharpe_ratio", "max_drawdown", "turnover", "total_cost"]]
    conclusion = "所选新策略在 1 bp 情景下各合约均为正收益。" if (summary.loc[summary.split.eq("holdout") & summary.strategy.eq("selected") & summary.cost_bps.eq(1), "total_return"] > 0).all() else "所选新策略在 1 bp 情景下并未使各合约均获得正收益；方法改进不等于盈利证据。"
    report = f"""# 书籍策略优化：国债期货日内波动率归一化突破

**{conclusion}** 这是书籍规则的日内适配，属于方向性趋势策略，不识别独立波动率溢价。

依据 Robert Carver《Leveraged Trading》（2019）第 6、8、10 章的公开配套材料，实现价格区间突破、逆波动率定仓和调仓缓冲。公式、来源及适配范围见 [策略说明](../../docs/book_strategy.md)。没有复制作者的代码或工作表。

## 训练期内优化
训练 {TRAIN_START}—{TRAIN_END}；后段 {TEST_START} 起，从空仓独立执行。训练市场：{', '.join(clean_cache)}。只比较两组窗口（20/40/80 与 40/80/160 根 5 分钟 K 线）× 三个缓冲（0/10%/20%），共 6 个候选。1% 名义年化风险预算、0.5% 风险估计下限、1 倍初始资本名义仓位上限固定，均不按收益调优。它们是本项目保守的研究设定，不是作者推荐值；名义风险预算也不保证实际组合波动率为 1%。

仅在训练期的共同日期上等资本合并损益，以日权益收益夏普评分；距离最高训练夏普不超过 0.10 的候选中，取训练换手最小者。确定性名称打破并列。选中 `{winner}`，不按后段收益换参。即使训练夏普为负也如实报告研究候选，不将“选中”解释为可部署。

{training.to_markdown(index=False, floatfmt='.6f')}

## 后段与消融检验
小数收益均为比例，每边 0/1/3 bp 是费用和滑点情景，未核验为真实成交成本。成本不改变本策略信号，因此所选策略在三种情景下使用相同交易路径。`same_horizon_no_buffer` 仅去掉所选窗口的缓冲；`same_forecast_fixed_notional` 仅去掉逆波动率定仓，保留信号、仓位上限和缓冲；`fixed_book_default` 固定 20/40/80 与 10% 缓冲；`old_fixed` 是旧规则 60 日/5 根平滑的修复版，对照使用相同清洗数据、后段日期和 1 bp 成本。旧规则损失冷却与定仓机制不同，差异不能单独归因于波动率因子。

{display.to_markdown(index=False, floatfmt='.6f')}

![同区间净值比较](holdout_equity.png)

## 证据边界与复现
- 延用既有数据质量门：整日隔离无效 OHLC、重复时间、周末和不完整时段，原工作簿不改写。每日期望 51 根，是数据网格假设，不是交易所日历校验。逐日原因及接受行数见 CSV/JSON。
- 信号价格指数只累积连续 K 线的收盘收益；每个新时段第一根使用开盘到收盘收益，排除午休、隔夜和被隔离日期后的跳空。它不是供应商的复权连续合约；日内换月或坏价格仍无法识别。需要逐合约价格和换月规则才能检验跨夜书籍原策略。
- 使用收盘前信息决定数量，下一根开盘成交；11:30/15:15 平仓，下一时段可按上一收盘信息重新入场。执行开盘观察到的名义仓位超限会优先减仓。没有阈值价成交或同根 K 线内路径假设，未核验计算延迟、盘口和真实成交。
- 一单位初始资本、固定资金基数、分数数量；日净值为 1+累计损益，日权益收益夏普、零现金利息，CAGR 按日历跨度，回撤包含初始 1。逆波动率只调整风险暴露，不证明预测有效；年化估计采用独立等间隔缩放假设，实际日波动率见 summary。
- T 数据截至 {provenance.get('T', {}).get('accepted_end', '不在本次范围')}；TL 截至 {provenance.get('TL', {}).get('accepted_end', '不在本次范围')}，没有更新到 2026 年 10 月。原样本已被历史研究使用，本次为回溯时间切分，无法证明真正样本外盈利或统计显著性。选择规则与候选池也是研究者选择，不消除所有多重试验偏差。
- 保存候选损益/收益矩阵、训练评分、所选信号、三档成本成交账本和日损益，可逐项复算。未进行保证金收益放大，也未核验真实整数张数、保证金追加或市场冲击。

```bash
python scripts/run_book_research.py --contract ALL
python -m pytest -q -p no:cacheprovider tests
```
"""
    (out / "report.md").write_text(report, encoding="utf-8")
    print(f"Training selection: {winner}", flush=True)
    print(display.to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
