"""Bounded frozen-data repair audit. No network refresh or full-sample optimization."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data_loader import DataLoader
from src.validated_backtest import daily_pnl, execute, make_features, metrics, quality_gate, select_on_training
from src.backtest import Backtester
from src.signal_generator import SignalGenerator
from src.volatility_calculator import VolatilityCalculator


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--contract", choices=["ALL", "T", "TL"], default="ALL")
    args = parser.parse_args(argv)
    out = ROOT / "results" / "repair_20261004"
    out.mkdir(parents=True, exist_ok=True)
    params = {"window_days": 60, "vol_smooth_period": 5, "q_low_risk": .3,
              "q_neutral_high": .8, "sig_vol_high": .9, "sig_speed_high": .9,
              "sig_speed_low": .4, "risk_speed_cap": .9,
              "max_consecutive_losses": 3, "loss_cooldown_bars": 108}
    provenance = {"base_commit": "97802c2dff0d3fc55ba7d83b768abff1b7f82dca", "evaluation_start": "2024-04-01",
                  "training_end": "2024-12-31", "holdout_start": "2025-01-01",
                  "candidate_grid": {"window_days": [20, 40, 60], "vol_smooth_period": [3, 5, 8]},
                  "other_parameters": params, "selection": "max training daily PnL Sharpe at 1 bp per side; deterministic tie break",
                  "cost_bps_per_side": [0, 1, 3], "initial_research_capital": 1,
                  "position_sizing": "fixed entry units = +/-1 / execution open, one initial-capital unit of entry notional, no margin scaling",
                  "source_status": "repository workbook snapshot; unknown vendor and continuous-series adjustment/roll convention",
                  "validation_status": "retrospective temporal split; original full sample was already observed; not a pristine prospective holdout",
                  "contracts": {}}
    rows = []; legacy = []; selections = []
    for contract, filename in [("T", "10年国债期货_5min_3年.xlsx"), ("TL", "30年国债期货_5min_2年.xlsx")]:
        if args.contract not in {"ALL", contract}:
            continue
        raw = DataLoader(str(ROOT / filename), sheet_name="Sheet1").load_data(preserve_quality_issues=True)
        clean, rejected = quality_gate(raw)
        rejected.to_csv(out / f"rejected_dates_{contract}.csv", index=False)
        # Reproduce the existing default-engine result, without replacing historical output.
        legacy_raw = raw.dropna(subset=["datetime"]).drop_duplicates(subset=["datetime"], keep="last")
        old = VolatilityCalculator.compute_indicators(legacy_raw, 5)
        old = VolatilityCalculator.compute_rolling_quantiles(old, 60 * 54, params)
        old = SignalGenerator.run_path_dependent_risk_control(SignalGenerator.generate_signals(old, params), params)
        backtester = Backtester()
        old_perf = backtester.calculate_performance(old, "2024-01-01")
        legacy.append({"contract": contract, "label": "old_default_engine_raw_2024_onward", **backtester.get_metrics(old_perf)})
        features = {}; daily = {}; matrices = {}
        for window in [20, 40, 60]:
            for smooth in [3, 5, 8]:
                name = f"window{window}_smooth{smooth}"
                p = {**params, "window_days": window, "vol_smooth_period": smooth}
                feature = make_features(clean, p)
                # Reset state at the evaluation boundary; all indicators retain past-only warmup.
                feature = feature[feature.datetime >= "2024-04-01"].reset_index(drop=True)
                ledger = pd.concat([execute(feature[feature.datetime < "2025-01-01"].reset_index(drop=True), 1),
                                    execute(feature[feature.datetime >= "2025-01-01"].reset_index(drop=True), 1)], ignore_index=True)
                d = daily_pnl(ledger)
                features[name] = feature; daily[name] = d
                matrices[name] = d.net_pnl
        matrix = pd.DataFrame(matrices)
        winner = select_on_training(matrix, "2024-12-31")
        matrix.to_csv(out / f"candidate_daily_pnl_{contract}.csv", index_label="date")
        equity = 1 + matrix.cumsum()
        (matrix / equity.shift(fill_value=1)).to_csv(out / f"candidate_daily_returns_{contract}.csv", index_label="date")
        for name in matrix:
            train = matrix.loc[:"2024-12-31", name]
            selections.append({"contract": contract, "candidate": name, "selected": name == winner,
                               "train_start": str(train.index.min().date()), "train_end": str(train.index.max().date()),
                               "training_sharpe": float(train.mean() / train.std(ddof=1) * np.sqrt(252))})
        settings = [("selected", winner, "volatility", cost) for cost in [0, 1, 3]]
        settings += [("fixed_default", "window60_smooth5", "volatility", 1),
                     ("momentum", "window60_smooth5", "momentum", 1),
                     ("long_only", "window60_smooth5", "long_only", 1)]
        for label, candidate, strategy, cost in settings:
            # Evaluate holdout from flat independently: even loss cooldown state is not inherited.
            for split, start, end in [("train", "2024-04-01", "2024-12-31"), ("holdout", "2025-01-01", "2100-01-01")]:
                feature = features[candidate]
                subset = feature[(feature.datetime >= start) & (feature.datetime < pd.Timestamp(end) + pd.Timedelta(days=1))].reset_index(drop=True)
                ledger = execute(subset, cost, strategy)
                d = daily_pnl(ledger)
                if split == "holdout":
                    ledger.to_csv(out / f"ledger_{contract}_{label}_{cost}bps.csv.gz", index=False, compression="gzip")
                d.to_csv(out / f"daily_{contract}_{label}_{cost}bps_{split}.csv", index_label="date")
                rows.append({"contract": contract, "split": split, "strategy": label, "candidate": candidate,
                             "cost_bps": cost, "start": str(d.index.min().date()), "end": str(d.index.max().date()),
                             **metrics(d.net_pnl), "gross_pnl": float(d.gross_pnl.sum()), "total_cost": float(d.cost.sum()),
                             "turnover": float(d.turnover.sum()), "completed_trades": ledger.attrs["completed_trades"]})
        provenance["contracts"][contract] = {"input": filename, "raw_rows": len(raw),
            "raw_start": str(raw.datetime.min()), "raw_end": str(raw.datetime.max()), "accepted_rows": len(clean),
            "accepted_start": str(clean.datetime.min()), "accepted_end": str(clean.datetime.max()),
            "rejected_dates": len(rejected), "rejected_rows": int(rejected.rows.sum()),
            "duplicate_timestamp_rows": int(raw.datetime.duplicated().sum()),
            "impossible_ohlc_rows": int(rejected.invalid_ohlc_rows.sum()), "selected_candidate": winner}
        print(f"{contract}: accepted {len(clean)} rows, quarantined {len(rejected)} dates; training selection {winner}", flush=True)
    summary = pd.DataFrame(rows)
    summary.to_csv(out / "summary.csv", index=False)
    pd.DataFrame(legacy).to_csv(out / "legacy_reproduction.csv", index=False)
    pd.DataFrame(selections).to_csv(out / "training_selection.csv", index=False)
    (out / "provenance.json").write_text(json.dumps(provenance, ensure_ascii=False, indent=2), encoding="utf-8")
    display = summary.loc[summary.split.eq("holdout"), ["contract", "strategy", "cost_bps", "days", "annualized_return", "sharpe_ratio", "max_drawdown", "gross_pnl", "total_cost"]]
    text = """# 国债期货波动率择时：2026-10-04 方法修复与冻结数据检验

## 结论边界
原 README 的 T 1.71%、TL 10.06% 年化收益属于旧引擎、零费用、样本内结果，已撤出当前结果区。它们不能证明波动率溢价，更不能证明可交易利润。本次不以收益变好为验收目标。

## 从错误发生处修复
1. **输入质量**：原加载器会静默丢弃重复时间戳。新审计保留全部源行后隔离不可能 OHLC、重复时间、周末和不完整交易日，逐日保存原因。T 有 5 个重复时间戳的额外行；TL 有 92 根不可能 OHLC 和一根周末行。最终 T 隔离 6 日/307 行，TL 隔离 10 日/452 行。未修改价格、未填补缺失 K 线。51 根为本数据的完整日内网格；这不是交易所日历校验，合法的提前收市日亦可能被排除。
2. **执行与跳空**：上一根收盘信号仅在下一根连续 5 分钟 K 线开盘成交；固定入场数量，11:30/15:15 平仓，不跨午休或隔夜。隔夜连续合约拼接涨跌不再被记作持仓盈利，也不进入 ATR 的 true range。日内拼接仍无法靠缺失合约代码的工作簿识别。
3. **实际交易状态**：同向重复信号不重设成本价，反向交易先结算旧仓、计费用与亏损次数，再决定是否进入冷却期。指标阈值只用之前的 K 线。
4. **统计**：每边 0/1/3 bp 是费用加滑点情景而非已验证费率；一单位初始资本、每次一单位名义本金、固定数量、无保证金放大。日损益按初始资本计，净值为 1+累计损益；日收益以期初净值为分母，夏普按日收益及 252 日计算，基准无风险收益为 0（不计现金利息），CAGR 按实际日历跨度。最大回撤包括初始净值 1。
5. **选参**：只声明 9 个候选，2024-04-01 至 2024-12-31 按 1 bp 训练收益选参；2025-01-01 起独立从空仓评估。不使用测试结果选窗口/平滑参数。原始数据此前已被研究，因此这是回溯时间切分，不宣称真正未见过的样本外。

## 后段检验（小数为比例）
"""
    text += display.to_markdown(index=False, floatfmt=".6f")
    text += """

`fixed_default` 固定 60 日窗口/5 根平滑；`momentum` 是同一连续交易时段内过去 20 根方向（不足 20 根不持仓）；`long_only` 为日内做多。三者使用相同执行时点、单位名义本金、费用、平仓和连续亏损限制，但实际持有时段不同，不能据此独立识别波动率因子的因果贡献。至少应检验择时是否优于同一市场的简单方向基准，不能把所有收益叫做波动率溢价。费用计入连续亏损判定，因此改变费率也会改变后续冷却和成交路径，不能机械地把不同费率下的毛损益当成同一组交易。

## 数据与复现
- 逐合约实际起止时间、隔离行数和选中候选见 `provenance.json`；T 可用数据截至 2026-04-24，TL 截至 2026-04-23，未刷新到 2026 年 10 月。
- `legacy_reproduction.csv` 复现旧引擎的**默认参数**，并非重跑历史全部参数搜索所得最佳参数。新旧区间、隔夜暴露、仓位和成本均不同，不能把二者差异全归因为某一个修复。
- `candidate_daily_returns_*.csv` 是可传入 CSCV 的已声明候选日收益矩阵；它不含完整历史搜索集合，不能消除先前多重试验偏差。训练选参表、日损益、成交层账本均已保存。
- `ledger_*.csv.gz` 中 decision_time 为可用决策信息时点，datetime 为成交所在 K 线结束标签；假设开盘时点为其前 5 分钟。下一根开盘可成交是理想化执行假设，未验证信号计算延迟；费用情景不能证明某笔订单实际成交。units 为本根开盘后的数量；gross_pnl 包括连续 K 线开盘跳空及开盘到收盘损益；turnover 包括开平仓，cost = turnover × bps / 10000。
- OHLC 源头、复权/换月规则、逐合约历史尚未核验；日内策略是避开无法计价的隔夜风险的替代研究设定，不是对原隔夜策略真实盈利的恢复。整日隔离也是事后数据质量条件，结果应视为条件性研究证据。
- 未计真实合约整数张数、保证金追加、市场冲击、订单队列与现金利息；没有实盘可执行性或统计显著性的结论。

```bash
python scripts/run_validated_research.py --contract ALL
python -m pytest -q -p no:cacheprovider tests/test_validated_backtest.py
```
"""
    (out / "report.md").write_text(text, encoding="utf-8")
    print(display.to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
