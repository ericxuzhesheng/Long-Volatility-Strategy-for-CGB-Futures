# 国债期货波动率归一化突破策略 | Volatility-Scaled Breakout for CGB Futures

<p align="center">
  <a href="#zh"><img src="https://img.shields.io/badge/LANGUAGE-%E4%B8%AD%E6%96%87-E84D3D?style=for-the-badge&labelColor=3B3F47" alt="LANGUAGE 中文"></a>
  <a href="#en"><img src="https://img.shields.io/badge/LANGUAGE-ENGLISH-2F73C9?style=for-the-badge&labelColor=3B3F47" alt="LANGUAGE ENGLISH"></a>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.10%2B-3776AB?style=for-the-badge&logo=python&logoColor=white" alt="Python 3.10+">
  <img src="https://img.shields.io/badge/Asset-CGB%20Futures-F2C94C?style=for-the-badge" alt="CGB Futures">
  <img src="https://img.shields.io/badge/Strategy-Volatility%20Scaled%20Breakout-7AC943?style=for-the-badge" alt="Volatility Scaled Breakout">
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-blue.svg?style=for-the-badge" alt="License MIT"></a>
</p>

<a id="zh"></a>

## 简体中文

当前语言：中文 | [Switch to English](#en)

### 项目定位

依据 Robert Carver《Leveraged Trading》（2019）公开配套材料，将旧版“高波动做空、低波动做多”替换为**多窗口价格突破 + 逆波动率定仓 + 调仓缓冲**。适用于 T、TL 的 5 分钟日内研究；它是方向性趋势策略。仓库原名保留，当前策略名称已修正。[公式、书籍章节和适配说明](docs/book_strategy.md)与[完整结果](results/book_strategy_20261004/report.md)均可复核。

**当前检验没有支持扣费盈利。** 书籍依据约束方法，不保证该方法在国债期货日内数据上有效，也不能证明独立的波动率溢价。

### 策略规则

- **方向**：价格相对历史区间中点的位置，归一化信号至 ±20，按窗口四分之一平滑；三个窗口等权合成。
- **风险**：20 个交易日跨度的日内收益 EWM 波动率，至少 5 日暖启动；1% 名义年化风险预算、0.5% 估计下限，目标仓位按信号强度和逆波动率缩放，最多 1 倍初始资本名义敞口。这些风险参数是项目设定。
- **成本控制**：数量偏离目标超过平均仓位的缓冲才调仓，回到目标数量。固定默认窗口 20/40/80 根、缓冲 10%；训练期选中 40/80/160 根、20%。窗口单位为 **5 分钟 K 线**，不同于原书日线规则。
- **执行**：本根收盘决定下一根开盘数量；11:30/15:15 强制平仓，不跨午休或隔夜。去除时段缺口的信号价格指数和日内持有均属于项目适配。固定初始资金、分数数量，没有保证金收益放大。

### 复现

```bash
pip install -r requirements.txt
python scripts/run_book_research.py --contract ALL
python -m pytest -q -p no:cacheprovider tests
```

`python scripts/run_volatility_pipeline.py --contract ALL` 默认运行同一新策略检验。`--contract T` 或 `TL` 同时限制训练和评估市场，因此选参可能与 ALL 不同。历史原引擎只在显式 `--legacy-in-sample` 下运行；[既有方法修复](results/repair_20261004/report.md)及 `scripts/run_validated_research.py` 保留供审计。

### 训练期优化与后段结果

只比较两组窗口（20/40/80、40/80/160）× 三个缓冲（0%、10%、20%），共 6 个候选。训练期 2024-04-01 至 2024-12-31，在 T/TL 共同日期等资本合并日损益；按日权益收益夏普评分，距最高值不超过 0.10 的候选中选训练换手最少者。后段从 2025-01-01 起独立从空仓执行，不使用后段结果重选参数。训练最高夏普也为负，所选参数只作为研究对照。

| 合约 | 接受数据截止 | 零成本年化 | 每边 1 bp 年化 | 夏普（1 bp） | 最大回撤（1 bp） |
| --- | --- | ---: | ---: | ---: | ---: |
| T | 2026-04-24 | -0.56% | **-7.48%** | -9.58 | 9.76% |
| TL | 2026-04-23 | +0.77% | **-1.88%** | -2.06 | 2.92% |

相对同窗口无缓冲版本，后段换手减少 **T 12.52%、TL 12.54%**，但缓冲不足以抵消成本。1 bp 下旧规则固定参数修复版年化为 T -4.54%、TL -4.44%；新策略并未在两个合约上同时改善净收益。三档成本、去掉逆波动率定仓的对照及固定默认结果都在报告中保留。

![后段净值](results/book_strategy_20261004/holdout_equity.png)

费用 0/1/3 bp 为每边费用加滑点情景，尚未核验真实费率和成交。收益分母为初始研究资本，日权益收益计算夏普（零现金利息），CAGR 按实际日历跨度，回撤包括初始净值 1。1% 风险预算不保证实际组合波动率为 1%。

原数据已被历史研究观察，以上属于**回溯时间切分**；不能称为真正未见样本外。延用数据质量门：T 隔离 6 日/307 行、TL 隔离 10 日/452 行，保留原工作簿，不填补坏价格。工作簿缺乏供应商、逐合约和换月说明，日内拼接仍无法识别；数据未刷新到 2026 年 10 月。交易所日历、真实整数张数、保证金与盘口成交仍待核验。

输出目录保存候选日损益/收益矩阵、训练评分、逐日质量台账、所选信号、成交账本和成本敏感性；[独立复算记录](results/book_strategy_20261004/verification.json)核对了所选后段价格/库存损益、换手、日统计和训练评分。测试覆盖未来数据不影响历史决策、波动率升高减仓、下一开盘执行、反手成本、缓冲和时段平仓。

### 书籍来源

- Robert Carver, *Leveraged Trading*, Harriman House, 2019，第 6、8、10 章。[作者官方配套资源](https://www.systematicmoney.org/leveraged-trading-resources)。
- [公开突破规则](https://github.com/robcarver17/pysystemtrade/blob/master/systems/provided/rules/breakout.py)、[开仓计算](https://docs.google.com/spreadsheets/d/1di2F0HR_Ca3uPOreb6knbFS_ojo-Y1Zn9DTcsAVVJdk/edit)、[调仓计算](https://docs.google.com/spreadsheets/d/1R9ylwxy8TlPaQtGsOxPF3r85JBpMROo8DVM3OsvQjfs/edit)。仅核验公开配套规则，未声称读取或复现整本书。数学独立实现，没有复制作者代码或工作表。

旧文献和旧绩效保留在[历史报告](results/report.md)与既有修复报告，不能作为当前新策略的有效性证据。

---

<a id="en"></a>

## English

Current language: English | [切换到中文](#zh)

This project replaces volatility-state direction guessing with **multi-horizon price breakout, inverse-volatility sizing and position adjustment buffers**, based on public companion resources for Robert Carver's *Leveraged Trading* (2019), chapters 6, 8 and 10. See the [method and primary sources](docs/book_strategy.md) and [reproducible report](results/book_strategy_20261004/report.md). The repository slug is retained; this is a directional strategy.

The implementation adapts daily book rules to 5-minute bars, excludes session gaps from its signal index and closes inventory at lunch and the trading-day end. These are project adaptations, not a reproduction of book performance. Signals formed at a close execute at the next open. Risk budget 1%, volatility floor 0.5% and maximum initial-capital notional 1x are fixed research settings; fractional quantities, fixed initial capital and zero cash interest are assumed.

Two horizon sets (20/40/80 and 40/80/160 **bars**) and three buffers (0/10/20%) form six declared candidates. Selection uses only April–December 2024 common-date, equal-capital pooled T/TL equity returns at 1 bp per side. The lowest-training-turnover candidate within 0.10 Sharpe of the best is selected: **40/80/160 bars, 20% buffer**. Even the best training score is negative. Later evaluation starts flat in January 2025; no later-period refitting is performed.

| Contract | Accepted data end | Zero-cost CAGR | CAGR, 1 bp/side | Sharpe, 1 bp | Max drawdown, 1 bp |
| --- | --- | ---: | ---: | ---: | ---: |
| T | 2026-04-24 | -0.56% | **-7.48%** | -9.58 | 9.76% |
| TL | 2026-04-23 | +0.77% | **-1.88%** | -2.06 | 2.92% |

The buffer reduces later-period turnover by 12.52% for T and 12.54% for TL relative to the same horizons without a buffer. **Profitability after costs is unsupported.** The corrected old fixed-rule comparator returns -4.54% and -4.44% respectively; the new strategy does not improve both markets' net returns. Ablations, costs 0/1/3 bp and all declared training candidates are retained.

Run `python scripts/run_book_research.py --contract ALL` and `python -m pytest -q -p no:cacheprovider tests`. The original pipeline now defaults to this research. Single-contract runs also change the training universe. The [prior repair audit](results/repair_20261004/report.md) and explicit legacy pipeline remain available.

The snapshot has already been used by earlier research, so this is a retrospective temporal split. Data are quarantined without rewriting source prices. Unknown vendor, roll adjustment and intraday splices prevent claims about actual tradable returns; 0/1/3 bp are scenarios, not verified fills. Data have not been refreshed beyond April 2026. Integer contracts, margin calls, market impact and exchange-calendar validation are outside this study. Ledgers, quality records, candidate matrices and independent numerical verification are saved in `results/book_strategy_20261004/`.

## License

[MIT License](LICENSE). For research only. Backtest results do not establish future profitability.
