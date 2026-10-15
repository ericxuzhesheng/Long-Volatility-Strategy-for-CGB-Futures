# 国债期货分钟数据与动态对冲研究 | CGB Futures Minute Data and Dynamic Hedging

<p align="center">
  <a href="#zh"><img src="https://img.shields.io/badge/LANGUAGE-%E4%B8%AD%E6%96%87-E84D3D?style=for-the-badge&labelColor=3B3F47" alt="LANGUAGE 中文"></a>
  <a href="#en"><img src="https://img.shields.io/badge/LANGUAGE-ENGLISH-2F73C9?style=for-the-badge&labelColor=3B3F47" alt="LANGUAGE ENGLISH"></a>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.10%2B-3776AB?style=for-the-badge&logo=python&logoColor=white" alt="Python 3.10+">
  <img src="https://img.shields.io/badge/Data-TS%20TF%20T%20TL%20%7C%201min-F2C94C?style=for-the-badge" alt="Four CGB futures, one minute">
  <img src="https://img.shields.io/badge/Research-Dynamic%20Hedging-7AC943?style=for-the-badge" alt="Dynamic Hedging">
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-blue.svg?style=for-the-badge" alt="License MIT"></a>
</p>

<a id="zh"></a>

## 简体中文

当前语言：中文 | [Switch to English](#en)

### 当前研究

覆盖 TS、TF、T、TL 四个国债期货品种，**研究行情仅使用 Tushare，AKShare 只作公开来源交叉核对**，不补齐 Tushare 缺失分钟。以 Taleb《Dynamic Hedging》的 Greeks、离散对冲和流动性风险框架为依据，研究期货与现金对理论日内 ATM 跨式支付的复制。数学采用零利率 Black-76，书籍框架、公式与项目适配见[方法说明](docs/dynamic_hedging.md)。

**当前国债复制实验没有对应的国债期权报价或市场隐含波动率（IV）；输出为复制误差和成本，不能解释为实盘做多波动率利润。** 正 Delta 期货仓位用于复制目标支付；真实买入期权后的 Delta 对冲需要反向期货仓位。初始现金为理论跨式价格，数量允许分数，没有整数张数、保证金或盘口成交模拟。

### 一分钟数据

默认请求 2023-04-21 至运行日，按交易日历更新到最近已完成交易日。本次取数时间为 2026-10-04，四品种均到 **2026-09-30 15:15**；国庆休市期间没有新交易数据。

| 品种 | 期限 | 研究开始 | 完整交易日 | 1 分钟 K 线 |
| --- | --- | --- | ---: | ---: |
| TS | 2 年 | 2023-04-21 | 836 | 213,180 |
| TF | 5 年 | 2023-04-21 | 836 | 213,180 |
| T | 10 年 | 2023-04-21 | 836 | 213,180 |
| TL | 30 年 | 2023-04-24 | 835 | 212,925 |
| 合计 | | | | **852,465** |

每完整日为 09:31–11:30、13:01–15:15 共 255 根，09:30 集合竞价快照另存原始文件。保留实际合约、来源、成交量、持仓量和换月标记，使用前一交易日主力映射；不填补分钟，也不将旧 5 分钟拆成 1 分钟。TL 上市首日缺少前日映射，按规则从下一交易日进入研究。波动率估计使用同一实际合约的历史日线，TL 另有 20 日收益暖启动，因此有 815 个可复制实验日。

AKShare 近期分钟与 Tushare 每品种重合 1,023 根，价格存在差异；分钟聚合与日线也存在差异。TS 零成交分钟约 4.03%，TF 0.43%，T 0.03%，TL 1.24%。保留各源原值及差异，按下一开盘理想成交的结果依赖这些报价，不能证明实际可成交。[数据质量报告](results/minute_dynamic_hedging/data_quality.md)列出核对范围和统计。

### 运行与更新

```bash
pip install -r requirements.txt
python scripts/update_minute_data.py --token-file "D:/Python/tushare token.txt" --token-line 1
python scripts/run_volatility_pipeline.py --contract ALL
python scripts/verify_minute_research.py
python -m pytest -q -p no:cacheprovider tests
```

也可设置 `TUSHARE_TOKEN` 环境变量后省略 Token 参数；文件参数优先。凭据文件只作为数据读取，不执行文件内容。分钟接口需要独立权限，本次已验证文件第 1 行有权限。Token 不写入日志或仓库。

更新器按 28 个日历日分块，复用已完成缓存并补新增片段；`--refresh` 才重新拉取。`data/market/manifest.json` 保存接口参数、取数时间、包版本、失败片段、实际范围和来源。原始数据、分钟 Parquet、逐分钟账本及全量实验明细保留本地，默认不纳入 Git；汇总结果与方法文档可审查。

默认入口运行新的四品种研究，也可直接使用 `python scripts/run_minute_research.py --contract ALL`。`--contract TS/TF/T/TL` 会同时改变训练市场与评估市场，参数可能不同；四品种联合结果使用 ALL。

### 附加期权行情

新增 Tushare IO（沪深300）、HO（上证50）、MO（中证1000）期权数据采集。日线请求从 2019-12-23 起的历史全链，涵盖 OHLC、成交量、持仓量和结算价；各品种实际开始日取决于上市日期。一分钟样本从 2023-04-21 起，以前一交易日成交量为每品种各选一个认购、一个认沽，保留行权价、到期日、合约乘数及选择依据。

```bash
python scripts/update_option_data.py --token-file "D:/Python/tushare token.txt" --token-line 1
python scripts/verify_option_data.py
```

`--minute-start` 控制分钟开始日，`--top-n` 控制每品种每方向的合约数。原始缓存和数据集保存为本地 Parquet；[采集报告](results/option_data/report.md)、[范围记录](results/option_data/provenance.json)与[跨频质量核对](results/option_data/quality.md)标明实际覆盖、失败片段、缺失记录和零报价。分钟样本不是全链，也不保证认购认沽是同一行权价。股指期权不能替代国债期货期权，当前国债复制研究结果不因这次采集而改变。

### 中证2000与相关ETF行情

`scripts/update_csi2000_data.py` 补取中证2000（932000.CSI）日线及 Tushare 基础资料中以它为基准的 ETF 日线、一分钟行情和复权因子，包含普通指数及增强策略产品。ETF 分钟从各自上市日请求，原始报价不复权，成交量和金额的原始单位与换算字段均保留。指数发布前日线属于回溯计算；当前产品名单不能当作历史每一天已上市的投资范围。

```bash
python scripts/update_csi2000_data.py --token-file "D:/Python/tushare token.txt" --token-line 1
python scripts/verify_csi2000_data.py
```

本次凭据没有指数分钟接口权限，不能用 ETF 分钟替代指数分钟。现货指数及 ETF 没有期权持仓量，OHLC 也没有 bid/ask。[采集报告](results/csi2000_data/report.md)、[范围记录](results/csi2000_data/provenance.json)及[质量核对](results/csi2000_data/quality.md)标明实际覆盖和缺口；缓存与 Parquet 保留本地。

### 对冲规则优化与结果

每天开盘设立理论 ATM 跨式目标，日末到期。日线 sigma 只用实验日以前同合约收益：20 日 EWM 年化标准差，至少 20 条有效收益，下限 0.1%。本根收盘 Greeks 决定下一开盘数量，午休持仓计入跳空损益，日末平仓；0/1/3 bp 为每边费用和滑点情景。

比较每 1/5/15 个交易分钟及 Delta 偏离 0.05/0.10 五个候选。2024 年四品种共同 242 日按等权、扣费复制误差 RMSE 选参，选中**每 5 个交易分钟调仓**；行情和计算仍为 **1 分钟**。2025 年起的后段保持参数固定，每品种检验 424 日，至 2026-09-30。

| 品种 | 后段复制误差 RMSE，1 bp/边 |
| --- | ---: |
| TS | 4.83 bp |
| TF | 4.44 bp |
| T | 4.40 bp |
| TL | 10.36 bp |

表中单位为开盘期货名义价值的 bp，**不是收益率**。日线 sigma 包含隔夜风险，而目标按日内交易时钟到期，时间尺度失配、零延迟成交和供应商差异均影响结果。这是回溯时间切分，不能称为严格前瞻或未见样本外验证。

![复制误差](results/minute_dynamic_hedging/replication_errors.png)

[完整报告](results/minute_dynamic_hedging/report.md)保存五个候选与三档成本；[最新行情与模型 Greeks](results/minute_dynamic_hedging/market_and_greeks.csv)、[数据覆盖](results/minute_dynamic_hedging/data_coverage.csv)、[研究设定与来源](results/minute_dynamic_hedging/provenance.json)可直接检查。本地所选后段账本包含 Delta/Gamma/Vega/Theta、模型价值、复制现金与开平换手。

**28 项测试通过**，覆盖 Greeks 有限差分、历史数据约束、下一开盘执行、自融资现金、费用、到期平仓、分钟缺失、主力映射和凭据解析。[独立复算记录](results/minute_dynamic_hedging/verification.json)重建 432,480 根后段 K 线的价格/库存损益、换手、现金及日统计，并复算五个训练候选评分。

### 来源与历史实验

- Taleb, *Dynamic Hedging*, Wiley, 1997：[出版社目录](https://www.wiley-vch.de/en/areas-interest/finance-economics-law/dynamic-hedging-978-0-471-15280-4)。使用其风险管理框架，没有宣称复现付费书中具体策略。
- [LCH/LSEG 期权估值公式](https://www.lseg.com/content/dam/post-trade/en_us/documents/lch/resources/lch-options-valuation-formulas-methodologie.pdf)：Black-76。
- [Tushare 分钟接口](https://tushare.pro/document/2?doc_id=313)、[主力映射](https://tushare.pro/document/2?doc_id=189)、[AKShare 期货接口](https://akshare.akfamily.xyz/data/futures/futures.html)。公开源的近期覆盖不等于免费获得全历史分钟。

**旧 Excel 工作簿已移除，当前输入为 Parquet。** [方法修复记录](results/repair_20261004/report.md)、[Carver 突破实验](results/book_strategy_20261004/report.md)、[旧版报告](results/report.md)保留供审计，其结果属于各自旧数据和方法。旧突破脚本和显式 `--legacy-in-sample` 入口只供历史审计；重跑旧实验需要另行提供原工作簿，当前仓库不再附带。

---

<a id="en"></a>

## English

Current language: English | [切换到中文](#zh)

The default pipeline now studies **one-minute TS, TF, T and TL futures data and dynamic replication**. **Tushare is the sole research price source; AKShare is used only for comparison and never fills missing Tushare bars.** The snapshot contains **852,465 research bars**, ending **2026-09-30 15:15**, the latest completed session at retrieval on 2026-10-04. Each complete session has 255 bars; the opening auction snapshot is retained separately. Prior-day dominant-contract mapping and contract-specific volatility prevent artificial roll PnL. Missing bars are not filled or synthesized from five-minute data.

Taleb's *Dynamic Hedging* supplies the risk framework; zero-rate Black-76 defines a theoretical intraday ATM straddle payoff. **No corresponding Treasury-futures option premium or market IV is used in this replication experiment.** The futures/cash portfolio starts with theoretical model cash and uses positive Delta to replicate a payoff. This is replication-error research, not an actual option or profitable long-volatility backtest. Fractional contracts, ideal next-open execution, zero interest and no margin constraints are assumed.

Five declared policies are compared on 242 common training dates in 2024: every 1/5/15 trading minutes and Delta bands 0.05/0.10. Equal-market replication RMSE after 1 bp per side selects **every 5 minutes**, while all input bars and Greeks remain one-minute. The fixed policy is evaluated over 424 later dates per product, January 2025–September 2026. Later-period RMSE is TS **4.83**, TF **4.44**, T **4.40**, TL **10.36 bp of opening futures notional**, not investment returns. This is a retrospective time split.

Run the commands above to update data, execute the default research, independently reconstruct cashflows and test. A minute-enabled Token may be supplied through a local file or `TUSHARE_TOKEN`; no credentials are exported. Completed historical chunks are cached; `--refresh` refetches them. Raw minute data, full episode details and minute ledgers remain local and ignored by Git. The old Excel workbooks have been removed; historical reports remain for audit, and rerunning old workbook experiments requires supplying the original files.

Read the [method](docs/dynamic_hedging.md), [report](results/minute_dynamic_hedging/report.md), [data quality audit](results/minute_dynamic_hedging/data_quality.md) and [verification receipt](results/minute_dynamic_hedging/verification.json). Source disagreement, zero-volume bars and daily/intraday volatility mismatch limit interpretation. All 28 original tests passed; 432,480 selected later-period ledger rows and five training scores were independently reconstructed.

Additional IO/HO/MO option OHLC, volume and open-interest data are collected by `scripts/update_option_data.py`. Daily chains are requested back to December 2019; selected one-minute histories start in April 2023. Each product's call and put leaders are chosen using previous-open-date volume, with contract lifetimes checked. These samples are neither full minute chains nor necessarily matched straddles, and cannot substitute for Treasury-futures options. See the [option acquisition report](results/option_data/report.md) and [quality audit](results/option_data/quality.md); `scripts/verify_option_data.py` checks source/selection and minute-to-daily differences.

## License

[MIT License](LICENSE). Code is licensed under MIT; data access and redistribution remain subject to each provider's terms. Research results do not establish future profitability.
