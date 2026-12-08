# CTA + 背离覆盖 + N 单位加减仓

这是一套**独立目录**里的回测，不改现有 CTA、TradingView、dual-momentum，也不改冻结相关规则项目里的文件。
只读导入 `/workspace/cta` 和 `/workspace/tradingview-like` 的数据与信号函数。

## 实施策略（锁定）

- **采用第二层（L2）、且「未加」**：`layer=2`，`net_scale=None`，`regime=None`。
- **不采用**收盘后等比缩小（net scale），**不采用**冻结相关 regime 作为实施路径。
- **不采用**已删除的「只拦新开与加仓」（原 net cap）。
- **不采用吊灯止损**：实施与后续规则变更均保持 **最新成交价 ± 2N、收盘价触发**（`STOP_MODE=latest_fill`）。`reports/chandelier_gain.md` 与 `output_*_chandelier/` 仅作已归档研究，不作为产品路径。

主交付：11 标的 → `output/`（备份 `output_uncapped/`）。  
扩展名单实验见下文 **13 标的**（`output_13/`），样本与 11 标的不同，**不可混比净值**。

## 术语

| 名称 | 含义 |
|------|------|
| **L1 / 第一层** | 有效信号有方向时**恰好 1 个单位**；不加仓、不用 2N 止损。 |
| **L2 / 第二层** | 完整路径：0.5N 加仓、最多 4 单位、2N 止损、CTA/背离衔接规则见下文。 |
| **未加** | `simulate` 时 **无** `net_scale`、**无** `regime`。不等于「没加新标的」。 |
| **net scale** | 全部收盘决策后，若 \|净名义\| > `SCALE_CAP`×E，所有 lot **同比例缩小**股数（只缩不放大）。 |
| **regime** | 在**未加**路径上叠加 risk-off：按标的与 SPY 的 **60 日相关**平/拦方向。 |
| **corr02** | regime 的一种：`corr_thresh=0.2`，仅当 **\|corr\| > 0.2** 才禁多/禁空；\|corr\|≤0.2 不因相关动仓。`02` = **0.2** 的缩写。默认 regime（`output_regime/`）为 `corr_thresh=0`：`corr>0` 禁多，`corr<0` 禁空。 |

底层信号与成交规则里**不包含** regime（README 旧句「不用 corr regime」指这层）。regime 是**可选后处理**，只用于对照实验。

## 运行

用现有 CTA 虚拟环境（或本目录 `.venv`）：

```bash
cd /workspace/cta-div-n-units   # 本地即本仓库路径

# 11 标的 L2 未加（写到新目录，避免覆盖已交付 output/）
/workspace/cta/.venv/bin/python run.py --out output_rerun

# 可选：在不重跑 engine 时叠加 SPY buy-and-hold 与 360 日 rolling Sharpe
python enrich_benchmark.py output

# 从已有 CSV 刷新对照 manifest / 机制分解 / benchmark（不重跑 engine）
python refresh_study_reports.py

# 13 标的研究向：多目录收成单一对照包（绩效表 + 净值图 + bucket 图），见 reports/research_13/index.md
python study_compare.py

# 只读核对已交付数字
python -m sample_utils verify --suite 13_corr02

# 归档/实验（非实施口径）；`run_regime` / `run_13_regime_corr02` 默认 `--with-benchmark`
python run_regime.py              # 11 标的未加 + regime → output_regime/
python run_13.py                  # 13 标的 L2 未加 → output_13/
python run_13.py --chandelier-stop   # 吊灯止损实验 → output_13_chandelier/
python run_13_regime_corr02.py    # 13 标的未加 + regime corr02 → output_13_regime_corr02/
python run_13_regime_corr02.py --chandelier-stop  # corr02 吊灯 → output_13_regime_corr02_chandelier/
python chandelier_eval.py         # 吊灯 vs 已交付 baseline → reports/chandelier_gain.md
python run_netscale.py            # 仅核对 output_netscale/，默认不重跑覆盖
```

本地若无 `/workspace/cta`，可先 `export CTA_ROOT=/path/to/cta`（见 `parameters.py`）。Python 依赖见 `requirements.txt`。

`UNIT_RISK_PCT`（1%）和 `HOLD_BARS`（10 根）在 `parameters.py` 里标成 **HARD-CODED**，不要改。  
不要搜索或网格 0.5N、4 单位、2N、20 日 N、1%、10 根，也不要搜索 Z、均线、相关窗口、`corr_thresh`、net scale。

样本结束日：`SAMPLE_END = 2026-11-30`（与已交付权益 CSV 对齐）。

## 输出目录

| 目录 | 内容 | 是否实施 |
|------|------|----------|
| `output/`、`output_uncapped/` | 11 标的，L2 **未加** | **是** |
| `output_13/` | 13 标的，L2 **未加** | 扩展名单实验 |
| `output_netscale/` | 11 标的，L2 + 等比缩小 | 否（已交付归档） |
| `output_regime/` | 11 标的，L2 未加 + regime（`corr_thresh=0`） | 否 |
| `output_regime_corr02/` | 11 标的，L2 未加 + regime（\|corr\|>0.2） | 否 |
| `output_13_regime_corr02/` | 13 标的未加 vs corr02 对照 | 否 |
| `output_13_regime_corr02_cta_reenter/` | 13 标的 corr02 + CTA 止损后再进实验 | 否 |
| `output_13_chandelier/` | 13 标的 L2 + 吊灯止损（intrabar） | 否 |
| `output_13_regime_corr02_chandelier/` | 13 标的 corr02 + 吊灯止损 | 否 |
| `reports/research_13/` | **CLI 对照包**（合并三臂 L2，不替代各 `output_*` 明细） | — |
| `reports/chandelier_gain.md` | 吊灯 vs baseline 增益结论 | — |
| `reports/chandelier_ab/` | 吊灯 A/B 净值与 bucket 图 | — |
| `output_14*` | 14 标的（含 ASHR）常量与历史目录 | 名单已 supersede 为 13 |

原 net cap（`output_netcap/`、`run_netcap.py`）已删除。

## 怎么看 / 怎么对照（研究向）

每次 `run_13.py`、`run_13_regime_corr02.py`（或 `--cta-stop-reenter`）跑完后，各 `output_*` 下仍有大量 CSV/PNG。**日常对照只开一处**：

```bash
python study_compare.py
# 然后阅读 reports/research_13/index.md
```

该目录约 6–8 个文件：`variants_summary.csv`、`nav_l2_overlay.png`、`mechanism_buckets_l2.png`、`trades_reason_counts.csv` 等；细节仍点 `index.md` 里链到各目录的 `comparison.md`。

## 名单

### 锁定 11 个（`TICKERS`，袖子 **E/11**）

- **股票**：SPY、KBE、LQD、EWY。背离**只做底**（只开多）。保存预设里 `long_only` 为假也强制只做底。
- **商品**：GLD、SLV、USO、DBA、GSG。背离**顶底都做**。保存为 `long_only=True` 也强制双边。
- **外汇**：USDJPY=X、AUDUSD=X。只 CTA，背离不覆盖。
- **剔除**：IAT、SOXX、UNG。

组合**主样本**共同起点：**2008-01-07**（11 个均可交易日）。

### 13 标的（`TICKERS_13`，袖子 **E/13**）

在原 11 个**之后**追加 **TLT、EWJ**（均归股票，背离只做底）；**不含 ASHR**。  
组合主样本共同起点：**2017-12-01**。只与 `output_13/` 自身或 `output_13_regime_corr02/` 对照，**不与** 11 标的 2008 样本比净值。

AUDUSD 无背离预设；外汇可以缺预设。股票和商品缺预设则程序停止，不编参数。

## 数据

`cta.data` / `load_market`，读 `/workspace/tradingview-like/cache` 里起始日最早的日线（OHLCV）。  
各次运行的缓存元数据写在对应 `output*/cache_meta.csv`。

## 信号（不用看板 live 的 `primary_switch_position`）

- 不做九转，不用 `peak_holds` / 样本内最优持有期，不用看板里的 corr regime / `apply_overlay`。
- **CTA**：`tsmom_forecast(close)`，LOOKBACKS=(63, 252)，两档符号平均 ∈ [-1,1]；>0 买，<0 卖，==0 空（±0.5 表方向）。不用 15% 波动目标或 [-2,2] 仓位上限。
- **背离**：`cta.divergence_book.filtered_signals`；确认日 = `bar_loc(pivot) + pivot_order`。预设：KBE 用 `KBE_PRESET`，其余 `fixed_presets.json`；再按股票/商品分组覆盖 `long_only`。
- **HOLD_BARS=10**：确认日为第 1 根，持有 `confirm..confirm+9`；第 10 段收益到 confirm+10 收盘；confirm+10 回到 CTA。持有期内再确认则平掉重开 1 单位并重设 10 根。

## 成交与盈亏滞后（锁定）

日线收盘成交。收盘 t 决定的仓位只赚 t→下一根收盘价差（与 `daily_pnl` 的 `weight.shift(1)` 一致）。成本 0。止损跳空用触发日收盘价。  
断言：隔夜股数×价差 = 当日美元盈亏；t 新开不赚 t 已走完的涨跌。

## 定仓（锁定）

- 初始权益 100 万；现金无利息。
- 袖子 = **E / N_TICKERS**（11 或 13 等，按名单固定除数；热身或空仓名字份额留在现金）。
- 每单位风险 = 袖子 × **1%**（`UNIT_RISK_PCT`）。
- **N** = 20 日 TR **简单平均**（含当日，非 Wilder）；单位股数 = (0.01×袖子)/N。
- 外汇按价格点数记盈亏，不做 JPY→USD 换算。

## 路径（L2）

- 开仓 1 单位；每收盘最多加 1 次（相对最新成交价 0.5×当日 N），最多 4 单位。
- 止损（默认 **实施**）：**最新一单 ± 2×当日 N**，**收盘价**触发则整笔平仓（`STOP_MODE=latest_fill`，`STOP_TRIGGER=close`）。
- 止损（研究 **吊灯**）：回看 `CHANDELIER_LOOKBACK`（默认 22）根 **high/low** 锚定 ± 2N，**日内 low/high 刺破**触发（`--chandelier-stop`）；见 `reports/chandelier_gain.md`。

## CTA 与背离衔接（锁定）

背离确认覆盖 CTA；持有期内同样加仓与 2N。止损/到期回到 CTA 规则见 `engine.py` 注释。

收盘优先级：记隔夜盈亏 → 背离确认 → 背离持有期止损 → 到期回 CTA → CTA 止损（L2 当根不再进）→ CTA 方向变化 → L2 加仓。

**CTA 止损后**（仅第二层，默认 `CTA_STOP_BLOCK_SAME_DIR=True`）：止损当日当根不再进；跨日上若压缩方向不变则保持空仓，直到换向、变 0，或从背离回到 CTA。  
设 `CTA_STOP_BLOCK_SAME_DIR=False` 或 CLI `--cta-stop-reenter`：止损后**次日**起按正常空仓规则再进（`cta_dir≠0` 即 `CTA开仓`，含同向）。第一层不受此开关影响。

## 两层对照

L1 与 L2 同信号、同成交约定；报告 L2 相对 L1 的增量。基准引擎**未加**时两者都不含 net scale / regime。

## 日历与样本

各标的仅在自己的 bar 上交易；组合日在任一标的有 bar 时更新权益。  
不要把起点不同的净值当同一样本。主样本净值在共同起点重设为 1，并注明当日权益（往往已不是 100 万）。

## 指标

- 年化：(期末净值)^(365.25/日历天数) − 1。
- 波动、夏普：日收益，×√252。
- 最大回撤：净值序列。

## 仓位图（总 / 净）

主样本 L2 图 `equity_portfolio_common.png` 下轴：总仓位 = Σ\|股数×价\|/E，净仓位 = Σ股数×价/E。无 bar 日用最近收盘。数据 `notional_equity_l2_common.csv`。

## SPY buy-and-hold 与滚动夏普（可选）

`enrich_benchmark.py` 可在已有 `equity_*.csv` 上叠加 **SPY buy-and-hold**（组合日历对齐）与 **360 日 rolling Sharpe**（`rolling_sharpe_360d_common.png` / `.csv`）。不改变 engine 结果。

## 收盘后等比缩小（归档，非实施）

`SCALE_CAP=1.0`：决策完成后若 \|净名义\| > E，全体 lot 乘以 E/\|净名义\|。不改成交价与方向状态；缩小后单位不再严格等于 1%/N。见 `engine.apply_net_scale`。不把 regime 叠在 net scale 上。

## 冻结相关 regime（归档，非实施）

**risk-off 信号**（冻结规则）：篮子 SPY、TLT、GLD、DXY，63 日收益相关合成 s；Δs 21 日；Z 为前 180 日 ddof=1；SPY 收盘 **严格低于** 含当日 30 日均线且 **Z>1.25** → t 确认、t+1 生效。缺失视为非 risk-off。不换 BIL。

**已生效 risk-off 日**（对当日有 bar 的标的）：用与账本 SPY 的 60 重叠日 Pearson（`min_periods=60`）：

- `corr_thresh=0`（`output_regime/`）：corr>0 平/禁多，corr<0 平/禁空，corr=0 或缺失不动。
- **corr02**（`corr_thresh=0.2`）：仅 corr>0.2 禁多，corr<-0.2 禁空；\|corr\|≤0.2 不因相关平/拦。

SPY 对自身 corr=+1，risk-off 时 SPY 多头必处理。无 bar 名字不动。regime 平仓不是 CTA 止损。  
13 标的 corr02 对照：`run_13_regime_corr02.py` → `output_13_regime_corr02/comparison.md`。