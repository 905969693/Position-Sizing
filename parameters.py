"""本回测的写死参数。不要做网格或搜索。

UNIT_RISK_PCT（每单位风险占袖子的比例）标成 HARD-CODED。
HOLD_BARS 仅作尖峰持有缺失时的回退；覆盖持有跟 momo 尖峰根数。
不要顺手改 0.5N / 4 单位 / 2N / 20 日 N。
"""
import os
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent
OUTPUT_DIR = ROOT / "output"


def _resolve_cta_root() -> Path:
    env = os.environ.get("CTA_ROOT")
    if env:
        return Path(env)
    for candidate in (
        ROOT.parent / "momo-mean_reversion",
        ROOT.parent / "cta",
        Path("/workspace/cta"),
    ):
        if (candidate / "cta").is_dir():
            return candidate
    return Path("/workspace/cta")


# 本地可设环境变量 CTA_ROOT、TRADINGVIEW_CACHE（后者由 cta.config 读取，若需可在 cta 侧重定向）
CTA_ROOT = _resolve_cta_root()

# ---------------------------------------------------------------------------
# HARD-CODED，方便改
# ---------------------------------------------------------------------------
UNIT_RISK_PCT = 0.01  # HARD-CODED：每单位风险 = 该 ticker 当日袖子的 1%
HOLD_BARS = 10        # 回退：覆盖信号尖峰持有缺失时用；正常跟 momo _peak_horizon

# ---------------------------------------------------------------------------
# 其余按已拍板规则写死，不做搜索
# ---------------------------------------------------------------------------
INITIAL_EQUITY = 1_000_000.0
N_TICKERS = 11  # 袖子永远是 E / 11，即使有人还在热身或空仓
# 收盘后等比缩小的目标：|净名义| 不得超过 SCALE_CAP * E。只缩小、不放大。
# 这不是已删除的「只拦新开与加仓」（原 NET_CAP / output_netcap）。
SCALE_CAP = 1.0
OUTPUT_UNCAPPED_DIR = ROOT / "output_uncapped"  # 未加净仓位处理的已交付结果，不要覆盖
OUTPUT_NETSCALE_DIR = ROOT / "output_netscale"  # 收盘后等比缩小的已交付结果，不要覆盖
OUTPUT_REGIME_DIR = ROOT / "output_regime"      # 未加路径上、按相关符号的 regime 覆盖（已交付，不要覆盖）
OUTPUT_REGIME_CORR02_DIR = ROOT / "output_regime_corr02"  # 同上，但 |corr|>0.2 才平/拦
REGIME_CACHE_DIR = ROOT / "cache_regime"
SAMPLE_END = pd.Timestamp("2026-11-30")
N_WINDOW = 20   # N = 过去 20 日真实波幅的简单平均（含当日，非 Wilder）
PYRAMID_STEP = 0.5  # 最新一单再朝有利方向走 0.5 * 当日 N，最多加 1 个单位
MAX_UNITS = 4
STOP_MULTIPLE = 2.0  # 止损 = 最新一单加减 2 * 当日 N
# latest_fill：最新成交价 ± 2N；chandelier：回看 L 根 high/low ± 2N（经典吊灯锚定）
STOP_MODE = "latest_fill"
STOP_TRIGGER = "close"  # close | intrabar（吊灯实验常用 intrabar）
CHANDELIER_LOOKBACK = 22
# 第二层 CTA 止损后：True = 空仓时同向信号不再进，直到换向或变 0；False = 次日起按正常 CTA开仓再进（含同向）
CTA_STOP_BLOCK_SAME_DIR = True
LOOKBACKS = (63, 252)  # 与现有 CTA tsmom 一致，不用 15% 波动目标，也不做仓位上限
ANNUALIZATION = 252
COST = 0.0
ROLLING_SHARPE_WINDOW = 360  # 组合日历上滚动夏普（日收益，252 年化）
SPY_BENCHMARK = "SPY"

# 名单锁定。股票/商品信号方向的 long_only 跟保存预设（momo）；外汇只做 CTA 动量，永不覆盖。
STOCKS = ("SPY", "KBE", "LQD", "EWY")
COMMODITIES = ("GLD", "SLV", "USO", "DBA", "GSG")
FX = ("USDJPY=X", "AUDUSD=X")  # 外汇只走 CTA 动量，背离/九转永不覆盖
TICKERS = STOCKS + COMMODITIES + FX
GROUP = {}
GROUP.update({t: "股票" for t in STOCKS})
GROUP.update({t: "商品" for t in COMMODITIES})
GROUP.update({t: "外汇" for t in FX})


def is_fx_ticker(ticker: str) -> bool:
    """外汇只走 CTA 动量：在 FX 名单、分组为外汇，或代码以 =X/_X 结尾均视为外汇。"""
    upper = str(ticker).upper()
    return (
        ticker in FX
        or GROUP.get(ticker) == "外汇"
        or upper.endswith("=X")
        or upper.endswith("_X")
    )

# 保留旧字典供 13/14 研究脚本对照；实施版 L2 信号方向不再读取它。
DIVERGENCE_LONG_ONLY = {t: True for t in STOCKS}
DIVERGENCE_LONG_ONLY.update({t: False for t in COMMODITIES})

# 14 标的名单（VY 2026-12-01）：均归为股票，背离只做底。
# 决策顺序 = 原 11 个（TICKERS）之后追加 TLT、ASHR、EWJ。不要插到股票组中间。
# 不改上面的 TICKERS / N_TICKERS，以免旧脚本和已交付的 11 标的结果改义。
STOCKS_14 = STOCKS + ("TLT", "ASHR", "EWJ")
TICKERS_14 = TICKERS + ("TLT", "ASHR", "EWJ")
N_TICKERS_14 = 14
OUTPUT_14_DIR = ROOT / "output_14"
OUTPUT_14_REGIME_CORR02_DIR = ROOT / "output_14_regime_corr02"

# 13 标的名单（VY 2026-12-01 t131）：从 14 名里去掉 ASHR。决策顺序 = 原 11 个之后追加 TLT、EWJ。
# 不改上面的 TICKERS / N_TICKERS，也不删 14 标的常数与已跑结果。
STOCKS_13 = STOCKS + ("TLT", "EWJ")
TICKERS_13 = TICKERS + ("TLT", "EWJ")
N_TICKERS_13 = 13
OUTPUT_13_DIR = ROOT / "output_13"
OUTPUT_13_REGIME_CORR02_DIR = ROOT / "output_13_regime_corr02"
OUTPUT_13_REGIME_CORR02_CTA_REENTER_DIR = ROOT / "output_13_regime_corr02_cta_reenter"
OUTPUT_13_CHANDELIER_DIR = ROOT / "output_13_chandelier"
OUTPUT_13_REGIME_CORR02_CHANDELIER_DIR = ROOT / "output_13_regime_corr02_chandelier"
GROUP.update({t: "股票" for t in ("TLT", "ASHR", "EWJ")})
DIVERGENCE_LONG_ONLY.update({t: True for t in ("TLT", "ASHR", "EWJ")})
