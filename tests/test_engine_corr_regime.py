"""测试引擎内置 LONG_RISK corr-regime 接入、无双倍滞后、1 单位重进与外汇纯动量口径。"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

PS_ROOT = Path(__file__).resolve().parents[1]
if str(PS_ROOT) not in sys.path:
    sys.path.insert(0, str(PS_ROOT))

import parameters as ps_params  # noqa: E402
from engine import simulate  # noqa: E402
from signals import preset_for, require_presets  # noqa: E402


def _make_book(
    ticker: str,
    dates: pd.DatetimeIndex,
    closes: list[float],
    cta_dirs: list[float],
    n_val: float = 2.0,
    div_dirs: list[float] | None = None,
    group: str = "股票",
) -> dict:
    c = np.asarray(closes, dtype=float)
    n = len(dates)
    div = np.zeros(n, dtype=float) if div_dirs is None else np.asarray(div_dirs, dtype=float)
    return {
        "ticker": ticker,
        "group": group,
        "daily": pd.DataFrame(
            {"Open": c, "High": c + 0.5, "Low": c - 0.5, "Close": c},
            index=dates,
        ),
        "index": dates,
        "open": c,
        "high": c + 0.5,
        "low": c - 0.5,
        "close": c,
        "n": np.full(n, float(n_val), dtype=float),
        "cta": np.asarray(cta_dirs, dtype=float),
        "div": div,
        "override_hold": np.full(n, 5, dtype=int),
        "override_label": np.full(n, None, dtype=object),
        "momo_weight": np.asarray(cta_dirs, dtype=float),
        "momo_source": np.full(n, "动量", dtype=object),
        "forecast": np.asarray(cta_dirs, dtype=float),
        "first_tradable_i": 0,
        "first_tradable": dates[0],
        "meta": {},
        "preset": None,
        "saved_long_only": None,
        "forced_long_only": None,
        "n_bars": n,
        "loc": {pd.Timestamp(ts): i for i, ts in enumerate(dates)},
    }


def test_long_risk_zero_double_lag_and_clean_one_unit_reentry():
    """
    场景：
    - Day 0: KRE 开 1 单位多（close=100, N=2 -> 加仓阈值 101）
    - Day 1: close=101 -> 加至 2 单位
    - Day 2: close=102 -> 加至 3 单位；同时 Day 2 收盘触发 risk-off -> 当日收盘直接平多到 0（无双倍滞后）
      * Day 2 的隔夜盈亏（Day 1->Day 2）仍按 Day 1 的 2 单位入账（无前视偏差）
      * Day 3 的隔夜盈亏（Day 2->Day 3）必须为 0（Day 2 收盘已平多）
    - Day 3: 价格暴跌至 90（远低于原 2N 止损），但处于 risk-off 空仓，不应触发虚拟止损锁
    - Day 4: risk-off 解除，cta 仍为 +1 -> 应干净地以 1 个单位重新进场（不是跳回 3 单位！）
    """
    dates = pd.bdate_range("2025-01-02", periods=6)
    closes = [100.0, 101.0, 102.0, 90.0, 91.0, 93.0]
    cta = [1.0] * 6
    books = {
        "KRE": _make_book("KRE", dates, closes, cta, n_val=2.0, group="股票"),
        "EWJ": _make_book("EWJ", dates, closes, cta, n_val=2.0, group="股票"),
        "SLV": _make_book("SLV", dates, closes, [-1.0] * 6, n_val=2.0, group="商品"),
        "USO": _make_book("USO", dates, closes, cta, n_val=2.0, group="商品"),
    }
    signal_cash = pd.Series([False, False, True, True, False, False], index=dates)
    regime = {
        "signal_union": signal_cash,
        "long_risk": ("KRE", "EWJ", "SLV"),
        "short_risk": (),
    }
    sim = simulate(
        books,
        layer=2,
        tickers=["KRE", "EWJ", "SLV", "USO"],
        n_tickers=4,
        net_scale=None,
        regime=regime,
    )
    pos = sim["position"]
    pnl = sim["pnl"]

    def p(t, d):
        row = pos[(pos["ticker"] == t) & (pos["date"] == d)].iloc[-1]
        return row

    def dpnl(t, d):
        return float(pnl[(pnl["ticker"] == t) & (pnl["date"] == d)]["pnl"].iloc[-1])

    # Day 0: 1 unit; Day 1: 2 units
    assert p("KRE", dates[0])["units"] == 1
    assert p("KRE", dates[1])["units"] == 2
    assert p("EWJ", dates[1])["units"] == 2

    # Day 2 close risk-off: Day 2 overnight PnL still earns Day 1->Day 2 (positive), then flattened at Day 2 close
    assert dpnl("KRE", dates[2]) > 0
    assert p("KRE", dates[2])["units"] == 0
    assert p("KRE", dates[2])["shares"] == pytest.approx(0.0)
    assert p("KRE", dates[2])["action"] == "regime平多"
    assert p("EWJ", dates[2])["units"] == 0
    assert p("EWJ", dates[2])["action"] == "regime平多"

    # Day 3: KRE/EWJ crash to 90, but PnL is 0 because flattened on Day 2 close (no double lag!)
    assert dpnl("KRE", dates[3]) == pytest.approx(0.0)
    assert dpnl("EWJ", dates[3]) == pytest.approx(0.0)
    assert p("KRE", dates[3])["units"] == 0
    # SLV is short on LONG_RISK -> untouched; USO is not in LONG_RISK -> untouched
    assert p("SLV", dates[2])["trade_dir"] == -1
    assert p("SLV", dates[3])["trade_dir"] == -1
    assert p("USO", dates[2])["units"] >= 2

    # Day 4: risk-off ends -> re-enters cleanly at 1 unit (not 2-3 units, and not blocked by virtual stop!)
    assert p("KRE", dates[4])["units"] == 1
    assert p("KRE", dates[4])["trade_dir"] == 1
    assert p("KRE", dates[4])["action"] == "CTA开仓"
    assert p("EWJ", dates[4])["units"] == 1
    assert p("EWJ", dates[4])["action"] == "CTA开仓"


def test_div_blocked_on_risk_off_reenters_when_cleared():
    """背离确认日被 risk-off 拦截后，若仍在持有窗口内且 risk-off 解除，应补开 1 单位。"""
    dates = pd.bdate_range("2025-02-03", periods=5)
    closes = [100.0, 100.0, 100.0, 101.0, 102.0]
    cta = [0.0] * 5
    div = [0.0, 1.0, 0.0, 0.0, 0.0]
    books = {"SPY": _make_book("SPY", dates, closes, cta, n_val=2.0, div_dirs=div)}
    signal_cash = pd.Series([False, True, False, False, False], index=dates)
    sim = simulate(
        books,
        layer=2,
        tickers=["SPY"],
        n_tickers=1,
        regime={"signal_union": signal_cash, "long_risk": ("SPY",), "short_risk": ()},
    )
    pos = sim["position"].set_index("date")
    assert pos.loc[dates[1], "units"] == 0
    assert pos.loc[dates[1], "action"] == "regime拦开仓"
    assert pos.loc[dates[2], "units"] == 1
    assert pos.loc[dates[2], "source"] == "div"


def test_fx_always_momentum_only_even_with_saved_preset():
    """外汇只做动量：即使 fixed_presets.json 里有 USDJPY=X 预设，preset_for 也必须返回 None。"""
    assert ps_params.is_fx_ticker("USDJPY=X") is True
    assert ps_params.is_fx_ticker("AUDUSD=X") is True
    assert ps_params.is_fx_ticker("EURUSD=X") is True
    assert ps_params.is_fx_ticker("SPY") is False
    assert preset_for("USDJPY=X") is None
    assert preset_for("AUDUSD=X") is None
    presets = require_presets(["SPY", "USDJPY=X", "AUDUSD=X"])
    assert "SPY" in presets
    assert "USDJPY=X" not in presets
    assert "AUDUSD=X" not in presets
