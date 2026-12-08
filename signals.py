"""加载日线、计算 N 与 CTA 方向、用看板预设生成背离确认事件。

不使用 live dashboard 的 primary_switch_position、九转、peak_holds、corr regime。
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from parameters import (
    COMMODITIES,
    CTA_ROOT,
    DIVERGENCE_LONG_ONLY,
    FX,
    GROUP,
    HOLD_BARS,
    LOOKBACKS,
    N_WINDOW,
    STOCKS,
    TICKERS,
)

if str(CTA_ROOT) not in sys.path:
    sys.path.insert(0, str(CTA_ROOT))

from cta.config import CACHE_DIR  # noqa: E402
from cta.data import load_market  # noqa: E402
from cta.divergence_book import KBE_PRESET, _bar_loc, _mode, filtered_signals  # noqa: E402
from cta.forecast import tsmom_forecast  # noqa: E402


def load_saved_preset(ticker: str) -> dict | None:
    if ticker == "KBE":
        preset = dict(KBE_PRESET)
        preset["ticker"] = ticker
        return preset
    path = Path(CACHE_DIR) / "fixed_presets.json"
    if not path.is_file():
        return None
    saved = json.loads(path.read_text())
    spec = saved.get(ticker)
    if not isinstance(spec, dict):
        return None
    return {
        "ticker": ticker,
        "pivot_order": int(spec["pivot_order"]),
        "min_count": int(spec["min_count"]),
        "dedup_bars": int(spec["dedup_bars"]),
        "ma_n": int(spec["ma_n"]),
        "adx_th": None if spec.get("adx_th") in (None, "") else int(spec["adx_th"]),
        "mode": _mode(spec),
        "long_only": bool(spec.get("long_only", False)),
        "hold": HOLD_BARS,
        "summary": str(spec.get("summary") or ""),
        "saved_long_only": bool(spec.get("long_only", False)),
    }


def preset_for(ticker: str) -> dict | None:
    """读看板预设，再用分组规则覆盖 long_only。外汇返回 None。"""
    if ticker in FX:
        return None
    preset = load_saved_preset(ticker)
    if preset is None:
        return None
    preset = dict(preset)
    preset["long_only"] = bool(DIVERGENCE_LONG_ONLY[ticker])
    preset["hold"] = HOLD_BARS
    preset["group"] = GROUP[ticker]
    return preset


def require_presets(tickers=None) -> dict:
    """股票和商品必须有预设；缺了就停，不编参数。外汇缺预设可以。"""
    names = list(tickers) if tickers is not None else list(TICKERS)
    presets = {}
    missing = []
    for ticker in names:
        if ticker in FX:
            continue
        preset = preset_for(ticker)
        if preset is None:
            missing.append(ticker)
        else:
            presets[ticker] = preset
    if missing:
        raise FileNotFoundError(
            "以下需要背离的标的缺少预设，已停止，没有编造参数: " + ", ".join(missing)
        )
    return presets


def true_range(daily: pd.DataFrame) -> pd.Series:
    prev_close = daily["Close"].shift(1)
    tr = pd.concat(
        [
            daily["High"] - daily["Low"],
            (daily["High"] - prev_close).abs(),
            (daily["Low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr


def average_true_range(daily: pd.DataFrame, window: int = N_WINDOW) -> pd.Series:
    """20 日真实波幅的简单平均，含当日。不是 Wilder 平滑。首根因无昨收，TR 为缺失。"""
    return true_range(daily).rolling(window, min_periods=window).mean()


def compress_cta(forecast: pd.Series) -> pd.Series:
    """tsmom 两档符号平均在 [-1, 1]。>0 买，<0 卖，==0 空。±0.5 是方向。"""
    out = pd.Series(np.nan, index=forecast.index, dtype=float)
    valid = forecast.notna()
    out = out.mask(valid, 0.0)
    out = out.mask(valid & (forecast > 0), 1.0)
    out = out.mask(valid & (forecast < 0), -1.0)
    return out


def divergence_confirms(daily: pd.DataFrame, preset: dict) -> pd.Series:
    """确认日 = pivot 时间戳所在 bar + pivot_order。该日收盘覆盖。

    同一根上若有两个确认（极少），后写入的覆盖先前的。
    持有期不在这里展开，由引擎按 HARD-CODED 10 根处理。
    """
    bull, bear = filtered_signals(daily, preset)
    n = len(daily)
    order = int(preset["pivot_order"])
    signs = np.zeros(n, dtype=float)
    events = []
    for timestamp in bull.index:
        confirm = _bar_loc(daily.index, timestamp) + order
        if confirm < n:
            events.append((confirm, 1.0))
    for timestamp in bear.index:
        confirm = _bar_loc(daily.index, timestamp) + order
        if confirm < n:
            events.append((confirm, -1.0))
    events.sort(key=lambda item: (item[0], item[1]))
    for confirm, sign in events:
        signs[confirm] = sign
    return pd.Series(signs, index=daily.index)


def first_tradable_index(cta_dir: pd.Series, n_line: pd.Series) -> int | None:
    ready = cta_dir.notna() & n_line.notna() & (n_line > 0)
    if not bool(ready.any()):
        return None
    return int(np.flatnonzero(ready.to_numpy())[0])


def build_ticker(ticker: str, presets: dict) -> dict:
    daily, _weekly, meta = load_market(ticker)
    close = daily["Close"].astype(float)
    forecast = tsmom_forecast(close, lookbacks=LOOKBACKS)
    cta_dir = compress_cta(forecast)
    n_line = average_true_range(daily, N_WINDOW)
    div = pd.Series(0.0, index=daily.index)
    preset_used = None
    saved_long_only = None
    if ticker not in FX:
        preset_used = presets[ticker]
        saved = load_saved_preset(ticker)
        saved_long_only = None if saved is None else bool(saved.get("long_only"))
        div = divergence_confirms(daily, preset_used)
    start_i = first_tradable_index(cta_dir, n_line)
    if start_i is None:
        raise RuntimeError(f"{ticker} 没有任何一日同时具备 CTA 方向和 N")
    return {
        "ticker": ticker,
        "group": GROUP[ticker],
        "daily": daily,
        "index": daily.index,
        "open": daily["Open"].to_numpy(dtype=float),
        "high": daily["High"].to_numpy(dtype=float),
        "low": daily["Low"].to_numpy(dtype=float),
        "close": close.to_numpy(dtype=float),
        "n": n_line.to_numpy(dtype=float),
        "cta": cta_dir.to_numpy(dtype=float),
        "div": div.to_numpy(dtype=float),
        "forecast": forecast.to_numpy(dtype=float),
        "first_tradable_i": start_i,
        "first_tradable": daily.index[start_i],
        "meta": meta,
        "preset": preset_used,
        "saved_long_only": saved_long_only,
        "forced_long_only": DIVERGENCE_LONG_ONLY.get(ticker),
        "n_bars": len(daily),
        "loc": {pd.Timestamp(ts): i for i, ts in enumerate(daily.index)},
    }


def load_universe(tickers=None) -> dict:
    names = list(tickers) if tickers is not None else list(TICKERS)
    presets = require_presets(names)
    books = {}
    for ticker in names:
        books[ticker] = build_ticker(ticker, presets)
    return books
