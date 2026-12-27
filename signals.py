"""加载日线、计算 N 与 CTA 方向，并用 momo 的主方法覆盖底仓方向。

信号方向的 6 条跟随 momo（cta.divergence_book.primary_switch_position）：
1. 底仓：63/252 日动量压缩为 ±1/0
2. 覆盖：背离与九转都可覆盖（按主方法）
3. 主方法：evaluate_method_choice / _pick_primary（下界中位数>0；曲线中位数；并列比笔数）
4. 方向限制：保存预设的 long_only，不再按股票/商品分组强制覆盖
5. 入场：背离在确认收盘；九转在第 9 根的下一根收盘
6. 持有：该信号自己的尖峰根数（_peak_horizon），不再固定 HOLD_BARS=10

仓位大小、加减仓、止损、袖子等仍由 engine / parameters 负责。
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from parameters import (
    CTA_ROOT,
    FX,
    GROUP,
    HOLD_BARS,
    LOOKBACKS,
    N_WINDOW,
    STOCKS,
    COMMODITIES,
    TICKERS,
    is_fx_ticker,
)

if str(CTA_ROOT) not in sys.path:
    sys.path.insert(0, str(CTA_ROOT))

from cta.config import CACHE_DIR  # noqa: E402
from cta.data import load_market  # noqa: E402
from cta.divergence_book import (  # noqa: E402
    KBE_PRESET,
    _mode,
    _peak_horizon,
    _signal_events,
    _tradingview,
    filtered_signals,
    primary_switch_position,
)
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
        "hold": HOLD_BARS,  # 仅作元数据；真正持有用尖峰根数
        "summary": str(spec.get("summary") or ""),
        "saved_long_only": bool(spec.get("long_only", False)),
    }


def preset_for(ticker: str) -> dict | None:
    """读看板保存预设，保留其 long_only。外汇只做动量，始终返回 None。"""
    if is_fx_ticker(ticker):
        return None
    preset = load_saved_preset(ticker)
    if preset is None:
        return None
    preset = dict(preset)
    preset["group"] = GROUP[ticker]
    return preset


def require_presets(tickers=None) -> dict:
    """股票和商品必须有预设；缺了就停。外汇只走 CTA 动量，跳过预设。"""
    names = list(tickers) if tickers is not None else list(TICKERS)
    presets = {}
    missing = []
    for ticker in names:
        if is_fx_ticker(ticker):
            continue
        preset = preset_for(ticker)
        if preset is None:
            missing.append(ticker)
        else:
            presets[ticker] = preset
    if missing:
        raise FileNotFoundError(
            "以下需要背离/九转的标的缺少预设，已停止，没有编造参数: " + ", ".join(missing)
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
    """tsmom 两档符号平均在 [-1, 1]。>0 买，<0 卖，==0 空。±1 是方向。"""
    out = pd.Series(np.nan, index=forecast.index, dtype=float)
    valid = forecast.notna()
    out = out.mask(valid, 0.0)
    out = out.mask(valid & (forecast > 0), 1.0)
    out = out.mask(valid & (forecast < 0), -1.0)
    return out


def override_source_key(label: str | None) -> str:
    """引擎 lot.source：cta / div / nine。"""
    if not label:
        return "div"
    if "九转" in str(label):
        return "nine"
    return "div"


def build_momo_override_events(daily: pd.DataFrame, preset: dict):
    """与 primary_switch_position 相同的事件构造（入场、符号、尖峰持有、标签）。"""
    tv = _tradingview()
    rules = dict(preset)
    bull, bear = filtered_signals(daily, rules)
    order = int(rules["pivot_order"])
    choice = tv.evaluate_method_choice(
        daily, bull, bear, order, long_only=bool(rules["long_only"]),
    )
    down, up = tv.td_completed_nines(daily.Close)
    n = len(daily)
    events = []
    for side_name, sign, div_sig, nine_sig, div_label, nine_label in (
        ("long", 1.0, bull, down, "底背离", "下跌九转"),
        ("short", -1.0, bear, up, "顶背离", "上涨九转"),
    ):
        side = choice[side_name]
        if not side["adopted"]:
            continue
        if side["primary"] == "divergence":
            hold = _peak_horizon(tv, daily, div_sig, order, short=(sign < 0))
            events.extend(_signal_events(
                daily.index, div_sig, order, sign, hold, div_label, n,
            ))
        elif side["primary"] == "nine":
            hold = _peak_horizon(tv, daily, nine_sig, 1, short=(sign < 0))
            events.extend(_signal_events(
                daily.index, nine_sig, 1, sign, hold, nine_label, n,
            ))
    events.sort(key=lambda item: item[0])
    method = tv.method_choice_summary(choice)
    return events, choice, method


def events_to_entry_arrays(n: int, events: list):
    """同一根上后写入的事件覆盖先前的（与 momo 按入场排序后依次写入一致）。"""
    signs = np.zeros(n, dtype=float)
    holds = np.zeros(n, dtype=int)
    labels = np.empty(n, dtype=object)
    labels[:] = None
    for entry, sign, hold, label in events:
        if 0 <= entry < n:
            signs[entry] = float(sign)
            holds[entry] = int(hold)
            labels[entry] = label
    return signs, holds, labels


def rebuild_momo_direction(n: int, momentum: np.ndarray, events: list):
    """用事件重放 momo 的方向与来源标签，供核对。"""
    position = np.array(momentum, dtype=float, copy=True)
    labels = np.empty(n, dtype=object)
    labels[:] = None
    for entry, sign, hold, label in events:
        end = min(int(entry) + int(hold), n)
        position[entry:end] = float(sign)
        labels[entry:end] = label
    source = np.empty(n, dtype=object)
    for i in range(n):
        if not np.isfinite(position[i]):
            source[i] = None
        elif labels[i] is not None:
            source[i] = labels[i]
        else:
            source[i] = "动量"
    return position, source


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

    preset_used = presets.get(ticker)
    saved = load_saved_preset(ticker)
    saved_long_only = None if saved is None else bool(saved.get("long_only"))

    n = len(daily)
    div = np.zeros(n, dtype=float)
    override_hold = np.zeros(n, dtype=int)
    override_label = np.empty(n, dtype=object)
    override_label[:] = None
    momo_weight = cta_dir.copy()
    momo_source = pd.Series("动量", index=daily.index, dtype=object)
    momo_source = momo_source.mask(cta_dir.isna(), pd.NA)
    method_summary = None
    choice = None

    if preset_used is not None:
        events, choice, method_summary = build_momo_override_events(daily, preset_used)
        div, override_hold, override_label = events_to_entry_arrays(n, events)
        # 与 momo primary_switch_position 对齐（底仓用压缩 CTA ±1/0）
        weight, source, method2 = primary_switch_position(daily, preset_used, cta_dir)
        method_summary = method2 or method_summary
        rebuilt, rebuilt_src = rebuild_momo_direction(n, cta_dir.to_numpy(dtype=float), events)
        # 方向必须与 primary_switch 一致
        w_arr = weight.to_numpy(dtype=float)
        if not np.allclose(
            np.nan_to_num(w_arr, nan=0.0),
            np.nan_to_num(rebuilt, nan=0.0),
            rtol=0,
            atol=0,
            equal_nan=True,
        ):
            # 允许两边同为 nan 的位置；否则报错
            mismatch = np.where(
                np.nan_to_num(w_arr, nan=1e9) != np.nan_to_num(rebuilt, nan=1e9)
            )[0]
            raise RuntimeError(
                f"{ticker} 重放覆盖事件与 primary_switch_position 方向不一致，"
                f"首处 i={int(mismatch[0]) if len(mismatch) else -1}"
            )
        momo_weight = weight
        momo_source = source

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
        "div": div,  # 覆盖入场日的 ±1（背离或九转）
        "override_hold": override_hold,
        "override_label": override_label,
        "momo_weight": momo_weight.to_numpy(dtype=float) if hasattr(momo_weight, "to_numpy") else np.asarray(momo_weight, dtype=float),
        "momo_source": momo_source.to_numpy(dtype=object) if hasattr(momo_source, "to_numpy") else np.asarray(momo_source, dtype=object),
        "forecast": forecast.to_numpy(dtype=float),
        "first_tradable_i": start_i,
        "first_tradable": daily.index[start_i],
        "meta": meta,
        "preset": preset_used,
        "saved_long_only": saved_long_only,
        "forced_long_only": saved_long_only,  # 兼容旧报表字段：现等于保存预设
        "method_summary": method_summary,
        "method_choice": choice,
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
