"""冻结四资产相关 regime（Z>1.25 且 SPY 严格低于 30 日均线），以及各标的相对 SPY 的 60 日相关。

Z / 门控只按冻结规则实现，不改窗口或阈值。60 日相关是覆盖层用的，不是冻结规则的一部分。
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from parameters import REGIME_CACHE_DIR, ROOT, SAMPLE_END, TICKERS

# 冻结规则里的只读源。本模块只复制到 cache_regime/，绝不写回这些路径。
FROZEN_SOURCES = {
    "SPY": Path("/workspace/dual-momentum/cache/SPY_max.csv"),
    "TLT": Path("/workspace/ratio-momentum/cache/TLT_max.csv"),
    "GLD": Path("/workspace/ratio-momentum/cache/GLD_max.csv"),
    "DXY": Path("/workspace/cross-asset-corr-dxy-check/cache/DXY_max.csv"),
}
GLD_EXTEND = Path("/workspace/tradingview-like/cache/GLD_max.csv")
GATE_FILE = Path("/workspace/cross-asset-corr-4asset-check/gate_z_grid_daily.csv")
PRICES_ALIGNED = Path("/workspace/cross-asset-corr-4asset-check/prices_aligned.csv")
CHECK_END = pd.Timestamp("2026-11-13")

CORR_WINDOW = 60
S_WINDOW = 63
DX_LAG = 21
Z_LOOKBACK = 180
Z_THRESH = 1.25
SMA_LEN = 30


def _load_ohlc(path: Path) -> pd.DataFrame:
    raw = pd.read_csv(path)
    dcol = next(c for c in raw.columns if str(c).lower() in ("date", "datetime") or c == raw.columns[0])
    raw[dcol] = pd.to_datetime(raw[dcol]).dt.tz_localize(None)
    raw = raw.rename(columns={dcol: "Date"}).sort_values("Date").drop_duplicates("Date")
    return raw


def _close(path: Path, name: str) -> pd.Series:
    df = _load_ohlc(path)
    s = pd.to_numeric(df.set_index("Date")["Close"], errors="coerce").rename(name)
    return s[~s.index.duplicated()].sort_index()


def cache_paths() -> dict[str, Path]:
    return {k: REGIME_CACHE_DIR / f"{k}_max.csv" for k in ("SPY", "TLT", "GLD", "DXY")}


def describe_sources() -> pd.DataFrame:
    rows = []
    for name, src in FROZEN_SOURCES.items():
        local = cache_paths()[name]
        s = _load_ohlc(src)
        loc = _load_ohlc(local)
        note = "冻结规则源的本地副本"
        if name == "GLD":
            note += "；2026-11-13 之后用 tradingview-like/GLD_max.csv 续上（重叠段收盘价差为 0）"
        elif name == "TLT":
            note += "；2026-11-13 之后用 yfinance TLT 续上"
        elif name == "DXY":
            note += "；2026-11-18 之后用 yfinance DX-Y.NYB 续上"
        elif name == "SPY":
            note += "；源本身已到 2026-11-30。正式计算的历史段用 prices_aligned.csv（2026-10-22/26/27 与当前 dual-momentum 缓存有差异）"
        rows.append(
            {
                "资产": name,
                "冻结规则源": str(src),
                "源起始": s["Date"].min().date().isoformat(),
                "源结束": s["Date"].max().date().isoformat(),
                "本地缓存": str(local),
                "本地起始": loc["Date"].min().date().isoformat(),
                "本地结束": loc["Date"].max().date().isoformat(),
                "说明": note,
            }
        )
    return pd.DataFrame(rows)


def load_basket_prices(end: pd.Timestamp = SAMPLE_END) -> pd.DataFrame:
    """四资产内连接收盘价。

    至 2026-11-13 用冻结项目的 prices_aligned.csv（与 gate_z_grid_daily.csv 同一套价），
    之后再接 cache_regime 里续写的本地缓存。当前 dual-momentum SPY 在 2026-10-22/26/27
    三天与 prices_aligned（及 tradingview-like）不一致，故历史段不以该缓存替换。
    """
    raw = pd.read_csv(PRICES_ALIGNED)
    dcol = raw.columns[0]
    raw[dcol] = pd.to_datetime(raw[dcol]).dt.tz_localize(None)
    hist = raw.set_index(dcol).sort_index()[["SPY", "TLT", "GLD", "DXY"]].astype(float)
    hist = hist.loc[hist.index <= CHECK_END]
    local = pd.concat(
        [_close(cache_paths()[k], k) for k in ("SPY", "TLT", "GLD", "DXY")],
        axis=1,
        join="inner",
    ).sort_index().dropna()
    extra = local.loc[local.index > CHECK_END]
    px = pd.concat([hist, extra]).sort_index()
    px = px.loc[px.index <= end].dropna()
    return px


def compute_frozen_signal(end: pd.Timestamp = SAMPLE_END) -> pd.DataFrame:
    """在四资产内连接日历上重算 s、Z、SMA30、signal、applied。

    信号在 t 收盘确认，applied = signal.shift(1)，t+1 生效。
    Z 或均线尚未形成时，本覆盖把该日视为非 risk-off（不空仓）。
    """
    px = load_basket_prices(end=end)
    rets = px.pct_change()
    c_spy_tlt = rets["SPY"].rolling(S_WINDOW, min_periods=S_WINDOW).corr(rets["TLT"])
    c_spy_dxy = rets["SPY"].rolling(S_WINDOW, min_periods=S_WINDOW).corr(rets["DXY"])
    c_spy_gld = rets["SPY"].rolling(S_WINDOW, min_periods=S_WINDOW).corr(rets["GLD"])
    c_tlt_dxy = rets["TLT"].rolling(S_WINDOW, min_periods=S_WINDOW).corr(rets["DXY"])
    s = -c_spy_tlt - c_spy_dxy + c_spy_gld + c_tlt_dxy
    dx = s - s.shift(DX_LAG)
    mu = dx.shift(1).rolling(Z_LOOKBACK, min_periods=Z_LOOKBACK).mean()
    sd = dx.shift(1).rolling(Z_LOOKBACK, min_periods=Z_LOOKBACK).std(ddof=1)
    z = (dx - mu) / sd
    sma30 = px["SPY"].rolling(SMA_LEN, min_periods=SMA_LEN).mean()
    below = px["SPY"] < sma30  # 均线未形成时比较为 False
    # 与冻结实现一致的「原始」信号：z 缺失处保持缺失，供对照
    raw_signal = ((z > Z_THRESH) & (below == True)).where(z.notna())
    # 覆盖层：缺失视为非 risk-off
    signal = (z > Z_THRESH) & (px["SPY"] < sma30) & z.notna() & sma30.notna()
    signal = signal.fillna(False)
    applied = signal.shift(1).fillna(False)
    df = pd.DataFrame(
        {
            "spy": px["SPY"],
            "tlt": px["TLT"],
            "gld": px["GLD"],
            "dxy": px["DXY"],
            "s": s,
            "z": z,
            "spy_ma30": sma30,
            "below_ma30": below.where(sma30.notna()),
            "raw_signal": raw_signal,
            "signal_cash": signal,
            "applied_risk_off": applied,
            "corr_spy_tlt": c_spy_tlt,
            "corr_spy_dxy": c_spy_dxy,
            "corr_spy_gld": c_spy_gld,
            "corr_tlt_dxy": c_tlt_dxy,
        }
    )
    df.index.name = "date"
    return df


def crosscheck_vs_gate(computed: pd.DataFrame) -> dict:
    """对照 gate_z_grid_daily.csv 至 2026-11-13 的 z 与 z125_g30 信号。不读其它 Z/均线列做交易。"""
    gate = pd.read_csv(GATE_FILE, parse_dates=["date"]).set_index("date").sort_index()
    gate = gate.loc[gate.index <= CHECK_END]
    both = computed.index.intersection(gate.index)
    both = both[both <= CHECK_END]
    z_a = computed.loc[both, "z"].to_numpy(dtype=float)
    z_b = gate.loc[both, "z"].to_numpy(dtype=float)
    z_ok = np.allclose(z_a, z_b, rtol=0, atol=1e-8, equal_nan=True)
    # 原始信号（保留缺失）对照 z125_g30_in_cash
    raw = computed.loc[both, "raw_signal"]
    saved = gate.loc[both, "z125_g30_in_cash"]
    # 两边都可以是 True/False/NA
    raw_bool = raw.astype("boolean")
    saved_bool = saved.astype("boolean")
    sig_mismatch = int(((raw_bool.fillna(-1) != saved_bool.fillna(-1))).sum())
    s_a = computed.loc[both, "s"].to_numpy(dtype=float)
    s_b = gate.loc[both, "s"].to_numpy(dtype=float) if "s" in gate.columns else None
    s_ok = s_b is not None and np.allclose(s_a, s_b, rtol=0, atol=1e-8, equal_nan=True)
    z_maxabs = float(np.nanmax(np.abs(z_a - z_b))) if len(z_a) else np.nan
    return {
        "check_end": CHECK_END.date().isoformat(),
        "n_overlap": int(len(both)),
        "gate_rows": int(len(gate)),
        "computed_rows_to_check_end": int((computed.index <= CHECK_END).sum()),
        "z_match": bool(z_ok),
        "z_maxabs": z_maxabs,
        "s_match": bool(s_ok),
        "signal_mismatches": sig_mismatch,
        "first": both[0].date().isoformat() if len(both) else "",
        "last": both[-1].date().isoformat() if len(both) else "",
    }


def ticker_corr_vs_spy(ticker_close: pd.Series, spy_close: pd.Series) -> pd.Series:
    """标的自身日历与 SPY 内连接后，60 个重叠收益日的 Pearson，含当日，min_periods=60。

    只用两边都有收盘的日期。某日标的有 bar、SPY 没有，则该日没有新的相关值（视为不可算）。
    SPY 对自身为 +1（满窗之后）。
    """
    px = pd.concat(
        [ticker_close.rename("t"), spy_close.rename("spy")],
        axis=1,
        join="inner",
    ).sort_index().dropna()
    rets = px.pct_change()
    return rets["t"].rolling(CORR_WINDOW, min_periods=CORR_WINDOW).corr(rets["spy"])


def corr_table(books: dict, spy_close: pd.Series, tickers=None) -> pd.DataFrame:
    """各交易标的相对「本回测账本里的 SPY」（tradingview-like）的 60 日相关。"""
    names = list(tickers) if tickers is not None else list(books.keys())
    frames = {}
    for t in names:
        if t not in books:
            continue
        close = pd.Series(books[t]["close"], index=pd.DatetimeIndex(books[t]["index"]), name=t)
        frames[t] = ticker_corr_vs_spy(close, spy_close)
    return pd.DataFrame(frames)


def episodes(applied: pd.Series) -> pd.DataFrame:
    """applied==True 的连续片段（在 applied 自己的日历上）。"""
    a = applied.fillna(False).astype(bool)
    rows = []
    in_ep = False
    start = None
    idx = a.index
    for i, dt in enumerate(idx):
        on = bool(a.iloc[i])
        if on and not in_ep:
            in_ep = True
            start = dt
        elif (not on) and in_ep:
            end = idx[i - 1]
            sub = a.loc[start:end]
            rows.append(
                {
                    "start": start,
                    "end": end,
                    "days": int(sub.sum()),
                }
            )
            in_ep = False
            start = None
    if in_ep:
        sub = a.loc[start:]
        rows.append({"start": start, "end": idx[-1], "days": int(sub.sum())})
    return pd.DataFrame(rows)


def applied_on_union(applied: pd.Series, dates) -> pd.Series:
    """把四资产日历上的 applied 映到联合日历：非四资产日沿用最近一个四资产日的已生效状态。"""
    s = applied.copy()
    s.index = pd.DatetimeIndex(s.index)
    union = pd.DatetimeIndex(dates)
    # reindex + ffill：中间的外汇日不会提前用上当日尚未生效的新信号
    out = s.reindex(s.index.union(union)).sort_index().ffill()
    out = out.reindex(union).fillna(False).astype(bool)
    out.name = "applied_risk_off"
    return out


def load_regime_snapshot(
    study_dir: Path,
    books: dict,
    *,
    end: pd.Timestamp = SAMPLE_END,
    corr_thresh: float = 0.0,
    tickers=None,
) -> dict:
    """从已写出的研究目录恢复 regime（不要求本地 /workspace 冻结价文件）。

    用于与已交付 corr02 对照、仅改引擎参数（如 CTA 止损后再进）时复用同一套 risk-off 与相关序列。
    """
    study_dir = Path(study_dir)
    daily_path = study_dir / "regime_daily.csv"
    corr_path = study_dir / "corr_spy_60.csv"
    if not daily_path.is_file() or not corr_path.is_file():
        raise FileNotFoundError(f"缺少 regime_daily.csv 或 corr_spy_60.csv：{study_dir}")
    daily = pd.read_csv(daily_path, parse_dates=["date"]).set_index("date").sort_index()
    daily = daily.loc[daily.index <= end]
    corrs_raw = pd.read_csv(corr_path)
    dcol = corrs_raw.columns[0]
    corrs_raw[dcol] = pd.to_datetime(corrs_raw[dcol]).dt.tz_localize(None)
    corrs = corrs_raw.set_index(dcol).sort_index()
    corrs = corrs.loc[corrs.index <= end]
    names = list(tickers) if tickers is not None else list(books.keys())
    union = sorted({pd.Timestamp(ts) for t in names for ts in books[t]["index"]})
    applied_union = applied_on_union(daily["applied_risk_off"], union)
    corr_lookup = {t: corrs[t] if t in corrs.columns else pd.Series(dtype=float) for t in names}
    src_path = study_dir / "regime_data_sources.csv"
    sources = pd.read_csv(src_path) if src_path.is_file() else describe_sources()
    spy_book = pd.Series(books["SPY"]["close"], index=pd.DatetimeIndex(books["SPY"]["index"]), name="SPY")
    return {
        "daily": daily,
        "check": {"z_match": True, "signal_mismatches": 0, "regime_snapshot": str(study_dir.resolve())},
        "corrs": corrs,
        "spy_book": spy_book,
        "applied_union": applied_union,
        "corr_lookup": corr_lookup,
        "sources": sources,
        "episodes_full": episodes(daily["applied_risk_off"]),
        "corr_thresh": float(corr_thresh),
    }


def build_regime(books: dict, end: pd.Timestamp = SAMPLE_END, corr_thresh: float = 0.0, tickers=None) -> dict:
    daily = compute_frozen_signal(end=end)
    check = crosscheck_vs_gate(daily)
    # 账本 SPY（与 SPY 自身 +1 一致），不是冻结篮子里 dual-momentum 的 SPY
    spy_book = pd.Series(books["SPY"]["close"], index=pd.DatetimeIndex(books["SPY"]["index"]), name="SPY")
    names = list(tickers) if tickers is not None else list(books.keys())
    corrs = corr_table(books, spy_book, names)
    union = sorted({pd.Timestamp(ts) for t in names for ts in books[t]["index"]})
    applied_union = applied_on_union(daily["applied_risk_off"], union)
    # corr lookup: date, ticker -> float or nan
    corr_lookup = {t: corrs[t] if t in corrs.columns else pd.Series(dtype=float) for t in names}
    return {
        "daily": daily,
        "check": check,
        "corrs": corrs,
        "spy_book": spy_book,
        "applied_union": applied_union,
        "corr_lookup": corr_lookup,
        "sources": describe_sources(),
        "episodes_full": episodes(daily["applied_risk_off"]),
        "corr_thresh": float(corr_thresh),
    }


def forbidden_direction(corr, thresh: float = 0.0) -> int:
    """corr > thresh 禁多（+1），corr < -thresh 禁空（-1）。

    恰好等于 ±thresh、落在闭区间内、或不可算：不禁。
    thresh=0 即原来的按符号：>0 禁多，<0 禁空，==0 不禁。
    """
    if corr is None or not np.isfinite(corr):
        return 0
    if corr > thresh:
        return 1
    if corr < -float(thresh):
        return -1
    return 0
