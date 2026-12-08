"""指标、图表、单位归因、用真实成交做的算例。中文标签，CJK 字体。"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager

from parameters import ANNUALIZATION, OUTPUT_DIR, ROLLING_SHARPE_WINDOW, SPY_BENCHMARK, TICKERS, UNIT_RISK_PCT

_CJK = (
    "Noto Sans CJK SC",
    "Noto Serif CJK SC",
    "PingFang SC",
    "Heiti SC",
    "Noto Sans CJK TC",
    "Droid Sans Fallback",
)
_available = {font.name for font in font_manager.fontManager.ttflist}
for _name in _CJK:
    if _name in _available:
        plt.rcParams["font.sans-serif"] = [_name, "DejaVu Sans"]
        break
plt.rcParams["axes.unicode_minus"] = False


def _ensure_out(path: Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def slice_equity(equity: pd.Series, start, end=None) -> pd.Series:
    s = equity.sort_index()
    s = s.loc[s.index >= pd.Timestamp(start)]
    if end is not None:
        s = s.loc[s.index <= pd.Timestamp(end)]
    return s


def nav_from_equity(equity: pd.Series, start) -> pd.Series:
    s = slice_equity(equity, start)
    if s.empty:
        return s
    base = float(s.iloc[0])
    if base == 0 or not np.isfinite(base):
        return s * np.nan
    return s / base


def daily_returns_from_equity(equity: pd.Series) -> pd.Series:
    return equity.sort_index().pct_change()


def spy_close_series(books: dict | None = None, position: pd.DataFrame | None = None) -> pd.Series:
    if books is not None and SPY_BENCHMARK in books:
        daily = books[SPY_BENCHMARK]["daily"]
        close = daily["Close"].astype(float)
        close.index = pd.to_datetime(close.index)
        return close.sort_index()
    if position is not None and not position.empty:
        sub = position[position["ticker"] == SPY_BENCHMARK].copy()
        sub["date"] = pd.to_datetime(sub["date"])
        sub = sub.sort_values("date").drop_duplicates("date", keep="last")
        return pd.Series(sub["close"].astype(float).values, index=sub["date"], name=SPY_BENCHMARK)
    raise ValueError("需要 books 或含 SPY 的 position 才能构造 buy-and-hold 基准")


def buy_hold_nav_on_calendar(close: pd.Series, calendar: pd.DatetimeIndex | pd.Index, start) -> pd.Series:
    cal = pd.DatetimeIndex(pd.DatetimeIndex(calendar).sort_values().unique())
    px = close.reindex(cal).ffill()
    start_ts = pd.Timestamp(start)
    sub = px.loc[px.index >= start_ts]
    if sub.empty:
        return sub
    base = float(sub.iloc[0])
    if base <= 0 or not np.isfinite(base):
        return sub * np.nan
    return sub / base


def buy_hold_returns_on_calendar(close: pd.Series, calendar: pd.DatetimeIndex | pd.Index, start) -> pd.Series:
    cal = pd.DatetimeIndex(pd.DatetimeIndex(calendar).sort_values().unique())
    px = close.reindex(cal).ffill()
    px = px.loc[px.index >= pd.Timestamp(start)]
    return px.pct_change()


def spy_buy_hold(
    calendar: pd.DatetimeIndex | pd.Index,
    start,
    *,
    books: dict | None = None,
    position: pd.DataFrame | None = None,
) -> tuple[pd.Series, pd.Series]:
    close = spy_close_series(books=books, position=position)
    nav = buy_hold_nav_on_calendar(close, calendar, start)
    rets = buy_hold_returns_on_calendar(close, calendar, start)
    return nav, rets


def rolling_sharpe(returns: pd.Series, window: int = ROLLING_SHARPE_WINDOW) -> pd.Series:
    r = returns.sort_index()
    mu = r.rolling(window, min_periods=window).mean()
    sd = r.rolling(window, min_periods=window).std()
    return mu / sd * np.sqrt(ANNUALIZATION)


def rolling_sharpe_table(
    series: dict[str, pd.Series], window: int = ROLLING_SHARPE_WINDOW
) -> pd.DataFrame:
    parts = {name: rolling_sharpe(rets, window) for name, rets in series.items()}
    out = pd.DataFrame(parts).sort_index()
    out.index.name = "date"
    return out


def plot_rolling_sharpe(
    path: Path,
    title: str,
    series: list,
    start_label: str,
    window: int = ROLLING_SHARPE_WINDOW,
) -> None:
    fig, ax = plt.subplots(figsize=(11, 4.8))
    for name, rets, style in series:
        if rets is None or rets.empty:
            continue
        rs = rolling_sharpe(rets, window)
        ax.plot(rs.index, rs.to_numpy(), style, lw=1.2, label=name)
    ax.axhline(0.0, color="#444", lw=0.7, zorder=0)
    ax.set_title(title, fontsize=11)
    ax.set_ylabel(f"滚动夏普（{window} 日，252 年化）")
    ax.grid(True, alpha=0.3)
    ax.legend(frameon=False)
    fig.autofmt_xdate()
    fig.text(0.01, 0.01, start_label, fontsize=8, color="#333")
    fig.subplots_adjust(left=0.08, right=0.98, top=0.90, bottom=0.18)
    path = _ensure_out(path)
    fig.savefig(path, dpi=120)
    plt.close(fig)


def performance(nav: pd.Series, returns: pd.Series, end_equity: float | None = None) -> dict:
    nav = nav.dropna()
    ret = returns.dropna()
    # 与净值起点对齐：起点当日净值已经定为 1，收益从次日开始
    if nav.empty:
        return {
            "起始": "",
            "结束": "",
            "样本天数": 0,
            "年化收益": np.nan,
            "年化波动": np.nan,
            "夏普": np.nan,
            "最大回撤": np.nan,
            "期末净值": np.nan,
            "期末权益": end_equity if end_equity is not None else np.nan,
        }
    start = nav.index[0]
    end = nav.index[-1]
    ret = ret.loc[ret.index > start]
    ret = ret.loc[ret.index <= end]
    calendar_days = (pd.Timestamp(end) - pd.Timestamp(start)).days
    years = calendar_days / 365.25 if calendar_days > 0 else np.nan
    end_nav = float(nav.iloc[-1])
    if years and years > 0 and end_nav > 0 and np.isfinite(end_nav):
        cagr = end_nav ** (1.0 / years) - 1.0
    else:
        cagr = np.nan
    if len(ret) >= 2 and float(ret.std()) > 0 and np.isfinite(ret.std()):
        vol = float(ret.std() * np.sqrt(ANNUALIZATION))
        sharpe = float(ret.mean() / ret.std() * np.sqrt(ANNUALIZATION))
    else:
        vol = np.nan
        sharpe = np.nan
    peak = nav.cummax()
    max_dd = float((nav / peak - 1.0).min()) if len(nav) else np.nan
    return {
        "起始": pd.Timestamp(start).date().isoformat(),
        "结束": pd.Timestamp(end).date().isoformat(),
        "样本天数": int(len(ret)),
        "日历天数": int(calendar_days),
        "年化收益": cagr,
        "年化波动": vol,
        "夏普": sharpe,
        "最大回撤": max_dd,
        "期末净值": end_nav,
        "期末权益": float(end_equity) if end_equity is not None else float(nav.iloc[-1]),
    }


def yearly_returns(equity: pd.Series, start) -> pd.DataFrame:
    s = slice_equity(equity, start)
    if len(s) < 2:
        return pd.DataFrame(columns=["年", "收益率", "起始权益", "结束权益", "是否完整年"])
    rows = []
    start_ts = pd.Timestamp(s.index[0])
    end_ts = pd.Timestamp(s.index[-1])
    prev_e = float(s.iloc[0])
    prev_label = start_ts
    for year in range(start_ts.year, end_ts.year + 1):
        chunk = s[s.index.year == year]
        if chunk.empty:
            continue
        e1 = float(chunk.iloc[-1])
        ret = e1 / prev_e - 1.0 if prev_e else np.nan
        year_start = max(start_ts, pd.Timestamp(f"{year}-01-01"))
        year_end = min(end_ts, pd.Timestamp(f"{year}-12-31"))
        complete = (
            year_start.month == 1
            and year_start.day == 1
            and year_end.month == 12
            and year_end.day == 31
        )
        # 完整年按日历：样本内该年从 1 月第一个交易日之前已有净值，且做到 12 月
        has_full = (
            start_ts <= pd.Timestamp(f"{year}-01-01")
            and end_ts >= chunk.index[-1]
            and chunk.index[0].month <= 1
            and chunk.index[-1].month == 12
            and year > start_ts.year
        )
        rows.append(
            {
                "年": year,
                "收益率": ret,
                "起始权益": prev_e,
                "结束权益": e1,
                "是否完整年": bool(has_full),
                "年内第一日": chunk.index[0].date().isoformat(),
                "年内最后一日": chunk.index[-1].date().isoformat(),
            }
        )
        prev_e = e1
    return pd.DataFrame(rows)


def sleeve_equity(pnl: pd.DataFrame, equity: pd.DataFrame, ticker: str) -> pd.Series:
    """用当日盈亏 / 昨日内袖子，把该 ticker 的袖子收益复利成净值（起点另定）。

    袖子每天按共享 E/11 重置，这条净值不是独立账户，只用于看该标的袖子回报。
    """
    sub = pnl[pnl["ticker"] == ticker].sort_values("date").copy()
    if sub.empty:
        return pd.Series(dtype=float)
    e = equity["equity"].sort_index()
    # 记账用的隔夜仓，是按上一根有决策日的袖子定的。
    # 上一根组合日的 E/11。组合日历可能比该 ticker 密（有别人的 bar）。
    lagged_e = e.shift(1)
    sleeve_lag = lagged_e.reindex(sub["date"].map(pd.Timestamp).values) / 11.0
    # reindex above may fail because sub dates vs equity index. Safer merge:
    eq = e.reset_index().rename(columns={"date": "date"})
    eq["sleeve"] = eq["equity"] / 11.0
    eq["sleeve_lag"] = eq["sleeve"].shift(1)
    merged = sub.merge(eq[["date", "sleeve_lag", "equity"]], on="date", how="left")
    ret = merged["pnl"] / merged["sleeve_lag"]
    ret = ret.where(merged["sleeve_lag"].abs() > 1e-12, 0.0)
    out = pd.Series(ret.to_numpy(), index=pd.to_datetime(merged["date"]), name=ticker)
    return out


def compound_nav(returns: pd.Series, start) -> pd.Series:
    r = returns.sort_index()
    r = r.loc[r.index >= pd.Timestamp(start)]
    if r.empty:
        return r
    # 起点当日：若该日已有收益（来自更早开的仓），仍把净值从该日收盘定为 1，
    # 即该日收益不计入这条可比净值；从次日开始复利。
    nav = pd.Series(1.0, index=r.index, dtype=float)
    if len(r) >= 2:
        growth = (1.0 + r.iloc[1:].fillna(0.0)).cumprod()
        nav.iloc[1:] = growth.to_numpy()
    return nav


def unit_occupancy(position: pd.DataFrame, start=None) -> pd.DataFrame:
    df = position.copy()
    if start is not None:
        df = df[df["date"] >= pd.Timestamp(start)]
    df = df[df["tradable"] == True]  # noqa: E712
    rows = []
    for ticker, sub in df.groupby("ticker"):
        counts = sub["units"].value_counts(normalize=False)
        total = len(sub)
        row = {"标的": ticker, "样本天数": total}
        for u in range(0, 5):
            n = int(counts.get(u, 0))
            row[f"{u}个单位天数"] = n
            row[f"{u}个单位占比"] = n / total if total else np.nan
        rows.append(row)
    return pd.DataFrame(rows)


def attribution(closed: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """按真实成交的 lot 归因：第 1 个单位 vs 第 2–4 个单位。不编造。"""
    if closed is None or closed.empty:
        empty = pd.DataFrame()
        return empty, empty
    df = closed.copy()
    df["fill_date"] = pd.to_datetime(df["fill_date"])
    df["date"] = pd.to_datetime(df["date"])
    df["持有根数"] = (df["date"] - df["fill_date"]).dt.days
    # 根数按日历日差只是辅助；另用交易日差更好，这里同时给出价格变动盈亏本身。
    df["later"] = df["unit_rank"] >= 2
    by_rank_rows = []
    for ticker, sub in df.groupby("ticker"):
        for rank, g in sub.groupby("unit_rank"):
            by_rank_rows.append(
                {
                    "标的": ticker,
                    "单位序号": int(rank),
                    "笔数": int(len(g)),
                    "累计美元盈亏": float(g["pnl"].sum()),
                    "平均每笔美元盈亏": float(g["pnl"].mean()),
                    "盈利笔数": int((g["pnl"] > 0).sum()),
                    "亏损笔数": int((g["pnl"] < 0).sum()),
                }
            )
        g1 = sub[sub["unit_rank"] == 1]
        gL = sub[sub["unit_rank"] >= 2]
        by_rank_rows.append(
            {
                "标的": ticker,
                "单位序号": "2-4合计",
                "笔数": int(len(gL)),
                "累计美元盈亏": float(gL["pnl"].sum()) if len(gL) else 0.0,
                "平均每笔美元盈亏": float(gL["pnl"].mean()) if len(gL) else np.nan,
                "盈利笔数": int((gL["pnl"] > 0).sum()) if len(gL) else 0,
                "亏损笔数": int((gL["pnl"] < 0).sum()) if len(gL) else 0,
            }
        )
    rank_table = pd.DataFrame(by_rank_rows)

    # 只在真正加过仓的交易里，比较单位 1 和后加单位（同一笔交易用平仓日+方向+来源近似成组）
    df["trade_id"] = (
        df["ticker"].astype(str)
        + "|"
        + df["date"].dt.strftime("%Y-%m-%d")
        + "|"
        + df["reason"].astype(str)
        + "|"
        + df["direction"].astype(str)
        + "|"
        + df["source"].astype(str)
    )
    # 同一根平掉的全部 lot 视为同一笔交易
    df["trade_id"] = (
        df["ticker"].astype(str)
        + "|"
        + df["date"].dt.strftime("%Y-%m-%d")
        + "|"
        + df["reason"].astype(str)
        + "|"
        + df["direction"].astype(str)
    )
    trade_rows = []
    for trade_id, g in df.groupby("trade_id"):
        ranks = set(g["unit_rank"].tolist())
        if max(ranks) < 2:
            continue
        p1 = float(g.loc[g["unit_rank"] == 1, "pnl"].sum())
        pL = float(g.loc[g["unit_rank"] >= 2, "pnl"].sum())
        trade_rows.append(
            {
                "标的": g["ticker"].iloc[0],
                "平仓日": g["date"].iloc[0],
                "方向": int(g["direction"].iloc[0]),
                "来源": g["source"].iloc[0],
                "原因": g["reason"].iloc[0],
                "最大单位数": int(g["unit_rank"].max()),
                "单位1盈亏": p1,
                "后加单位盈亏": pL,
                "后加是否多于单位1": bool(pL > p1),
            }
        )
    trades = pd.DataFrame(trade_rows)
    return rank_table, trades


def pick_examples(sim: dict, books: dict, n_each: int = 2) -> pd.DataFrame:
    """从真实成交里挑开仓、加仓、止损、背离覆盖的算例，写出 E、袖子、N、股数、成交价、止损。"""
    opened = sim["opened"]
    if opened is None or opened.empty:
        return pd.DataFrame()
    pos = sim["position"]
    eq = sim["equity"]
    rows = []

    def add_from(sub, kind, limit):
        if sub.empty:
            return
        for _, ev in sub.head(limit).iterrows():
            date = pd.Timestamp(ev["date"])
            ticker = ev["ticker"]
            e_row = eq.loc[date] if date in eq.index else None
            equity = float(ev["equity"]) if "equity" in ev and np.isfinite(ev.get("equity", np.nan)) else (
                float(e_row["equity"]) if e_row is not None else np.nan
            )
            sleeve = equity / 11.0 if np.isfinite(equity) else np.nan
            n_value = float(ev["n"])
            shares = float(ev["shares"])
            fill = float(ev["fill_price"])
            stop = ev.get("stop", np.nan)
            risk = abs(shares) * n_value if np.isfinite(n_value) else np.nan
            rows.append(
                {
                    "类型": kind,
                    "标的": ticker,
                    "日期": date.date().isoformat(),
                    "账户权益E": equity,
                    "袖子E/11": sleeve,
                    "当日N": n_value,
                    "单位股数绝对值": abs(shares),
                    "有符号股数": shares,
                    "成交价": fill,
                    "止损价": stop,
                    "1%袖子": sleeve * UNIT_RISK_PCT if np.isfinite(sleeve) else np.nan,
                    "股数xN": risk,
                    "单位序号": int(ev["unit_rank"]),
                    "方向": int(ev["direction"]),
                    "来源": ev.get("source", ""),
                    "原因": ev.get("reason", ""),
                }
            )

    opens = opened[opened["reason"].isin(["CTA开仓", "CTA换向开仓"])]
    adds = opened[opened["reason"] == "加仓"]
    divs = opened[opened["reason"] == "背离开仓"]
    backs = opened[opened["reason"].str.contains("回到CTA", na=False)]
    add_from(opens, "开仓", n_each + 2)
    add_from(adds, "加仓", n_each + 2)
    add_from(divs, "背离开仓", n_each)
    add_from(backs, "回到CTA", n_each)
    # 再补共同样本之后、以及一笔空头，便于核对 1%/N
    cut = pd.Timestamp("2008-01-07")
    add_from(opens[pd.to_datetime(opens["date"]) >= cut], "开仓（共同样本后）", 2)
    add_from(adds[pd.to_datetime(adds["date"]) >= cut], "加仓（共同样本后）", 2)
    shorts = opens[opens["direction"] < 0]
    add_from(shorts, "空头开仓", 2)
    short_adds = adds[adds["direction"] < 0]
    add_from(short_adds, "空头加仓", 1)

    closed = sim["closed"]
    if closed is not None and not closed.empty:
        pos_idx = pos.set_index(["date", "ticker"])
        for kind, reason in (("CTA止损", "CTA止损"), ("背离止损", "背离持有期止损"), ("背离到期", "背离到期")):
            sub = closed[closed["reason"] == reason]
            for _, ev in sub.head(n_each).iterrows():
                date = pd.Timestamp(ev["date"])
                ticker = ev["ticker"]
                try:
                    pr = pos_idx.loc[(date, ticker)]
                    if isinstance(pr, pd.DataFrame):
                        pr = pr.iloc[0]
                    equity = float(pr["equity"])
                    n_value = float(pr["n"])
                    sleeve = float(pr["sleeve"])
                    stop = pr.get("stop", np.nan)
                except KeyError:
                    equity = np.nan
                    n_value = np.nan
                    sleeve = np.nan
                    stop = np.nan
                # 平仓当日的 position.stop 已是新仓止损（例如止损后回到 CTA）。
                # 这里必须用被平掉的 lot 里最新一单的成交价，加当日 N 回算当时的止损。
                same = sub[pd.to_datetime(sub["date"]).eq(date) & (sub["ticker"] == ticker)]
                if not same.empty and np.isfinite(n_value):
                    latest_fill = float(same.sort_values("unit_rank")["fill_price"].iloc[-1])
                    direction = int(ev["direction"])
                    if direction > 0:
                        stop = latest_fill - 2.0 * n_value
                    else:
                        stop = latest_fill + 2.0 * n_value
                rows.append(
                    {
                        "类型": kind,
                        "标的": ticker,
                        "日期": date.date().isoformat(),
                        "账户权益E": equity,
                        "袖子E/11": sleeve,
                        "当日N": n_value,
                        "单位股数绝对值": abs(float(ev["shares"])),
                        "有符号股数": float(ev["shares"]),
                        "成交价": float(ev["exit_price"]),
                        "止损价": stop,
                        "1%袖子": sleeve * UNIT_RISK_PCT if np.isfinite(sleeve) else np.nan,
                        "股数xN": abs(float(ev["shares"])) * n_value if np.isfinite(n_value) else np.nan,
                        "单位序号": int(ev["unit_rank"]),
                        "方向": int(ev["direction"]),
                        "来源": ev.get("source", ""),
                        "原因": ev.get("reason", ""),
                    }
                )
    return pd.DataFrame(rows)


def _style(ax, title, ylabel):
    ax.set_title(title)
    ax.set_ylabel(ylabel)
    ax.grid(True, alpha=0.3)
    ax.legend(frameon=False)
    ax.figure.autofmt_xdate()


def plot_portfolio(path: Path, title: str, series: list, start_label: str) -> None:
    fig, ax = plt.subplots(figsize=(11, 5.8))
    for name, nav, style in series:
        if nav is None or nav.empty:
            continue
        ax.plot(nav.index, nav.to_numpy(), style, lw=1.4, label=name)
    ax.set_title(title, fontsize=11)
    ax.set_ylabel("净值")
    ax.grid(True, alpha=0.3)
    ax.legend(frameon=False)
    fig.autofmt_xdate()
    fig.text(0.01, 0.01, start_label, fontsize=8, color="#333")
    fig.subplots_adjust(left=0.08, right=0.98, top=0.90, bottom=0.18)
    path = _ensure_out(path)
    fig.savefig(path, dpi=120)
    plt.close(fig)



def position_from_shares(
    position: pd.DataFrame, equity: pd.DataFrame, start=None
) -> pd.DataFrame:
    """每个交易日收盘后的组合总名义、净名义及各自占权益。

    与 engine 一致：当日有 bar 用当日收盘和当日收盘后股数；
    当日没有 bar 的标的，用最近一次收盘和当时仍持有的股数。
    总名义 = Σ |股数 × 价|；净名义 = Σ 股数 × 价（多头为正，空头为负）。
    分母是当日先记完隔夜盈亏后的权益（成交成本为 0，收盘调仓不改 E）。
    """
    pos = position.copy()
    eq = equity.copy()
    pos["date"] = pd.to_datetime(pos["date"])
    if "date" not in eq.columns:
        eq = eq.reset_index()
        if eq.columns[0] != "date":
            eq = eq.rename(columns={eq.columns[0]: "date"})
    eq["date"] = pd.to_datetime(eq["date"])
    eqi = eq.set_index("date").sort_index()
    signed = pd.DataFrame(index=eqi.index)
    gross = pd.DataFrame(index=eqi.index)
    for ticker, g in pos.groupby("ticker"):
        g = g.set_index("date").sort_index()
        sh = g["shares"].reindex(eqi.index).ffill().fillna(0.0)
        px = g["close"].reindex(eqi.index).ffill()
        signed[ticker] = (sh * px).fillna(0.0)
        gross[ticker] = (sh.abs() * px).fillna(0.0)
    out = pd.DataFrame(index=eqi.index)
    out["equity"] = eqi["equity"]
    out["gross_notional"] = gross.sum(axis=1)
    out["net_notional"] = signed.sum(axis=1)
    out["gross_to_equity"] = out["gross_notional"] / out["equity"]
    out["net_to_equity"] = out["net_notional"] / out["equity"]
    if "gross_notional" in eqi.columns:
        diff = (out["gross_notional"] - eqi["gross_notional"]).abs()
        if float(diff.max()) > 1e-4:
            raise AssertionError(f"总名义与 engine 不一致，最大差 {float(diff.max())}")
    if start is not None:
        out = out.loc[out.index >= pd.Timestamp(start)]
    return out


def plot_portfolio_with_position(
    path: Path,
    title: str,
    series: list,
    start_label: str,
    position: pd.DataFrame,
    position_title: str,
    cap_level: float | None = None,
) -> None:
    """上图净值，下图同一时间轴的总仓位/权益与净仓位/权益，两条线。"""
    fig, axes = plt.subplots(
        2, 1, figsize=(11, 8.2), sharex=True, gridspec_kw={"height_ratios": [1.15, 1.0]}
    )
    ax = axes[0]
    for name, nav, style in series:
        if nav is None or nav.empty:
            continue
        ax.plot(nav.index, nav.to_numpy(), style, lw=1.4, label=name)
    ax.set_title(title, fontsize=11)
    ax.set_ylabel("净值")
    ax.grid(True, alpha=0.3)
    ax.legend(frameon=False)

    ax = axes[1]
    g = position["gross_to_equity"] * 100.0
    n = position["net_to_equity"] * 100.0
    ax.plot(g.index, g.to_numpy(), color="#4C78A8", lw=1.1, label="总仓位 / 权益")
    ax.plot(n.index, n.to_numpy(), color="#E45756", lw=1.1, label="净仓位 / 权益")
    ax.axhline(0.0, color="#444", lw=0.7, zorder=0)
    if cap_level is not None:
        ax.axhline(cap_level * 100.0, color="#E45756", lw=0.8, ls="--", alpha=0.7, label=f"净仓位上限 ±{cap_level:.0%}")
        ax.axhline(-cap_level * 100.0, color="#E45756", lw=0.8, ls="--", alpha=0.7)
    ax.set_title(position_title, fontsize=11)
    ax.set_ylabel("占权益 %")
    ax.grid(True, alpha=0.3)
    ax.legend(frameon=False)
    fig.autofmt_xdate()
    fig.text(0.01, 0.005, start_label, fontsize=8, color="#333")
    fig.subplots_adjust(left=0.08, right=0.98, top=0.94, bottom=0.10, hspace=0.22)
    path = _ensure_out(path)
    fig.savefig(path, dpi=120)
    plt.close(fig)


def plot_ticker_multiples(path: Path, navs: dict, start_labels: dict, title: str) -> None:
    names = [t for t in TICKERS if t in navs]
    n = len(names)
    cols = 3
    rows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(12, 3.2 * rows), sharex=False)
    axes = np.atleast_1d(axes).ravel()
    for i, ticker in enumerate(names):
        ax = axes[i]
        item = navs[ticker]
        for name, nav, style in item:
            if nav is None or nav.empty:
                continue
            ax.plot(nav.index, nav.to_numpy(), style, lw=1.2, label=name)
        ax.set_title(ticker)
        ax.grid(True, alpha=0.3)
        ax.set_ylabel("净值")
        label = start_labels.get(ticker, "")
        if label:
            ax.text(0.01, 0.02, label, transform=ax.transAxes, fontsize=8, color="#333")
        ax.legend(frameon=False, fontsize=8)
        ax.tick_params(axis="x", labelrotation=30)
    for j in range(i + 1, len(axes)):
        axes[j].axis("off")
    fig.suptitle(title, y=1.01)
    fig.tight_layout()
    path = _ensure_out(path)
    fig.savefig(path, dpi=120, bbox_inches="tight")
    plt.close(fig)


def plot_units(path: Path, occupancy: pd.DataFrame, title: str) -> None:
    if occupancy.empty:
        return
    fig, ax = plt.subplots(figsize=(11, 5))
    x = np.arange(len(occupancy))
    bottom = np.zeros(len(occupancy))
    colors = ["#bbbbbb", "#4C78A8", "#F58518", "#54A24B", "#E45756"]
    for u, color in enumerate(colors):
        col = f"{u}个单位占比"
        h = occupancy[col].to_numpy(dtype=float)
        ax.bar(x, h, bottom=bottom, color=color, label=f"{u} 个单位")
        bottom += np.nan_to_num(h)
    ax.set_xticks(x)
    ax.set_xticklabels(occupancy["标的"].tolist(), rotation=30, ha="right")
    ax.set_ylabel("时间占比")
    ax.set_ylim(0, 1)
    ax.set_title(title)
    ax.legend(frameon=False, ncol=5)
    ax.grid(True, axis="y", alpha=0.3)
    fig.tight_layout()
    path = _ensure_out(path)
    fig.savefig(path, dpi=120)
    plt.close(fig)


def plot_notional(path: Path, equity_df: pd.DataFrame, start, title: str) -> None:
    s = equity_df.loc[equity_df.index >= pd.Timestamp(start)].copy()
    if s.empty:
        return
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
    ax = axes[0]
    ax.plot(s.index, s["notional_to_equity"].to_numpy(), color="#4C78A8", lw=1.0)
    ax.set_title("总名义 / 权益")
    ax.set_ylabel("倍数")
    ax.grid(True, alpha=0.3)
    ax.figure.autofmt_xdate()
    ax = axes[1]
    vals = s["notional_to_equity"].dropna().to_numpy()
    ax.hist(vals, bins=40, color="#4C78A8", alpha=0.85)
    ax.set_title("总名义 / 权益 分布")
    ax.set_xlabel("倍数")
    ax.set_ylabel("天数")
    ax.grid(True, axis="y", alpha=0.3)
    fig.suptitle(title)
    fig.tight_layout()
    path = _ensure_out(path)
    fig.savefig(path, dpi=120)
    plt.close(fig)


def plot_attribution(path: Path, rank_table: pd.DataFrame, title: str) -> None:
    if rank_table.empty:
        return
    df = rank_table[rank_table["单位序号"].isin([1, "2-4合计"])].copy()
    tickers = [t for t in TICKERS if t in set(df["标的"])]
    x = np.arange(len(tickers))
    fig, ax = plt.subplots(figsize=(11, 5))
    v1 = []
    vL = []
    for t in tickers:
        a = df[(df["标的"] == t) & (df["单位序号"] == 1)]["累计美元盈亏"]
        b = df[(df["标的"] == t) & (df["单位序号"] == "2-4合计")]["累计美元盈亏"]
        v1.append(float(a.iloc[0]) if len(a) else 0.0)
        vL.append(float(b.iloc[0]) if len(b) else 0.0)
    w = 0.38
    ax.bar(x - w / 2, v1, width=w, label="单位 1", color="#4C78A8")
    ax.bar(x + w / 2, vL, width=w, label="单位 2–4", color="#F58518")
    ax.axhline(0, color="#333", lw=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(tickers, rotation=30, ha="right")
    ax.set_ylabel("累计美元盈亏")
    ax.set_title(title)
    ax.legend(frameon=False)
    ax.grid(True, axis="y", alpha=0.3)
    fig.tight_layout()
    path = _ensure_out(path)
    fig.savefig(path, dpi=120)
    plt.close(fig)


def plot_nav_overlay(path: Path, title: str, series: list, start_label: str) -> None:
    """多条净值叠在一张图上，供未加/加上限对照。"""
    plot_portfolio(path, title, series, start_label)
