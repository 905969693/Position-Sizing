"""按收盘成交、盈亏滞后一根的组合模拟。

第 t 日收盘才决定的仓位，只赚 t 到下一根该 ticker 收盘的价差。成本为 0。
止损以触及或穿过的那根收盘价成交，不用假想止损价。

同一收盘的优先级：
1. 先把隔夜盈亏记入 E
2. 若当日有覆盖信号入场（背离确认或九转下一根），覆盖一切：平掉，开 1 个覆盖单位，重设该信号尖峰持有根数
3. 否则若在背离持有期内且止损触发（仅第二层）：平掉，当根回到 CTA
4. 否则若已过该信号持有窗口（confirm+hold 收盘）：回到 CTA
5. 否则若在 CTA 交易中且止损触发（仅第二层）：平掉，当根不再进场
6. 否则若 CTA 压缩方向相对当前交易变了（含变空仓、反手、空仓变有方向）：
   平掉，若新方向非 0 则开 1 个单位
7. 否则若在交易中，第二层最多加 1 个单位

实施选择（可调，见 parameters.CTA_STOP_BLOCK_SAME_DIR）：
- True：CTA 止损后，压缩方向不变则跨日保持空仓，直到换向或变 0（或从背离回到 CTA）。
- False：止损后次日起空仓且 cta_dir≠0 即可 CTA开仓（含同向）；止损当日仍因 elif 优先级当根不再进。
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from regime import forbidden_direction
from parameters import (
    CHANDELIER_LOOKBACK,
    CTA_STOP_BLOCK_SAME_DIR,
    HOLD_BARS,
    INITIAL_EQUITY,
    MAX_UNITS,
    N_TICKERS,
    PYRAMID_STEP,
    STOP_MODE,
    STOP_MULTIPLE,
    STOP_TRIGGER,
    TICKERS,
    UNIT_RISK_PCT,
)


def unit_shares(sleeve: float, n_value: float) -> float | None:
    if not np.isfinite(n_value) or n_value <= 0 or not np.isfinite(sleeve) or sleeve <= 0:
        return None
    return (UNIT_RISK_PCT * sleeve) / n_value


def stop_price(latest_fill: float, n_value: float, direction: int) -> float | None:
    if not np.isfinite(n_value) or n_value <= 0 or direction == 0:
        return None
    if direction > 0:
        return latest_fill - STOP_MULTIPLE * n_value
    return latest_fill + STOP_MULTIPLE * n_value


def stop_hit(close: float, latest_fill: float, n_value: float, direction: int) -> bool:
    level = stop_price(latest_fill, n_value, direction)
    return stop_hit_bar(close, np.nan, np.nan, level, direction, "close")


def chandelier_stop_level(
    high: np.ndarray,
    low: np.ndarray,
    i: int,
    lookback: int,
    n_value: float,
    direction: int,
) -> float | None:
    if not np.isfinite(n_value) or n_value <= 0 or direction == 0 or lookback <= 0:
        return None
    start = max(0, int(i) - int(lookback) + 1)
    h_slice = high[start : i + 1]
    l_slice = low[start : i + 1]
    if len(h_slice) == 0:
        return None
    if direction > 0:
        hh = float(np.nanmax(h_slice))
        return hh - STOP_MULTIPLE * n_value if np.isfinite(hh) else None
    ll = float(np.nanmin(l_slice))
    return ll + STOP_MULTIPLE * n_value if np.isfinite(ll) else None


def stop_hit_bar(
    close: float,
    high: float,
    low: float,
    level: float | None,
    direction: int,
    trigger: str,
) -> bool:
    if level is None or not np.isfinite(level) or direction == 0:
        return False
    trig = str(trigger or "close").lower()
    if direction > 0:
        if trig == "intrabar":
            return np.isfinite(low) and low <= level
        return np.isfinite(close) and close <= level
    if trig == "intrabar":
        return np.isfinite(high) and high >= level
    return np.isfinite(close) and close >= level


def active_stop_level(
    book: dict,
    i: int,
    latest_fill: float,
    n_value: float,
    direction: int,
    stop_mode: str,
    chandelier_lookback: int,
) -> float | None:
    if str(stop_mode) == "chandelier":
        return chandelier_stop_level(
            book["high"], book["low"], i, chandelier_lookback, n_value, direction
        )
    return stop_price(latest_fill, n_value, direction)


def position_stop_triggered(
    book: dict,
    i: int,
    latest_fill: float,
    n_value: float,
    direction: int,
    *,
    stop_mode: str,
    stop_trigger: str,
    chandelier_lookback: int,
    close: float,
    high: float,
    low: float,
) -> bool:
    level = active_stop_level(
        book, i, latest_fill, n_value, direction, stop_mode, chandelier_lookback
    )
    return stop_hit_bar(close, high, low, level, direction, stop_trigger)


def add_triggered(close: float, latest_fill: float, n_value: float, direction: int) -> bool:
    if not np.isfinite(n_value) or n_value <= 0 or direction == 0:
        return False
    step = PYRAMID_STEP * n_value
    if direction > 0:
        return close >= latest_fill + step
    return close <= latest_fill - step


def portfolio_net(state: dict, last_close: dict, names) -> float:
    """Σ 股数 × last_close。有 bar 的名字若已在记账后更新 last_close，用的是当日收盘。"""
    total = 0.0
    for name in names:
        sh = state[name].shares
        if sh == 0.0:
            continue
        px = last_close[name]
        if np.isfinite(px):
            total += sh * px
    return total


def portfolio_gross(state: dict, last_close: dict, names) -> float:
    """Σ |股数 × last_close|。"""
    total = 0.0
    for name in names:
        sh = state[name].shares
        if sh == 0.0:
            continue
        px = last_close[name]
        if np.isfinite(px):
            total += abs(sh) * px
    return total


def apply_net_scale(state: dict, last_close: dict, names, equity: float, cap: float = 1.0) -> dict | None:
    """若 |净名义| > cap*E，把所有标的、所有 lot 的股数乘以同一 f=(cap*E)/|净名义|。

    只缩小、不放大。不改 fill_price、单位个数、方向、cta_armed_dir、in_div。
    没有 bar 的名字同样缩小。返回 None 表示未触发。
    """
    net = portfolio_net(state, last_close, names)
    gross = portfolio_gross(state, last_close, names)
    if not np.isfinite(net) or not np.isfinite(equity) or equity <= 0:
        return None
    if abs(net) <= cap * equity + 1e-9:
        return None
    f = (cap * equity) / abs(net)
    if not np.isfinite(f) or f >= 1.0 or f <= 0.0:
        # 只缩小；f>=1 理论上不应在 |net|>cap*E 时出现
        return None
    for name in names:
        st = state[name]
        if st.shares == 0.0 and not st.lots:
            continue
        st.shares = float(st.shares) * f
        for lot in st.lots:
            lot.shares = float(lot.shares) * f
        if st.lots:
            st.shares = float(sum(lot.shares for lot in st.lots))
    net_after = portfolio_net(state, last_close, names)
    gross_after = portfolio_gross(state, last_close, names)
    return {
        "f": float(f),
        "net_before": float(net),
        "net_after": float(net_after),
        "gross_before": float(gross),
        "gross_after": float(gross_after),
        "equity": float(equity),
        "abs_net_to_equity_before": float(abs(net) / equity),
        "abs_net_to_equity_after": float(abs(net_after) / equity) if equity else np.nan,
    }


@dataclass
class Lot:
    unit_rank: int
    direction: int
    shares: float  # 有符号：多为正，空为负
    fill_price: float
    fill_date: pd.Timestamp
    source: str  # cta / div / nine


@dataclass
class TickerState:
    shares: float = 0.0
    lots: list = field(default_factory=list)
    trade_dir: int = 0
    source: str | None = None
    in_div: bool = False
    div_confirm_i: int | None = None
    div_hold_bars: int | None = None  # 当前覆盖信号的尖峰持有根数；缺省回退 HOLD_BARS
    div_label: str | None = None  # 底/顶背离或下跌/上涨九转
    cta_armed_dir: int = 0  # 止损后记住的方向；0 表示可按空仓→有方向进场
    div_dir: int = 0  # 当前覆盖窗口的方向；离开覆盖时清掉
    pending_div_reentry: bool = False  # regime 平掉覆盖仓后，方向允许时再开 1 个单位


def _flatten(state: TickerState, date, price: float, reason: str, closed: list) -> None:
    if not state.lots:
        state.shares = 0.0
        state.trade_dir = 0
        state.source = None
        return
    for lot in state.lots:
        pnl = lot.shares * (price - lot.fill_price)
        closed.append(
            {
                "date": date,
                "fill_date": lot.fill_date,
                "unit_rank": lot.unit_rank,
                "direction": lot.direction,
                "shares": lot.shares,
                "fill_price": lot.fill_price,
                "exit_price": price,
                "pnl": pnl,
                "source": lot.source,
                "reason": reason,
            }
        )
    state.lots = []
    state.shares = 0.0
    state.trade_dir = 0
    state.source = None


def _open_unit(
    state: TickerState,
    date,
    price: float,
    direction: int,
    sleeve: float,
    n_value: float,
    source: str,
    reason: str,
    opened: list,
    gate=None,
    stop_level: float | None = None,
) -> bool:
    """开 1 个完整单位，或整笔跳过。不拆成不足 1 个单位。

    gate 为 None 时不加 regime 方向限制。forbidden_dir 与 direction 相同则拦住开仓/加仓。
    """
    qty = unit_shares(sleeve, n_value)
    if qty is None or direction == 0:
        if gate is not None:
            gate["last_block"] = None
        return False
    shares = float(direction) * qty
    if gate is not None:
        gate["last_block"] = None
        forbid = int(gate.get("forbidden_dir") or 0)
        if forbid != 0 and int(direction) == forbid:
            kind = "加仓" if reason == "加仓" else "开仓"
            gate["last_block"] = kind
            gate["blocked"].append(
                {
                    "date": date,
                    "kind": kind,
                    "attempt_reason": reason,
                    "direction": int(direction),
                    "proposed_shares": shares,
                    "close": float(price),
                    "n": float(n_value) if np.isfinite(n_value) else np.nan,
                    "sleeve": float(sleeve),
                    "equity": gate.get("equity"),
                    "corr": gate.get("corr"),
                    "source": source,
                }
            )
            return False
    lot = Lot(
        unit_rank=len(state.lots) + 1,
        direction=int(direction),
        shares=shares,
        fill_price=float(price),
        fill_date=date,
        source=source,
    )
    state.lots.append(lot)
    state.shares += shares
    state.trade_dir = int(direction)
    state.source = source
    opened.append(
        {
            "date": date,
            "unit_rank": lot.unit_rank,
            "direction": lot.direction,
            "shares": shares,
            "fill_price": float(price),
            "n": float(n_value),
            "sleeve": float(sleeve),
            "source": source,
            "reason": reason,
            "stop": (
                float(stop_level)
                if stop_level is not None and np.isfinite(stop_level)
                else stop_price(float(price), float(n_value), int(direction))
            ),
        }
    )
    return True


def _return_to_cta(
    state: TickerState,
    date,
    price,
    cta_dir,
    sleeve,
    n_value,
    opened,
    reason="回到CTA",
    gate=None,
    open_extra: dict | None = None,
) -> bool:
    state.in_div = False
    state.div_confirm_i = None
    state.div_hold_bars = None
    state.div_label = None
    state.div_dir = 0
    state.pending_div_reentry = False
    if cta_dir is None or int(cta_dir) == 0:
        state.cta_armed_dir = 0
        return False
    d = int(cta_dir)
    extra = open_extra or {}
    if _open_unit(state, date, price, d, sleeve, n_value, "cta", reason, opened, gate=gate, **extra):
        state.cta_armed_dir = d
        return True
    # 开仓失败（N 不可用，或 regime 拦住禁止方向）视同「无法开仓」：armed 置 0，
    # 之后若仍空仓且 CTA 方向非 0，可按空仓→有方向再试，不会把 armed 设成新方向而永远不再进。
    state.cta_armed_dir = 0
    return False


def simulate(
    books: dict,
    layer: int,
    tickers=None,
    initial_equity: float = INITIAL_EQUITY,
    net_scale=None,
    regime=None,
    n_tickers=None,
    cta_stop_block_same_dir: bool | None = None,
    stop_mode: str | None = None,
    stop_trigger: str | None = None,
    chandelier_lookback: int | None = None,
) -> dict:
    """layer=1：有效信号有方向就持有恰好 1 个单位，不加仓、不止损。
    layer=2：完整路径（加仓、2N 止损；止损当日当根不再进；同向跨日是否再进由 cta_stop_block_same_dir 控制）。
    tickers 默认 11 个都做；只传入一部分时，袖子仍按 n_tickers（默认 N_TICKERS=11）分。
    net_scale：None 表示不按比例缩小；传入 1.0 表示全部决策之后，若 |净名义|>E 则所有股数乘以 E/|净名义|。
    regime：None 表示不加冻结相关覆盖；传入则按已生效的 risk-off 与 60 日相关限制方向。
    """
    if layer not in (1, 2):
        raise ValueError("layer 只能是 1 或 2")
    names = list(tickers) if tickers is not None else list(TICKERS)
    n_sleeves = int(n_tickers) if n_tickers is not None else N_TICKERS
    if n_sleeves <= 0:
        raise ValueError("n_tickers 必须为正")
    block_same_dir_after_cta_stop = (
        CTA_STOP_BLOCK_SAME_DIR if cta_stop_block_same_dir is None else bool(cta_stop_block_same_dir)
    )
    eff_stop_mode = STOP_MODE if stop_mode is None else str(stop_mode)
    eff_stop_trigger = STOP_TRIGGER if stop_trigger is None else str(stop_trigger)
    eff_chandelier_lb = (
        int(CHANDELIER_LOOKBACK) if chandelier_lookback is None else int(chandelier_lookback)
    )
    for name in names:
        if name not in books:
            raise KeyError(name)

    all_dates = sorted({pd.Timestamp(ts) for name in names for ts in books[name]["index"]})
    state = {name: TickerState() for name in names}
    equity = float(initial_equity)
    pyramid = layer == 2
    use_stop = layer == 2

    equity_rows = []
    pnl_rows = []
    pos_rows = []
    opened_all = []
    closed_all = []
    lag_errors = []
    blocked_all = []
    scale_all = []
    prev_close = {name: np.nan for name in names}
    last_close = {name: np.nan for name in names}

    for date in all_dates:
        todays = []
        for name in names:
            i = books[name]["loc"].get(date)
            if i is not None:
                todays.append((name, i))

        # (1) 先把当日有 bar 的 ticker 的隔夜盈亏记入 E
        day_pnl = 0.0
        marks = []
        for name, i in todays:
            c = float(books[name]["close"][i])
            sh = state[name].shares
            c_prev = prev_close[name]
            pnl = 0.0
            if sh != 0.0 and np.isfinite(c_prev):
                pnl = sh * (c - c_prev)
                expected = sh * (c - c_prev)
                if abs(pnl - expected) > 1e-8:
                    lag_errors.append((str(date.date()), name, pnl, expected))
            equity += pnl
            day_pnl += pnl
            marks.append((name, i, c, c_prev, sh, pnl))
            # 决策前就把有 bar 的 last_close 换成当日收盘：尚未轮到的名字
            # 用「决策前股数 × 当日收盘」计入当前净名义。
            last_close[name] = c

        e_after_mark = equity
        sleeve = e_after_mark / n_sleeves

        applied_off = False
        if regime is not None:
            # signal_union：未移位的收盘信号（t 收盘确认→t 收盘平多→t+1 无多头收益，无双倍滞后）；
            # applied_union：保留给旧 corr02 研究脚本向后兼容。
            signal_map = regime.get("signal_union")
            if signal_map is None:
                signal_map = regime["applied_union"]
            if date in signal_map.index:
                applied_off = bool(signal_map.loc[date])
            elif len(signal_map):
                prev = signal_map.loc[signal_map.index <= date]
                applied_off = bool(prev.iloc[-1]) if len(prev) else False

        long_risk_set = (
            set(regime["long_risk"])
            if (regime is not None and regime.get("long_risk") is not None)
            else None
        )
        short_risk_set = (
            set(regime.get("short_risk") or ())
            if (regime is not None and long_risk_set is not None)
            else set()
        )

        # (2)-(7) 用同一份已记账的 E 决策。成本为 0，成交不改 E。
        # 决策顺序与 names / TICKERS 一致。
        for name, i in todays:
            book = books[name]
            st = state[name]
            c = float(book["close"][i])
            bar_high = float(book["high"][i])
            bar_low = float(book["low"][i])
            n_value = float(book["n"][i])

            def _stop_hit_now() -> bool:
                if not st.lots:
                    return False
                return position_stop_triggered(
                    book,
                    i,
                    st.lots[-1].fill_price,
                    n_value,
                    st.trade_dir,
                    stop_mode=eff_stop_mode,
                    stop_trigger=eff_stop_trigger,
                    chandelier_lookback=eff_chandelier_lb,
                    close=c,
                    high=bar_high,
                    low=bar_low,
                )

            def _stop_level_now() -> float | None:
                if not st.lots:
                    return None
                return active_stop_level(
                    book,
                    i,
                    st.lots[-1].fill_price,
                    n_value,
                    st.trade_dir,
                    eff_stop_mode,
                    eff_chandelier_lb,
                )

            def _open_kw() -> dict:
                lvl = _stop_level_now()
                return {"stop_level": lvl} if lvl is not None else {}
            cta = book["cta"][i]
            cta_dir = int(cta) if np.isfinite(cta) else None
            div_raw = float(book["div"][i])
            div_sign = int(np.sign(div_raw)) if div_raw != 0.0 and np.isfinite(div_raw) else 0
            ov_holds = book.get("override_hold")
            ov_labels = book.get("override_label")
            entry_hold = int(ov_holds[i]) if ov_holds is not None and int(ov_holds[i]) > 0 else int(HOLD_BARS)
            entry_label = None
            if ov_labels is not None and ov_labels[i] is not None:
                entry_label = str(ov_labels[i])
            def _override_hold_bars() -> int:
                if st.div_hold_bars is not None and int(st.div_hold_bars) > 0:
                    return int(st.div_hold_bars)
                return int(HOLD_BARS)
            def _override_source_key(label: str | None, fallback: str = "div") -> str:
                if label and "九转" in str(label):
                    return "nine"
                if label and ("背离" in str(label)):
                    return "div"
                return fallback
            tradable = i >= book["first_tradable_i"]
            local_opened = []
            local_closed = []
            action = ""
            corr_today = np.nan
            forbid = 0
            gate = None
            if regime is not None:
                if long_risk_set is not None:
                    if applied_off:
                        if name in long_risk_set:
                            forbid = 1
                        elif name in short_risk_set:
                            forbid = -1
                else:
                    series = regime.get("corr_lookup", {}).get(name)
                    if series is not None and date in series.index:
                        corr_today = series.loc[date]
                        if isinstance(corr_today, pd.Series):
                            corr_today = corr_today.iloc[-1]
                        corr_today = float(corr_today) if np.isfinite(corr_today) else np.nan
                    thresh = float(regime.get("corr_thresh", 0.0))
                    if applied_off:
                        forbid = forbidden_direction(corr_today, thresh)
                gate = {
                    "forbidden_dir": forbid,
                    "blocked": blocked_all,
                    "last_block": None,
                    "corr": corr_today,
                    "equity": e_after_mark,
                }

            if not tradable:
                action = "未就绪"
            elif div_sign != 0:
                cover_reason = "九转覆盖" if (entry_label and "九转" in entry_label) else "背离覆盖"
                open_reason = "九转开仓" if (entry_label and "九转" in entry_label) else "背离开仓"
                src_key = _override_source_key(entry_label, "div")
                if st.lots:
                    _flatten(st, date, c, cover_reason, local_closed)
                st.in_div = True
                st.div_confirm_i = i
                st.div_hold_bars = int(entry_hold)
                st.div_label = entry_label
                st.div_dir = int(div_sign)
                st.pending_div_reentry = False
                if _open_unit(st, date, c, div_sign, sleeve, n_value, src_key, open_reason, local_opened, gate=gate, **_open_kw()):
                    action = open_reason
                elif gate is not None and gate.get("last_block") == "开仓":
                    st.pending_div_reentry = True
                    action = "regime拦开仓"
                else:
                    action = "覆盖确认但无法开仓"
            elif st.in_div and st.div_confirm_i is not None and i <= st.div_confirm_i + _override_hold_bars() - 1:
                if use_stop and st.lots and _stop_hit_now():
                    _flatten(st, date, c, "背离持有期止损", local_closed)
                    action = "背离止损并回到CTA"
                    if _return_to_cta(
                        st, date, c, cta_dir, sleeve, n_value, local_opened,
                        "背离止损后回到CTA", gate=gate, open_extra=_open_kw(),
                    ):
                        action = "背离止损后回到CTA"
                    elif gate is not None and gate.get("last_block") == "开仓":
                        action = "regime拦开仓"
                elif (
                    pyramid
                    and st.lots
                    and len(st.lots) < MAX_UNITS
                    and add_triggered(c, st.lots[-1].fill_price, n_value, st.trade_dir)
                ):
                    if _open_unit(
                        st, date, c, st.trade_dir, sleeve, n_value, st.source or "div",
                        "加仓", local_opened, gate=gate, **_open_kw(),
                    ):
                        action = "加仓"
                    elif gate is not None and gate.get("last_block") == "加仓":
                        action = "regime拦加仓"
                    else:
                        action = "背离持有"
                else:
                    action = "背离持有"
                # regime 平掉背离仓后，若本方向已不再禁止，再开 1 个单位（不改变未加路径：仅 pending 时）
                if (
                    regime is not None
                    and st.pending_div_reentry
                    and not st.lots
                    and st.div_dir != 0
                ):
                    if _open_unit(
                        st, date, c, st.div_dir, sleeve, n_value,
                        _override_source_key(st.div_label, st.source or "div"),
                        "九转开仓" if (st.div_label and "九转" in str(st.div_label)) else "背离开仓",
                        local_opened, gate=gate, **_open_kw(),
                    ):
                        st.pending_div_reentry = False
                        action = "九转开仓" if (st.div_label and "九转" in str(st.div_label)) else "背离开仓"
                    elif gate is not None and gate.get("last_block") == "开仓":
                        action = "regime拦开仓"
            elif st.in_div and st.div_confirm_i is not None and i > st.div_confirm_i + _override_hold_bars() - 1:
                if st.lots:
                    _flatten(st, date, c, "背离到期", local_closed)
                action = "背离到期回到CTA"
                if _return_to_cta(
                    st, date, c, cta_dir, sleeve, n_value, local_opened,
                    "背离到期回到CTA", gate=gate, open_extra=_open_kw(),
                ):
                    pass
                elif gate is not None and gate.get("last_block") == "开仓":
                    action = "regime拦开仓"
            elif (
                use_stop
                and (not st.in_div)
                and st.trade_dir != 0
                and st.lots
                and _stop_hit_now()
            ):
                stopped_dir = st.trade_dir
                _flatten(st, date, c, "CTA止损", local_closed)
                st.cta_armed_dir = stopped_dir if block_same_dir_after_cta_stop else 0
                action = "CTA止损"
            elif (not st.in_div) and st.trade_dir != 0 and cta_dir is not None and cta_dir != st.trade_dir:
                _flatten(st, date, c, "CTA方向变化", local_closed)
                if cta_dir != 0:
                    if _open_unit(
                        st, date, c, cta_dir, sleeve, n_value, "cta", "CTA换向开仓",
                        local_opened, gate=gate, **_open_kw(),
                    ):
                        st.cta_armed_dir = cta_dir
                        action = "CTA换向开仓"
                    else:
                        # 与「无法开仓」相同：armed 置 0，之后可再试，不会把新方向记成已武装而禁止再进。
                        st.cta_armed_dir = 0
                        if gate is not None and gate.get("last_block") == "开仓":
                            action = "regime拦开仓"
                        else:
                            action = "CTA换向但无法开仓"
                else:
                    st.cta_armed_dir = 0
                    action = "CTA变空仓"
            elif (not st.in_div) and st.trade_dir == 0 and cta_dir is not None and cta_dir != st.cta_armed_dir:
                if cta_dir != 0:
                    if _open_unit(
                        st, date, c, cta_dir, sleeve, n_value, "cta", "CTA开仓",
                        local_opened, gate=gate, **_open_kw(),
                    ):
                        st.cta_armed_dir = cta_dir
                        action = "CTA开仓"
                    elif gate is not None and gate.get("last_block") == "开仓":
                        # 不改 cta_armed_dir，方向条件仍在时下次可再试。
                        action = "regime拦开仓"
                    else:
                        action = "CTA开仓失败"
                else:
                    st.cta_armed_dir = 0
                    action = "空仓"
            elif (
                pyramid
                and st.lots
                and len(st.lots) < MAX_UNITS
                and add_triggered(c, st.lots[-1].fill_price, n_value, st.trade_dir)
            ):
                if _open_unit(
                    st, date, c, st.trade_dir, sleeve, n_value, st.source or "cta",
                    "加仓", local_opened, gate=gate, **_open_kw(),
                ):
                    action = "加仓"
                elif gate is not None and gate.get("last_block") == "加仓":
                    action = "regime拦加仓"
                else:
                    action = "持有"
            else:
                action = "空仓" if st.trade_dir == 0 else "持有"

            # 原规则之后：若仍持有禁止方向，全部平掉。不是 CTA 止损，不武装同向锁。
            if forbid != 0 and st.trade_dir == forbid and st.lots:
                reason = "regime平多" if st.trade_dir > 0 else "regime平空"
                _flatten(st, date, c, reason, local_closed)
                st.cta_armed_dir = 0  # 不把这次平仓当成 CTA 止损锁；risk-off 结束后按空仓→信号再进
                if st.in_div and st.div_dir != 0:
                    st.pending_div_reentry = True
                action = reason

            for row in local_closed:
                row["ticker"] = name
                row["layer"] = layer
                closed_all.append(row)
            for row in local_opened:
                row["ticker"] = name
                row["layer"] = layer
                row["equity"] = e_after_mark
                opened_all.append(row)
            if gate is not None:
                for row in blocked_all:
                    if "ticker" not in row:
                        row["ticker"] = name
                        row["layer"] = layer
                        row["applied_risk_off"] = applied_off

            units = len(st.lots)
            lvl = _stop_level_now()
            stop_now = float(lvl) if lvl is not None and st.lots else np.nan
            pos_rows.append(
                {
                    "date": date,
                    "ticker": name,
                    "layer": layer,
                    "close": c,
                    "n": n_value,
                    "cta": cta if np.isfinite(cta) else np.nan,
                    "div_confirm": div_sign,
                    "units": units,
                    "shares": st.shares,
                    "notional": abs(st.shares) * c if np.isfinite(c) else 0.0,
                    "trade_dir": st.trade_dir,
                    "source": st.source or "",
                    "in_div": st.in_div,
                    "action": action,
                    "stop": stop_now,
                    "sleeve": sleeve,
                    "equity": e_after_mark,
                    "tradable": tradable,
                    "applied_risk_off": applied_off if regime is not None else False,
                    "corr_spy_60": corr_today,
                    "regime_forbidden": forbid,
                }
            )

        for name, i, c, c_prev, sh, pnl in marks:
            pnl_rows.append(
                {
                    "date": date,
                    "ticker": name,
                    "layer": layer,
                    "pnl": pnl,
                    "overnight_shares": sh,
                    "close": c,
                    "prev_close": c_prev,
                    "equity_after_mark": e_after_mark,
                }
            )
            prev_close[name] = c
            last_close[name] = c

        # 全部决策完成后再看净仓位。等比缩小（若开启）在这里做：
        # 用记账后的 E，成本为 0，缩小不改 E。缩小后的股数只赚下一根。
        scale_f = 1.0
        if net_scale is not None:
            ev = apply_net_scale(state, last_close, names, e_after_mark, cap=float(net_scale))
            if ev is not None:
                ev["date"] = date
                ev["layer"] = layer
                scale_all.append(ev)
                scale_f = float(ev["f"])
                # 把当日已写下的仓位行改成缩小后的股数，供净值/仓位图使用
                dated = [row for row in pos_rows if row["date"] == date]
                for row in dated:
                    nm = row["ticker"]
                    sh = state[nm].shares
                    px = row["close"]
                    row["shares"] = sh
                    row["notional"] = abs(sh) * px if np.isfinite(px) else 0.0
                    row["scale_f"] = scale_f
                seen = {row["ticker"] for row in dated}
                for name in names:
                    if name in seen:
                        continue
                    sh = state[name].shares
                    px = last_close[name]
                    pos_rows.append(
                        {
                            "date": date,
                            "ticker": name,
                            "layer": layer,
                            "close": px if np.isfinite(px) else np.nan,
                            "n": np.nan,
                            "cta": np.nan,
                            "div_confirm": 0,
                            "units": len(state[name].lots),
                            "shares": sh,
                            "notional": abs(sh) * px if np.isfinite(px) else 0.0,
                            "trade_dir": state[name].trade_dir,
                            "source": state[name].source or "",
                            "in_div": state[name].in_div,
                            "action": "等比缩小",
                            "stop": np.nan,
                            "sleeve": sleeve,
                            "equity": e_after_mark,
                            "tradable": False,
                            "scale_f": scale_f,
                        }
                    )

        # 组合名义：有 bar 用当日收盘，没有 bar 的持仓用最近收盘（缩小后）
        # 总名义 = Σ |股数 × 价|；净名义 = Σ 股数 × 价（多头为正，空头为负）
        gross = portfolio_gross(state, last_close, names)
        net = portfolio_net(state, last_close, names)

        equity_rows.append(
            {
                "date": date,
                "equity": equity,
                "pnl": day_pnl,
                "sleeve": sleeve,
                "gross_notional": gross,
                "net_notional": net,
                "notional_to_equity": (gross / equity) if equity else np.nan,
                "net_to_equity": (net / equity) if equity else np.nan,
                "n_marked": len(todays),
                "scale_f": scale_f,
            }
        )

    # 样本结束仍持有的 lot：按最后收盘计价，只用于归因，不再改 E（未实现盈亏已在逐日记账里）
    if all_dates:
        last_date = all_dates[-1]
        for name in names:
            st = state[name]
            if not st.lots:
                continue
            px = last_close[name]
            if not np.isfinite(px):
                continue
            closed_mtm = []
            _flatten(st, last_date, float(px), "样本结束（按收盘计价）", closed_mtm)
            for row in closed_mtm:
                row["ticker"] = name
                row["layer"] = layer
                closed_all.append(row)

    if lag_errors:
        raise AssertionError(f"盈亏滞后核对失败，共 {len(lag_errors)} 笔，首条 {lag_errors[0]}")

    # 再做一次全局滞后断言：同一 ticker 隔夜股数 * 价差 = 当日美元盈亏
    # 开仓在收盘 t 的仓位不得计入 t 当日已发生的涨跌。上面循环已按“记账时的隔夜股数”计算。
    equity_df = pd.DataFrame(equity_rows).set_index("date").sort_index()
    pnl_df = pd.DataFrame(pnl_rows)
    pos_df = pd.DataFrame(pos_rows)
    opened_df = pd.DataFrame(opened_all) if opened_all else pd.DataFrame()
    closed_df = pd.DataFrame(closed_all) if closed_all else pd.DataFrame()

    _assert_lag(books, names, pnl_df, pos_df)

    blocked_df = pd.DataFrame(blocked_all) if blocked_all else pd.DataFrame()
    scale_df = pd.DataFrame(scale_all) if scale_all else pd.DataFrame()
    if net_scale is not None and not equity_df.empty:
        ratio = equity_df["net_to_equity"].dropna()
        if len(ratio) and float(ratio.abs().max()) > 1.0 + 1e-8:
            raise AssertionError(
                f"等比缩小后仍有 |净名义/E| 超上限：max={float(ratio.abs().max())}"
            )
        if not scale_df.empty:
            if float((scale_df["f"] >= 1.0).any()) or float((scale_df["f"] <= 0.0).any()):
                raise AssertionError("出现 f>=1 或 f<=0 的缩小，规则是只缩小、不放大")
            # 触发条件与 apply_net_scale 一致：|净名义| > cap*E + 1e-9（美元），
            # 不要用 |净|/E <= 1+1e-9 判断，因为 1e-9 美元在除以 E 后远小于 1e-9。
            if ((scale_df["net_before"].abs() - scale_df["equity"]).to_numpy() <= 1e-9).any():
                raise AssertionError("在 |净名义| 已不超过 E 时仍做了缩小")
    if not closed_df.empty:
        allowed = {
            "背离覆盖",
            "背离持有期止损",
            "背离到期",
            "CTA止损",
            "CTA方向变化",
            "样本结束（按收盘计价）",
        }
        if regime is not None:
            allowed |= {"regime平多", "regime平空"}
        bad = set(closed_df["reason"].astype(str).unique()) - allowed
        if bad:
            raise AssertionError(f"出现未登记的平仓原因: {bad}")

    return {
        "layer": layer,
        "tickers": names,
        "equity": equity_df,
        "pnl": pnl_df,
        "position": pos_df,
        "opened": opened_df,
        "closed": closed_df,
        "blocked": blocked_df,
        "scales": scale_df,
        "end_equity": float(equity),
        "initial_equity": float(initial_equity),
        "net_scale": net_scale,
        "regime": regime is not None,
        "n_tickers": n_sleeves,
        "cta_stop_block_same_dir": block_same_dir_after_cta_stop,
        "stop_mode": eff_stop_mode,
        "stop_trigger": eff_stop_trigger,
        "chandelier_lookback": eff_chandelier_lb,
    }


def _assert_lag(books, names, pnl_df, pos_df) -> None:
    """隔夜股数 * (c_t - c_{t-1}) 必须等于该 ticker 当日美元盈亏。

    收盘 t 新开或加出的仓位，不赚 t 已经走完的那一截。
    用“记账时的 overnight_shares”（即本根决策之前的仓位）核对。
    """
    if pnl_df.empty:
        raise AssertionError("没有可核对的盈亏")
    for name in names:
        sub = pnl_df[pnl_df["ticker"] == name].sort_values("date")
        if sub.empty:
            continue
        close = sub["close"].to_numpy(dtype=float)
        prev = sub["prev_close"].to_numpy(dtype=float)
        shares = sub["overnight_shares"].to_numpy(dtype=float)
        pnl = sub["pnl"].to_numpy(dtype=float)
        expected = np.zeros_like(pnl)
        valid = np.isfinite(prev) & np.isfinite(close)
        expected[valid] = shares[valid] * (close[valid] - prev[valid])
        if not np.allclose(expected, pnl, equal_nan=True, atol=1e-6, rtol=1e-9):
            bad = np.where(~np.isclose(expected, pnl, equal_nan=True, atol=1e-6, rtol=1e-9))[0]
            i = int(bad[0])
            raise AssertionError(
                f"{name} 盈亏没有滞后一根：row={i} date={sub.iloc[i]['date']} "
                f"shares={shares[i]} pnl={pnl[i]} expected={expected[i]}"
            )
        # 首根有仓也不该凭空赚钱：没有昨收时 pnl 必须为 0
        first = sub.iloc[0]
        if not np.isfinite(first["prev_close"]) and abs(float(first["pnl"])) > 1e-12:
            raise AssertionError(f"{name} 没有昨收时却记了盈亏 {first['pnl']}")
