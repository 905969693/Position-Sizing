"""运行两层回测并写出 output/ 下的表、图和算例。"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from engine import simulate, unit_shares
from parameters import (
    CHANDELIER_LOOKBACK,
    CTA_STOP_BLOCK_SAME_DIR,
    HOLD_BARS,
    INITIAL_EQUITY,
    N_TICKERS,
    STOP_MODE,
    STOP_TRIGGER,
    OUTPUT_DIR,
    OUTPUT_NETSCALE_DIR,
    OUTPUT_REGIME_DIR,
    OUTPUT_UNCAPPED_DIR,
    SCALE_CAP,
    TICKERS,
    UNIT_RISK_PCT,
)
from report import (
    attribution,
    compound_nav,
    daily_returns_from_equity,
    nav_from_equity,
    performance,
    pick_examples,
    plot_attribution,
    plot_notional,
    plot_nav_overlay,
    plot_portfolio,
    plot_portfolio_with_position,
    plot_ticker_multiples,
    position_from_shares,
    plot_units,
    sleeve_equity,
    unit_occupancy,
    yearly_returns,
)
from signals import GROUP, load_universe


def first_all_tradable(books: dict, tickers=None) -> pd.Timestamp:
    names = list(tickers) if tickers is not None else list(TICKERS)
    return max(books[t]["first_tradable"] for t in names)


def warmup_table(books: dict, tickers=None) -> pd.DataFrame:
    names = list(tickers) if tickers is not None else list(TICKERS)
    common = first_all_tradable(books, names)
    rows = []
    for t in names:
        meta = books[t]["meta"]
        first = pd.Timestamp(books[t]["first_tradable"])
        rows.append(
            {
                "标的": t,
                "分组": GROUP[t],
                "缓存文件": meta["缓存文件"],
                "缓存区间": meta["区间"],
                "日线起始": meta["日线起始"],
                "日线结束": meta["日线结束"],
                "日线根数": meta["日线根数"],
                "可交易起始": first.date().isoformat(),
                "可交易根数": books[t]["n_bars"] - books[t]["first_tradable_i"],
                "保存的long_only": books[t]["saved_long_only"],
                "实际long_only": books[t]["forced_long_only"],
                "共同样本时是否已就绪": first <= pd.Timestamp(common),
            }
        )
    return pd.DataFrame(rows)


def _end_equity_on(equity: pd.DataFrame, start) -> float:
    s = equity.loc[equity.index >= pd.Timestamp(start), "equity"]
    return float(s.iloc[-1]) if len(s) else np.nan


def _start_equity_on(equity: pd.DataFrame, start) -> float:
    s = equity.loc[equity.index >= pd.Timestamp(start), "equity"]
    return float(s.iloc[0]) if len(s) else np.nan


def summary_row(label, layer, sample, perf, extra=None):
    row = {
        "标的": label,
        "层级": layer,
        "样本": sample,
        **perf,
    }
    if extra:
        row.update(extra)
    return row


def write_csv(df: pd.DataFrame, name: str, out_dir: Path | None = None) -> Path:
    path = (out_dir or OUTPUT_DIR) / name
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    return path


def main(
    output_dir=None,
    net_scale=None,
    books=None,
    regime=None,
    tickers=None,
    n_tickers=None,
    cta_stop_block_same_dir=None,
    stop_mode=None,
    stop_trigger=None,
    chandelier_lookback=None,
) -> dict:
    out_dir = Path(output_dir) if output_dir is not None else OUTPUT_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    names = list(tickers) if tickers is not None else list(TICKERS)
    n_sleeves = int(n_tickers) if n_tickers is not None else N_TICKERS
    if books is None:
        print("加载日线、预设、信号…")
        books = load_universe(names)
    common = first_all_tradable(books, names)
    earliest = min(books[t]["first_tradable"] for t in names)
    meta = warmup_table(books, names)
    write_csv(meta, "cache_meta.csv", out_dir)
    print("缓存与可交易起始已写入 cache_meta.csv")
    print(meta[["标的", "缓存文件", "日线起始", "日线结束", "可交易起始"]].to_string(index=False))
    print(f"全部 {len(names)} 个可交易的共同起点: {pd.Timestamp(common).date().isoformat()}")
    print(f"最早一个可交易日: {pd.Timestamp(earliest).date().isoformat()}")

    print("运行组合第一层（只持 1 个单位）…")
    sim_kw = dict(
        net_scale=net_scale,
        regime=regime,
        n_tickers=n_sleeves,
        cta_stop_block_same_dir=cta_stop_block_same_dir,
        stop_mode=stop_mode,
        stop_trigger=stop_trigger,
        chandelier_lookback=chandelier_lookback,
    )
    port_l1 = simulate(books, layer=1, tickers=names, **sim_kw)
    print("运行组合第二层（加减仓）…")
    port_l2 = simulate(books, layer=2, tickers=names, **sim_kw)
    if int(port_l1["position"]["units"].max()) > 1:
        raise AssertionError("第一层出现超过 1 个单位")
    if int(port_l2["position"]["units"].max()) > 4:
        raise AssertionError("第二层出现超过 4 个单位")
    # 袖子必须是 E/n_sleeves
    sl = port_l2["equity"]["sleeve"].to_numpy(dtype=float)
    ev = port_l2["equity"]["equity"].to_numpy(dtype=float)
    if len(sl) and not np.allclose(sl, ev / n_sleeves, rtol=0, atol=1e-8):
        raise AssertionError(f"袖子不是 E/{n_sleeves}")

    standalone = {}
    for t in names:
        print(f"运行单标的两层: {t}")
        standalone[(t, 1)] = simulate(books, layer=1, tickers=[t], **sim_kw)
        standalone[(t, 2)] = simulate(books, layer=2, tickers=[t], **sim_kw)

    # ----- 组合净值（共同样本） -----
    nav1_common = nav_from_equity(port_l1["equity"]["equity"], common)
    nav2_common = nav_from_equity(port_l2["equity"]["equity"], common)
    r1 = daily_returns_from_equity(port_l1["equity"]["equity"])
    r2 = daily_returns_from_equity(port_l2["equity"]["equity"])
    perf1 = performance(nav1_common, r1, _end_equity_on(port_l1["equity"], common))
    perf2 = performance(nav2_common, r2, _end_equity_on(port_l2["equity"], common))
    perf1["共同起点权益"] = _start_equity_on(port_l1["equity"], common)
    perf2["共同起点权益"] = _start_equity_on(port_l2["equity"], common)

    # 扩展样本（从最早可交易日），只作为第二套净值，并标明当时缺谁
    nav1_ext = nav_from_equity(port_l1["equity"]["equity"], earliest)
    nav2_ext = nav_from_equity(port_l2["equity"]["equity"], earliest)
    perf1_ext = performance(nav1_ext, r1, _end_equity_on(port_l1["equity"], earliest))
    perf2_ext = performance(nav2_ext, r2, _end_equity_on(port_l2["equity"], earliest))
    perf1_ext["共同起点权益"] = _start_equity_on(port_l1["equity"], earliest)
    perf2_ext["共同起点权益"] = _start_equity_on(port_l2["equity"], earliest)

    rows = [
        summary_row("组合", 1, f"全部{len(names)}个可交易起（主样本）", perf1),
        summary_row("组合", 2, f"全部{len(names)}个可交易起（主样本）", perf2),
        summary_row("组合", 1, "最早可交易日起（扩展样本，名单未齐）", perf1_ext),
        summary_row("组合", 2, "最早可交易日起（扩展样本，名单未齐）", perf2_ext),
    ]

    ticker_navs = {}
    ticker_starts = {}
    for t in names:
        start = books[t]["first_tradable"]
        for layer in (1, 2):
            sim = standalone[(t, layer)]
            nav = nav_from_equity(sim["equity"]["equity"], start)
            rr = daily_returns_from_equity(sim["equity"]["equity"])
            perf = performance(nav, rr, _end_equity_on(sim["equity"], start))
            perf["共同起点权益"] = _start_equity_on(sim["equity"], start)
            # 单标的账户仍从 100 万起，袖子永远 E/11，其余 10 份现金
            rows.append(
                summary_row(
                    t,
                    layer,
                    f"该标的可交易起（独立账户，袖子仍为E/{n_sleeves}）",
                    perf,
                    {"分组": GROUP[t]},
                )
            )
        ticker_navs[t] = [
            ("第一层", nav_from_equity(standalone[(t, 1)]["equity"]["equity"], start), "-"),
            ("第二层", nav_from_equity(standalone[(t, 2)]["equity"]["equity"], start), "-"),
        ]
        ticker_starts[t] = f"起点 {pd.Timestamp(start).date().isoformat()} 净值=1"

    summary = pd.DataFrame(rows)
    write_csv(summary, "summary.csv", out_dir)

    yearly_parts = []
    for layer, sim, perf_start, sample in (
        (1, port_l1, common, f"全部{len(names)}个可交易起（主样本）"),
        (2, port_l2, common, f"全部{len(names)}个可交易起（主样本）"),
        (1, port_l1, earliest, "最早可交易日起（扩展样本，名单未齐）"),
        (2, port_l2, earliest, "最早可交易日起（扩展样本，名单未齐）"),
    ):
        y = yearly_returns(sim["equity"]["equity"], perf_start)
        y.insert(0, "标的", "组合")
        y.insert(1, "层级", layer)
        y.insert(2, "样本", sample)
        yearly_parts.append(y)
    for t in names:
        start = books[t]["first_tradable"]
        for layer in (1, 2):
            y = yearly_returns(standalone[(t, layer)]["equity"]["equity"], start)
            y.insert(0, "标的", t)
            y.insert(1, "层级", layer)
            y.insert(2, "样本", "该标的可交易起（独立账户）")
            yearly_parts.append(y)
    yearly = pd.concat(yearly_parts, ignore_index=True)
    write_csv(yearly, "yearly.csv", out_dir)

    # 名义 / 单位占用：组合主样本 + 各独立账户
    occ_port = unit_occupancy(port_l2["position"], common)
    occ_port.insert(0, "来源", "组合主样本")
    occ_parts = [occ_port]
    for t in names:
        occ = unit_occupancy(standalone[(t, 2)]["position"], books[t]["first_tradable"])
        occ.insert(0, "来源", "独立账户")
        occ_parts.append(occ)
    occ = pd.concat(occ_parts, ignore_index=True)
    write_csv(occ, "units_occupancy.csv", out_dir)

    # 组合主样本总名义、净名义（第二层；当日没有 bar 的持仓用最近收盘）
    pos_l2 = position_from_shares(port_l2["position"], port_l2["equity"], common)
    write_csv(pos_l2.reset_index(), "notional_equity_l2_common.csv", out_dir)

    later_meta = {}
    rank_table, pyramid_trades = attribution(port_l2["closed"])
    # 主样本归因：只保留共同起点及之后平掉的 lot，另附独立账户归因
    if not rank_table.empty:
        write_csv(rank_table, "unit_attribution_portfolio_alldates.csv", out_dir)
    closed_common = port_l2["closed"]
    if closed_common is not None and not closed_common.empty:
        cc = closed_common[pd.to_datetime(closed_common["date"]) >= pd.Timestamp(common)]
        rank_c, trades_c = attribution(cc)
        write_csv(rank_c, "unit_attribution_portfolio_common.csv", out_dir)
        if not trades_c.empty:
            write_csv(trades_c, "unit_attribution_pyramid_trades_common.csv", out_dir)
            later_meta["pyramid_trades"] = int(len(trades_c))
            later_meta["pyramid_later_more"] = int(trades_c["后加是否多于单位1"].sum())
    stand_closed = []
    for t in names:
        c = standalone[(t, 2)]["closed"]
        if c is not None and not c.empty:
            stand_closed.append(c)
    if stand_closed:
        rank_s, trades_s = attribution(pd.concat(stand_closed, ignore_index=True))
        write_csv(rank_s, "unit_attribution_standalone.csv", out_dir)
        if not trades_s.empty:
            write_csv(trades_s, "unit_attribution_pyramid_trades_standalone.csv", out_dir)

    examples = pick_examples(port_l2, books)
    write_csv(examples, "examples.csv", out_dir)

    port_l1["equity"].reset_index().to_csv(out_dir / "equity_portfolio_l1.csv", index=False)
    port_l2["equity"].reset_index().to_csv(out_dir / "equity_portfolio_l2.csv", index=False)
    port_l2["opened"].to_csv(out_dir / "trades_opened_l2.csv", index=False)
    port_l2["closed"].to_csv(out_dir / "trades_closed_l2.csv", index=False)
    port_l2["position"].to_csv(out_dir / "position_portfolio_l2.csv", index=False)
    port_l1["position"].to_csv(out_dir / "position_portfolio_l1.csv", index=False)
    if regime is not None:
        frames = []
        for sim in (port_l1, port_l2):
            b = sim.get("blocked")
            if b is not None and not b.empty:
                frames.append(b)
        write_csv(pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(), "blocked_by_regime.csv", out_dir)
    if net_scale is not None:
        sc = port_l2.get("scales")
        sc1 = port_l1.get("scales")
        frames = [x for x in (sc1, sc) if x is not None and not x.empty]
        write_csv(pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(), "scale_events.csv", out_dir)

    missing_at_earliest = [
        t for t in names if pd.Timestamp(books[t]["first_tradable"]) > pd.Timestamp(earliest)
    ]
    missing_txt = "、".join(
        f"{t}（{pd.Timestamp(books[t]['first_tradable']).date().isoformat()} 才可交易）"
        for t in missing_at_earliest
    )
    common_s = pd.Timestamp(common).date().isoformat()
    early_s = pd.Timestamp(earliest).date().isoformat()
    e1 = _start_equity_on(port_l1["equity"], common)
    e2 = _start_equity_on(port_l2["equity"], common)

    plot_portfolio_with_position(
        out_dir / "equity_portfolio_common.png",
        f"组合净值：第一层 vs 第二层（全部 {len(names)} 个可交易起，起点 {common_s} 净值=1）",
        [("第一层 只持1个单位", nav1_common, "-"), ("第二层 加减仓", nav2_common, "-")],
        f"起点 {common_s} 净值=1。第一层当日权益 {e1:,.0f}，第二层当日权益 {e2:,.0f}（共同起点前已有盈亏）。下图是第二层收盘后仓位。",
        pos_l2,
        f"第二层仓位 / 权益（{common_s} 起）。总仓位 = Σ|股数×价|，净仓位 = Σ股数×价（多头为正，空头为负）",
        cap_level=net_scale,
    )
    plot_portfolio(
        out_dir / "equity_portfolio_extended.png",
        f"组合净值扩展样本（从 {early_s} 起，当时名单未齐，不可与主样本直接比）",
        [("第一层 只持1个单位", nav1_ext, "-"), ("第二层 加减仓", nav2_ext, "-")],
        f"起点 {early_s} 净值=1。当日尚未可交易：{missing_txt}。",
    )
    plot_ticker_multiples(
        out_dir / "equity_tickers_standalone.png",
        ticker_navs,
        ticker_starts,
        "各标的独立账户净值（袖子仍为 E/11，其余为现金）。各图用自己的可交易日起点，净值=1，样本不同不可横比。",
    )
    plot_units(
        out_dir / "units_occupancy_common.png",
        occ_port,
        f"第二层在组合主样本（{common_s} 起）各标的停留在 0–4 个单位的时间占比",
    )
    plot_notional(
        out_dir / "notional_equity_l2_common.png",
        port_l2["equity"],
        common,
        f"第二层组合主样本（{common_s} 起）总名义/权益。本系统按风险而不是按名义定仓。",
    )
    if not rank_table.empty:
        plot_attribution(
            out_dir / "unit_attribution_portfolio.png",
            rank_table,
            "第二层组合（全部日期）单位 1 与后加单位的累计美元盈亏，按真实成交归因",
        )

    # 预设与 momo 主方法（long_only 跟保存预设，不再按分组强制覆盖）
    preset_rows = []
    for t in names:
        p = books[t]["preset"]
        if p is None:
            preset_rows.append(
                {
                    "标的": t,
                    "分组": GROUP[t],
                    "预设来源": "无（只走 CTA）",
                    "pivot_order": "",
                    "min_count": "",
                    "dedup_bars": "",
                    "ma_n": "",
                    "adx_th": "",
                    "mode": "",
                    "保存的long_only": books[t]["saved_long_only"],
                    "实际long_only": "不适用",
                    "主方法": "",
                    "summary": "",
                }
            )
            continue
        preset_rows.append(
            {
                "标的": t,
                "分组": GROUP[t],
                "预设来源": "KBE_PRESET" if t == "KBE" else "fixed_presets.json",
                "pivot_order": p["pivot_order"],
                "min_count": p["min_count"],
                "dedup_bars": p["dedup_bars"],
                "ma_n": p["ma_n"],
                "adx_th": p["adx_th"],
                "mode": p["mode"],
                "保存的long_only": books[t]["saved_long_only"],
                "实际long_only": p["long_only"],
                "主方法": books[t].get("method_summary") or "",
                "summary": p.get("summary", ""),
            }
        )
    write_csv(pd.DataFrame(preset_rows), "presets_used.csv", out_dir)

    # 写出一份简短的中文结果稿，供对照
    def fmt_pct(x):
        return "" if x is None or (isinstance(x, float) and not np.isfinite(x)) else f"{x*100:.2f}%"

    def fmt_n(x):
        return "" if x is None or (isinstance(x, float) and not np.isfinite(x)) else f"{x:.2f}"

    def fmt_row(p):
        return (
            f"CAGR {fmt_pct(p['年化收益'])}，波动 {fmt_pct(p['年化波动'])}，"
            f"夏普 {fmt_n(p['夏普'])}，最大回撤 {fmt_pct(p['最大回撤'])}，"
            f"期末净值 {fmt_n(p['期末净值'])}，期末权益 {p['期末权益']:,.0f}，"
            f"样本 {p['起始']} 至 {p['结束']}，收益天数 {p['样本天数']}"
        )

    # 后加单位是否整体多于单位 1
    later_vs_first = {}
    if not port_l2["closed"].empty:
        cc = port_l2["closed"]
        if common is not None:
            ccom = cc[pd.to_datetime(cc["date"]) >= pd.Timestamp(common)]
        else:
            ccom = cc
        p1 = float(ccom.loc[ccom["unit_rank"] == 1, "pnl"].sum()) if len(ccom) else 0.0
        pL = float(ccom.loc[ccom["unit_rank"] >= 2, "pnl"].sum()) if len(ccom) else 0.0
        later_vs_first = {"unit1": p1, "later": pL, "later_more": pL > p1, **later_meta}

    cta_block_effective = (
        CTA_STOP_BLOCK_SAME_DIR if cta_stop_block_same_dir is None else bool(cta_stop_block_same_dir)
    )
    stop_mode_eff = STOP_MODE if stop_mode is None else str(stop_mode)
    stop_trigger_eff = STOP_TRIGGER if stop_trigger is None else str(stop_trigger)
    chandelier_lb_eff = (
        int(CHANDELIER_LOOKBACK) if chandelier_lookback is None else int(chandelier_lookback)
    )
    snapshot = {
        "common_start": common_s,
        "earliest_start": early_s,
        "missing_at_earliest": missing_at_earliest,
        "start_equity_l1_common": e1,
        "start_equity_l2_common": e2,
        "end_equity_l1_common": perf1["期末权益"],
        "end_equity_l2_common": perf2["期末权益"],
        "unit_risk_pct": UNIT_RISK_PCT,
        "hold_bars": HOLD_BARS,
        "net_scale": net_scale,
        "regime": regime is not None,
        "cta_stop_block_same_dir": cta_block_effective,
        "stop_mode": stop_mode_eff,
        "stop_trigger": stop_trigger_eff,
        "chandelier_lookback": chandelier_lb_eff,
        "later_vs_first_common": later_vs_first,
    }
    (out_dir / "run_snapshot.json").write_text(
        json.dumps(snapshot, ensure_ascii=False, indent=2, default=str)
    )

    lines = []
    lines.append("# 回测结果摘要（自动写出，细节以 csv / png 为准）")
    lines.append("")
    lines.append(f"- 主样本起点（全部 {len(names)} 个可交易）：{common_s}。第一层当日权益 {e1:,.2f}，第二层 {e2:,.2f}。")
    lines.append(f"- 扩展样本起点（最早可交易）：{early_s}。当时尚未可交易：{missing_txt}。两套样本不可直接相比。")
    lines.append(f"- HARD-CODED：UNIT_RISK_PCT={UNIT_RISK_PCT}。覆盖持有跟 momo 尖峰根数；HOLD_BARS={HOLD_BARS} 仅作回退。")
    lines.append("- 信号方向 6 条跟随 momo primary_switch_position（背离/九转主方法、保存预设 long_only、尖峰持有）。")
    if net_scale is not None:
        lines.append(f"- 净仓位上限 SCALE_CAP={net_scale}（决策后若 |净名义|>E，所有股数乘以 E/|净名义|，只缩小不放大）。")
    if regime is not None:
        lines.append("- 叠加冻结相关 regime 覆盖（applied risk-off 生效日限制与 SPY 60 日相关同向的仓位）。")
    if not cta_block_effective:
        lines.append("- CTA 止损后再进：cta_stop_block_same_dir=False（次日起空仓且 cta_dir≠0 可再进，含同向）。")
    if stop_mode_eff != "latest_fill" or stop_trigger_eff != "close":
        lines.append(
            f"- 止损：stop_mode={stop_mode_eff}，stop_trigger={stop_trigger_eff}"
            + (f"，chandelier_lookback={chandelier_lb_eff}" if stop_mode_eff == "chandelier" else "")
            + "。"
        )
    if net_scale is None and regime is None:
        lines.append("- 本套结果未加净仓位处理，也未叠加 regime。")
    lines.append("")
    lines.append("## 组合主样本")
    lines.append(f"- 第一层：{fmt_row(perf1)}")
    lines.append(f"- 第二层：{fmt_row(perf2)}")
    lines.append("")
    lines.append("## 组合扩展样本（名单未齐，不可与主样本直接比）")
    lines.append(f"- 第一层：{fmt_row(perf1_ext)}")
    lines.append(f"- 第二层：{fmt_row(perf2_ext)}")
    lines.append("")
    lines.append("## 各标的独立账户（自己的可交易起点，样本不同不可横比）")
    for t in names:
        p1 = summary[(summary["标的"] == t) & (summary["层级"] == 1)].iloc[0]
        p2 = summary[(summary["标的"] == t) & (summary["层级"] == 2)].iloc[0]
        lines.append(f"- {t} 第一层：{fmt_row(p1)}")
        lines.append(f"- {t} 第二层：{fmt_row(p2)}")
    (out_dir / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    print(f"\n全部输出在 {out_dir}")
    return {
        "out_dir": out_dir,
        "net_scale": net_scale,
        "regime": regime is not None,
        "books": books,
        "common": common,
        "earliest": earliest,
        "port_l1": port_l1,
        "port_l2": port_l2,
        "standalone": standalone,
        "summary": summary,
        "yearly": yearly,
        "nav1_common": nav1_common,
        "nav2_common": nav2_common,
        "perf1": perf1,
        "perf2": perf2,
        "e1": e1,
        "e2": e2,
        "pos_l2": pos_l2,
    }


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="CTA+背离+N单位回测")
    parser.add_argument("--net-scale", action="store_true", help="收盘后等比缩小净仓位。已交付结果在 output_netscale/，默认不覆盖。")
    parser.add_argument("--out", default=None, help="输出目录。未指定时：--net-scale 需要另给新目录，默认不覆盖已交付目录。")
    parser.add_argument(
        "--cta-stop-reenter",
        action="store_true",
        help="第二层 CTA 止损后次日起允许同向再进（cta_stop_block_same_dir=False；第一层无影响）",
    )
    args = parser.parse_args()
    cta_block = False if args.cta_stop_reenter else None
    if args.net_scale:
        dest = Path(args.out) if args.out else OUTPUT_NETSCALE_DIR
        if dest.resolve() == OUTPUT_NETSCALE_DIR.resolve():
            raise SystemExit("等比缩小已交付在 output_netscale/，默认不覆盖。如需重跑请指定 --out 到新目录。")
        main(output_dir=dest, net_scale=SCALE_CAP, cta_stop_block_same_dir=cta_block)
    elif args.out:
        main(output_dir=args.out, net_scale=None, cta_stop_block_same_dir=cta_block)
    else:
        print("未加处理的已交付结果在 output/ 和 output_uncapped/，等比缩小在 output_netscale/，默认不再覆盖。")
        print("相关 regime 覆盖：python run_regime.py")
