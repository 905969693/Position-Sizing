"""在未加路径上叠加冻结相关 regime 覆盖，写到 output_regime/。

不覆盖 output/、output_uncapped/、output_netscale/。不把覆盖加到等比缩小上。
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from engine import simulate
from parameters import (
    HOLD_BARS,
    OUTPUT_REGIME_DIR,
    OUTPUT_UNCAPPED_DIR,
    SAMPLE_END,
    TICKERS,
    UNIT_RISK_PCT,
)
from regime import build_regime, forbidden_direction
from report import (
    daily_returns_from_equity,
    nav_from_equity,
    performance,
    plot_nav_overlay,
    plot_portfolio_with_position,
    position_from_shares,
    yearly_returns,
)
from compare_report import build_manifest, provenance, update_manifest_benchmark, write_manifest
from parameters import N_TICKERS, ROLLING_SHARPE_WINDOW
from run import _end_equity_on, _start_equity_on, first_all_tradable, main, write_csv
from sample_utils import clip_books, load_equity_csv, perf_until, position_stats, verify_uncapped
from signals import load_universe

COMMON_START = pd.Timestamp("2008-01-07")
UNTIL_2024 = pd.Timestamp("2024-12-31")


def _fail(msg: str) -> None:
    raise SystemExit("断言失败，已停止。\n" + msg)


def equity_perf_from_csv(path: Path, start, end=SAMPLE_END) -> dict:
    """独立从权益 CSV 重算主样本指标（CAGR 用 365.25 日历年，波动/夏普 ×√252）。"""
    eq = load_equity_csv(path)
    s = eq["equity"].sort_index()
    s = s.loc[(s.index >= pd.Timestamp(start)) & (s.index <= pd.Timestamp(end))]
    nav = s / float(s.iloc[0])
    ret = s.pct_change()
    perf = performance(nav, ret, float(s.iloc[-1]))
    perf["共同起点权益"] = float(s.iloc[0])
    thru = perf_until(eq["equity"], start, UNTIL_2024)
    perf["截至2024-12-31年化收益"] = thru["年化收益"]
    perf["截至2024-12-31净值"] = thru["期末净值"]
    return perf


def assert_regime_invariants(sim: dict, regime: dict, layer: int) -> dict:
    """核对滞后盈亏、单位上限、禁止方向、以及 regime 平仓不是 CTA 止损。"""
    pos = sim["position"].copy()
    pos["date"] = pd.to_datetime(pos["date"])
    applied = regime["applied_union"]
    notes = {"layer": layer, "no_bar_exceptions": []}

    max_units = int(pos["units"].max()) if not pos.empty else 0
    cap = 1 if layer == 1 else 4
    if max_units > cap:
        _fail(f"第{layer}层出现超过 {cap} 个单位：{max_units}")

    closed = sim["closed"]
    if closed is not None and not closed.empty:
        reasons = set(closed["reason"].astype(str))
        if any("regime" in r and "CTA止损" in r for r in reasons):
            _fail("regime 平仓被记成了 CTA止损")
        # CTA止损 rows should not be the regime ones
        # After regime flatten, cta_armed_dir is 0; we check via a proxy:
        # no closed reason combines them. Also flatten reasons only regime平*

    # accepted opens/adds in forbidden direction on applied risk-off days
    opened = sim["opened"]
    if opened is not None and not opened.empty:
        op = opened.copy()
        op["date"] = pd.to_datetime(op["date"])
        for _, row in op.iterrows():
            d, tic, direction = row["date"], row["ticker"], int(row["direction"])
            if d not in applied.index or not bool(applied.loc[d]):
                continue
            series = regime["corr_lookup"].get(tic)
            if series is None or d not in series.index:
                continue
            c = series.loc[d]
            c = float(c) if np.isfinite(c) else np.nan
            forbid = forbidden_direction(c)
            if forbid != 0 and direction == forbid:
                _fail(
                    f"第{layer}层在已生效 risk-off 日接受了禁止方向的开仓/加仓："
                    f"{d.date()} {tic} dir={direction} corr={c}"
                )

    # after close, no ticker with computable corr!=0 still holds forbidden side,
    # except names with no bar that day
    # Use end-of-day position rows (post flatten). For tickers with a bar, action is written.
    # Reconstruct holdings from last position row per ticker-date, ffill shares across union.
    if pos.empty:
        return notes
    # prefer decision rows; if multiple, last
    pos = pos.sort_values(["date", "ticker"])
    # books calendars: a ticker "had a bar" if close is finite and action != 等比缩小? no scale here.
    # We record tradable/close on bar days. Scale-only rows don't exist.
    # A row exists for each ticker with a bar. Missing row = no bar.
    names = list(sim["tickers"])
    dates = sorted(pos["date"].unique())
    exceptions = []
    holds_bad = []
    for d in dates:
        if d not in applied.index or not bool(applied.loc[d] if not isinstance(applied.loc[d], pd.Series) else applied.loc[d].iloc[-1]):
            continue
        day = pos[pos["date"] == d]
        present = set(day["ticker"])
        for tic in names:
            series = regime["corr_lookup"].get(tic)
            corr = np.nan
            if series is not None and d in series.index:
                corr = series.loc[d]
                corr = float(corr) if np.isfinite(corr) else np.nan
            forbid = forbidden_direction(corr)
            if forbid == 0:
                continue
            if tic not in present:
                # no bar today: allowed to still hold forbidden using last close
                exceptions.append({"date": d, "ticker": tic, "layer": layer, "corr": corr, "forbidden": forbid})
                continue
            row = day[day["ticker"] == tic].iloc[-1]
            td = int(row["trade_dir"]) if pd.notna(row["trade_dir"]) else 0
            sh = float(row["shares"])
            if td == forbid or (sh != 0 and int(np.sign(sh)) == forbid):
                holds_bad.append((str(pd.Timestamp(d).date()), tic, td, sh, corr))
    if holds_bad:
        _fail(f"第{layer}层 risk-off 收盘后仍持有禁止方向（且当日有 bar）：{holds_bad[:8]}")
    notes["no_bar_exceptions"] = exceptions
    notes["n_no_bar_exceptions"] = len(exceptions)
    return notes


def assert_cta_stop_lock_not_from_regime(sim: dict) -> None:
    """regime 平仓不得单独把同向锁武装起来。

    启发式：若某标的刚因 regime 平仓，随后在 CTA 方向未变、也没有新的 CTA止损 的情况下
    一直空仓到 risk-off 结束之后仍因武装而开不进去，则失败。
    更直接：平仓记录里 regime 原因与 CTA止损 分离；开仓失败不得来自武装。
    引擎在 regime 平仓时把 cta_armed_dir 置 0，这里再确认平仓原因集合。
    """
    closed = sim["closed"]
    if closed is None or closed.empty:
        return
    # 同一日同一标的不应既是 CTA止损 又是 regime 平
    c = closed.copy()
    c["date"] = pd.to_datetime(c["date"])
    both = (
        c.groupby(["date", "ticker"])["reason"]
        .apply(lambda s: {"CTA止损"} <= set(s) and bool(set(s) & {"regime平多", "regime平空"}))
    )
    if both.any():
        _fail("同一日同一标的同时出现 CTA止损 与 regime 平仓")


def yearly_table(equities: dict, start) -> pd.DataFrame:
    frames = []
    for label, eq in equities.items():
        y = yearly_returns(eq, start)
        y.insert(0, "组合", label)
        frames.append(y)
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def corr_sign_stats(regime: dict, start, end) -> pd.DataFrame:
    applied = regime["applied_union"]
    applied = applied.loc[(applied.index >= start) & (applied.index <= end)]
    off_days = applied[applied].index
    rows = []
    for t in TICKERS:
        s = regime["corr_lookup"].get(t)
        if s is None:
            continue
        sub = s.reindex(off_days)
        n = int(len(sub))
        miss = int(sub.isna().sum())
        pos = int((sub > 0).sum())
        neg = int((sub < 0).sum())
        zero = int((sub == 0).sum())
        rows.append(
            {
                "ticker": t,
                "risk_off天数": n,
                "corr>0": pos,
                "corr<0": neg,
                "corr==0": zero,
                "corr缺失": miss,
                "占比>0": pos / n if n else np.nan,
                "占比<0": neg / n if n else np.nan,
                "占比缺失": miss / n if n else np.nan,
            }
        )
    return pd.DataFrame(rows)


def event_stats(sim, start, end, layer) -> pd.DataFrame:
    rows = []
    closed = sim["closed"]
    if closed is not None and not closed.empty:
        c = closed.copy()
        c["date"] = pd.to_datetime(c["date"])
        c = c[(c["date"] >= start) & (c["date"] <= end)]
        for reason in ("regime平多", "regime平空"):
            sub = c[c["reason"] == reason]
            if sub.empty:
                continue
            for tic, g in sub.groupby("ticker"):
                rows.append({"layer": layer, "类型": reason, "ticker": tic, "次数": int(len(g))})
    blocked = sim.get("blocked")
    if blocked is not None and not blocked.empty:
        b = blocked.copy()
        b["date"] = pd.to_datetime(b["date"])
        b = b[(b["date"] >= start) & (b["date"] <= end)]
        if "kind" in b.columns:
            for (tic, kind), g in b.groupby(["ticker", "kind"]):
                label = "regime拦开仓" if kind == "开仓" else ("regime拦加仓" if kind == "加仓" else kind)
                rows.append({"layer": layer, "类型": label, "ticker": tic, "次数": int(len(g))})
    return pd.DataFrame(rows)


def main_regime():
    out = OUTPUT_REGIME_DIR
    out.mkdir(parents=True, exist_ok=True)

    print("加载日线、预设、信号…")
    books = clip_books(load_universe(), end=SAMPLE_END)
    common = first_all_tradable(books)
    if pd.Timestamp(common) != COMMON_START:
        _fail(f"共同起点是 {common}，期望 {COMMON_START.date()}")

    uncapped = verify_uncapped(books, common)

    print("计算冻结相关 regime，并与 gate_z_grid_daily.csv 对照至 2026-11-13…")
    regime = build_regime(books, end=SAMPLE_END)
    check = regime["check"]
    print(
        f"  对照重叠 {check['n_overlap']} 日（{check['first']} 至 {check['last']}）："
        f"z_match={check['z_match']} maxabs={check['z_maxabs']:.3e}，"
        f"s_match={check['s_match']}，信号不一致 {check['signal_mismatches']} 日"
    )
    if not check["z_match"] or check["signal_mismatches"] != 0:
        _fail(f"与 gate_z_grid_daily.csv 对照失败：{check}")

    write_csv(regime["sources"], "regime_data_sources.csv", out)
    write_csv(regime["daily"].reset_index(), "regime_daily.csv", out)
    write_csv(regime["corrs"].reset_index().rename(columns={"index": "date"}), "corr_spy_60.csv", out)

    applied = regime["applied_union"]
    applied_c = applied.loc[(applied.index >= COMMON_START) & (applied.index <= SAMPLE_END)]
    n_off = int(applied_c.sum())
    print(f"主样本已生效 risk-off 天数：{n_off} / {len(applied_c)}")
    eps = regime["episodes_full"]
    if not eps.empty:
        eps_c = eps[(eps["end"] >= COMMON_START) & (eps["start"] <= SAMPLE_END)].copy()
        write_csv(eps_c, "regime_episodes.csv", out)
        print(f"主样本相关片段 {len(eps_c)} 段（完整日历上共 {len(eps)} 段）")
    else:
        write_csv(pd.DataFrame(columns=["start", "end", "days"]), "regime_episodes.csv", out)

    print("已交付未加数字一致，开始跑未加 + regime 覆盖（两层及单标的账户）…")
    result = main(output_dir=out, net_scale=None, books=books, regime=regime)

    # asserts
    notes = {}
    for layer, sim in ((1, result["port_l1"]), (2, result["port_l2"])):
        notes[layer] = assert_regime_invariants(sim, regime, layer)
        assert_cta_stop_lock_not_from_regime(sim)
        print(f"  第{layer}层断言通过。无 bar 而未平禁止方向的例外 {notes[layer]['n_no_bar_exceptions']} 条。")

    exc = pd.DataFrame(notes[1]["no_bar_exceptions"] + notes[2]["no_bar_exceptions"])
    if not exc.empty:
        write_csv(exc, "regime_no_bar_exceptions.csv", out)
    else:
        write_csv(pd.DataFrame(columns=["date", "ticker", "layer", "corr", "forbidden"]), "regime_no_bar_exceptions.csv", out)

    # independent metrics from CSVs
    def pack(label, layer, method, path):
        p = equity_perf_from_csv(path, COMMON_START, SAMPLE_END)
        return {
            "组合": label,
            "层级": layer,
            "方法": method,
            "年化收益": p["年化收益"],
            "年化波动": p["年化波动"],
            "夏普": p["夏普"],
            "最大回撤": p["最大回撤"],
            "期末净值": p["期末净值"],
            "期末权益": p["期末权益"],
            "共同起点权益": p["共同起点权益"],
            "截至2024-12-31年化收益": p["截至2024-12-31年化收益"],
            "截至2024-12-31净值": p["截至2024-12-31净值"],
            "起始": p["起始"],
            "结束": p["结束"],
        }

    summary_rows = [
        pack("第1层 未加", 1, "未加", OUTPUT_UNCAPPED_DIR / "equity_portfolio_l1.csv"),
        pack("第2层 未加", 2, "未加", OUTPUT_UNCAPPED_DIR / "equity_portfolio_l2.csv"),
        pack("第1层 未加+regime", 1, "未加+regime", out / "equity_portfolio_l1.csv"),
        pack("第2层 未加+regime", 2, "未加+regime", out / "equity_portfolio_l2.csv"),
    ]
    summary = pd.DataFrame(summary_rows)
    write_csv(summary, "comparison_summary.csv", out)

    eq_u1 = load_equity_csv(OUTPUT_UNCAPPED_DIR / "equity_portfolio_l1.csv")["equity"]
    eq_u2 = load_equity_csv(OUTPUT_UNCAPPED_DIR / "equity_portfolio_l2.csv")["equity"]
    eq_r1 = load_equity_csv(out / "equity_portfolio_l1.csv")["equity"]
    eq_r2 = load_equity_csv(out / "equity_portfolio_l2.csv")["equity"]
    yearly = yearly_table(
        {
            "第1层 未加": eq_u1,
            "第2层 未加": eq_u2,
            "第1层 未加+regime": eq_r1,
            "第2层 未加+regime": eq_r2,
        },
        COMMON_START,
    )
    write_csv(yearly, "comparison_yearly.csv", out)

    # rank / sign notes
    pivot = yearly.pivot(index="年", columns="组合", values="收益率")
    want = ["第1层 未加", "第2层 未加", "第1层 未加+regime", "第2层 未加+regime"]
    for c in want:
        if c not in pivot.columns:
            raise SystemExit(f"分年表缺列 {c}")
    rank_rows = []
    for yr, row in pivot.iterrows():
        l1u, l2u, l1r, l2r = [row[c] for c in want]

        def sgn(x):
            return 1 if x > 0 else (-1 if x < 0 else 0)

        def rnk(a, b):
            return "L2>L1" if a > b else ("L2<L1" if a < b else "L2=L1")

        rank_rows.append(
            {
                "年": int(yr),
                "L1未加": l1u,
                "L2未加": l2u,
                "L1regime": l1r,
                "L2regime": l2r,
                "L1符号相对未加变": sgn(l1r) != sgn(l1u),
                "L2符号相对未加变": sgn(l2r) != sgn(l2u),
                "未加_L2vsL1": rnk(l2u, l1u),
                "regime_L2vsL1未加": rnk(l2r, l1u),
                "regime内部_L2vsL1": rnk(l2r, l1r),
                "L2相对L1未加名次变": rnk(l2r, l1u) != rnk(l2u, l1u),
            }
        )
    rank = pd.DataFrame(rank_rows)
    write_csv(rank, "comparison_yearly_rank.csv", out)

    # events and corr signs
    ev = pd.concat(
        [event_stats(result["port_l1"], COMMON_START, SAMPLE_END, 1),
         event_stats(result["port_l2"], COMMON_START, SAMPLE_END, 2)],
        ignore_index=True,
    )
    write_csv(ev, "regime_event_counts.csv", out)
    signs = corr_sign_stats(regime, COMMON_START, SAMPLE_END)
    write_csv(signs, "corr_sign_on_riskoff.csv", out)

    # position stats
    def pos_frame(sim, start=COMMON_START):
        eq = sim["equity"]
        if "gross_notional" in eq.columns and "net_notional" in eq.columns:
            df = eq.copy()
            if "date" not in df.columns:
                df = df.reset_index()
            df["date"] = pd.to_datetime(df["date"] if "date" in df.columns else df.index)
            df = df[(df["date"] >= start) & (df["date"] <= SAMPLE_END)]
            return pd.DataFrame(
                {
                    "gross_to_equity": df["gross_notional"] / df["equity"],
                    "net_to_equity": df["net_notional"] / df["equity"],
                }
            )
        return position_from_shares(sim["position"], sim["equity"], start)

    # uncapped l2 may lack net in equity; use position_from_shares if needed
    from report import position_from_shares as pfs

    def uncap_pos(layer):
        eq = load_equity_csv(OUTPUT_UNCAPPED_DIR / f"equity_portfolio_l{layer}.csv")
        pos_path = OUTPUT_UNCAPPED_DIR / f"position_portfolio_l{layer}.csv"
        if "net_to_equity" in eq.columns or "net_notional" in eq.columns:
            sl = eq.loc[(eq.index >= COMMON_START) & (eq.index <= SAMPLE_END)]
            g = sl["notional_to_equity"] if "notional_to_equity" in sl.columns else sl["gross_notional"] / sl["equity"]
            n = sl["net_to_equity"] if "net_to_equity" in sl.columns else sl["net_notional"] / sl["equity"]
            return pd.DataFrame({"gross_to_equity": g, "net_to_equity": n})
        if pos_path.is_file():
            pos = pd.read_csv(pos_path, parse_dates=["date"])
            return pfs(pos, eq.reset_index(), COMMON_START)
        # fallback notional file for l2
        npath = OUTPUT_UNCAPPED_DIR / "notional_equity_l2_common.csv"
        if layer == 2 and npath.is_file():
            n = pd.read_csv(npath, parse_dates=["date"])
            n = n[(n.date >= COMMON_START) & (n.date <= SAMPLE_END)]
            return pd.DataFrame({"gross_to_equity": n["gross_to_equity"], "net_to_equity": n["net_to_equity"]})
        return pd.DataFrame()

    pos_rows = []
    for lab, layer, method, df in (
        ("第1层 未加", 1, "未加", uncap_pos(1)),
        ("第2层 未加", 2, "未加", uncap_pos(2)),
        ("第1层 未加+regime", 1, "未加+regime", pos_frame(result["port_l1"])),
        ("第2层 未加+regime", 2, "未加+regime", pos_frame(result["port_l2"])),
    ):
        st = position_stats(df) if df is not None and not df.empty else {}
        st.update({"组合": lab, "层级": layer, "方法": method})
        pos_rows.append(st)
    write_csv(pd.DataFrame(pos_rows), "comparison_position_stats.csv", out)

    # charts
    nav_u1 = nav_from_equity(eq_u1, COMMON_START)
    nav_u2 = nav_from_equity(eq_u2, COMMON_START)
    nav_r1 = nav_from_equity(eq_r1, COMMON_START)
    nav_r2 = nav_from_equity(eq_r2, COMMON_START)
    e1u = float(eq_u1.loc[eq_u1.index >= COMMON_START].iloc[0])
    e2u = float(eq_u2.loc[eq_u2.index >= COMMON_START].iloc[0])
    e1r = float(eq_r1.loc[eq_r1.index >= COMMON_START].iloc[0])
    e2r = float(eq_r2.loc[eq_r2.index >= COMMON_START].iloc[0])
    plot_nav_overlay(
        out / "equity_l1_l2_uncapped_vs_regime.png",
        "组合净值：未加 vs 未加+regime（主样本 2008-01-07 起，净值=1）",
        [
            ("第一层 未加", nav_u1, "-"),
            ("第一层 未加+regime", nav_r1, "--"),
            ("第二层 未加", nav_u2, "-"),
            ("第二层 未加+regime", nav_r2, "-"),
        ],
        f"起点 2008-01-07 净值=1。未加 L1 {e1u:,.0f}、L2 {e2u:,.0f}；regime L1 {e1r:,.0f}、L2 {e2r:,.0f}。",
    )
    pos_l2 = position_from_shares(result["port_l2"]["position"], result["port_l2"]["equity"], COMMON_START)
    plot_portfolio_with_position(
        out / "equity_portfolio_common.png",
        "组合净值（未加+regime）：第一层 vs 第二层（主样本 2008-01-07 起，净值=1）",
        [("第一层 只持1个单位（regime）", nav_r1, "-"), ("第二层 加减仓（regime）", nav_r2, "-")],
        f"起点 2008-01-07 净值=1。第一层当日权益 {e1r:,.0f}，第二层当日权益 {e2r:,.0f}。下图是叠加 regime 后的第二层收盘仓位。",
        pos_l2,
        "第二层（未加+regime）仓位 / 权益（2008-01-07 起）。虚线为 ±100%。",
        cap_level=1.0,
    )

    # markdown report draft
    def fmt_pct(x):
        return f"{x*100:.2f}%" if np.isfinite(x) else ""

    def fmt_n(x):
        return f"{x:.2f}" if np.isfinite(x) else ""

    lines = ["# 未加 vs 未加+regime 对照（主样本）", ""]
    for r in summary_rows:
        lines.append(
            f"- {r['组合']}：CAGR {fmt_pct(r['年化收益'])}，波动 {fmt_pct(r['年化波动'])}，"
            f"夏普 {fmt_n(r['夏普'])}，最大回撤 {fmt_pct(r['最大回撤'])}，"
            f"期末净值 {fmt_n(r['期末净值'])}，期末权益 {r['期末权益']:,.0f}，"
            f"起点权益 {r['共同起点权益']:,.0f}；截至 2024-12-31 CAGR {fmt_pct(r['截至2024-12-31年化收益'])}，"
            f"净值 {fmt_n(r['截至2024-12-31净值'])}。"
        )
    lines += [
        "",
        f"## 已生效 risk-off（主样本 {COMMON_START.date()} 至 {SAMPLE_END.date()}）",
        f"- 天数 {n_off} / {len(applied_c)}（{n_off/len(applied_c)*100 if len(applied_c) else 0:.2f}%）。",
        f"- 与 gate_z_grid_daily.csv 至 2026-11-13 对照：z 一致={check['z_match']}，信号不一致 {check['signal_mismatches']} 日。",
        "",
        f"结果在 {out}",
        "未加结果仍在 output_uncapped/ 与 output/；等比缩小仍在 output_netscale/。均未覆盖。",
    ]
    (out / "comparison.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))

    snap = {
        "common_start": COMMON_START.date().isoformat(),
        "sample_end": SAMPLE_END.date().isoformat(),
        "unit_risk_pct": UNIT_RISK_PCT,
        "hold_bars": HOLD_BARS,
        "applied_risk_off_days": n_off,
        "applied_risk_off_pct": n_off / len(applied_c) if len(applied_c) else np.nan,
        "gate_check": check,
        "no_bar_exceptions": {str(k): v["n_no_bar_exceptions"] for k, v in notes.items()},
    }
    (out / "comparison_snapshot.json").write_text(json.dumps(snap, ensure_ascii=False, indent=2, default=str))
    manifest = build_manifest(
        universe="tickers_11",
        n_sleeves=N_TICKERS,
        common_start=COMMON_START,
        baseline_ref=str(OUTPUT_UNCAPPED_DIR.resolve()),
        sample_end=SAMPLE_END,
        study_id="11_regime",
        variants=[
            {
                "label": r["组合"],
                "layer": int(r["层级"]),
                "overlays": ["regime"] if "regime" in str(r["组合"]) else [],
                "方法": r["方法"],
            }
            for r in summary_rows
        ],
        extra={"gate_check": check, "applied_risk_off_days": n_off},
    )
    write_manifest(out, manifest, provenance(out, universe="tickers_11", tickers=list(TICKERS)))


def main_regime_cli(with_benchmark: bool = True) -> None:
    main_regime()
    if with_benchmark:
        from enrich_benchmark import enrich_output_dir

        enrich_output_dir(OUTPUT_REGIME_DIR, refresh_main_charts=False)
        update_manifest_benchmark(OUTPUT_REGIME_DIR, enriched=True, rolling_window=ROLLING_SHARPE_WINDOW)


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser()
    p.add_argument("--with-benchmark", action=argparse.BooleanOptionalAction, default=True)
    args = p.parse_args()
    main_regime_cli(with_benchmark=args.with_benchmark)
