"""在 13 标的未加路径上叠加冻结相关 regime，60 日相关须 |corr|>0.2 才平仓/拦截。

写到 output_13_regime_corr02/。只与 output_13/ 的 13 标的未加比较，
不对照 11 标的 2008 样本，也不对照 14 标的样本，也不把那些净值叠到图上。
不覆盖 output/、output_uncapped/、output_netscale/、output_regime/、output_regime_corr02/、output_14/。
不跑等比缩小，不加符号规则。
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from compare_report import (
    build_manifest,
    finalize_study,
    pack_perf_row,
    provenance,
    update_manifest_benchmark,
    yearly_rank_changes,
    yearly_table,
)
from mechanism_decomp import write_mechanism_reports
from parameters import (
    CHANDELIER_LOOKBACK,
    CTA_STOP_BLOCK_SAME_DIR,
    N_TICKERS_13,
    OUTPUT_13_DIR,
    OUTPUT_13_REGIME_CORR02_CTA_REENTER_DIR,
    OUTPUT_13_REGIME_CORR02_CHANDELIER_DIR,
    OUTPUT_13_REGIME_CORR02_DIR,
    ROLLING_SHARPE_WINDOW,
    SAMPLE_END,
    STOP_MODE,
    STOP_TRIGGER,
    TICKERS_13,
)
from regime import build_regime, forbidden_direction, load_regime_snapshot
from report import nav_from_equity, plot_nav_overlay, plot_portfolio_with_position, position_from_shares
from run import first_all_tradable, main, write_csv
from run_13 import EXPECTED_START, confirm_counts
from run_regime import (
    _fail,
    assert_cta_stop_lock_not_from_regime,
    assert_regime_invariants,
    event_stats,
)
from sample_utils import clip_books, load_equity_csv
from signals import load_universe

CORR_THRESH = 0.2
NEW_NAMES = ("TLT", "EWJ")


def corr_band_stats(regime: dict, start, end, tickers, thresh: float = CORR_THRESH) -> pd.DataFrame:
    applied = regime["applied_union"]
    applied = applied.loc[(applied.index >= start) & (applied.index <= end)]
    off_days = applied[applied].index
    rows = []
    n_off = int(len(off_days))
    for t in tickers:
        s = regime["corr_lookup"].get(t)
        if s is None:
            sub = pd.Series(np.nan, index=off_days)
        else:
            sub = s.reindex(off_days)
        miss = int(sub.isna().sum())
        finite = sub[sub.notna()]
        gt = int((finite > thresh).sum())
        lt = int((finite < -thresh).sum())
        band = int(((finite >= -thresh) & (finite <= thresh)).sum())
        rows.append(
            {
                "ticker": t,
                "risk_off天数": n_off,
                "corr>0.2": gt,
                "corr<-0.2": lt,
                "|corr|<=0.2": band,
                "corr缺失": miss,
                "占比>0.2": gt / n_off if n_off else np.nan,
                "占比<-0.2": lt / n_off if n_off else np.nan,
                "占比在带内": band / n_off if n_off else np.nan,
                "占比缺失": miss / n_off if n_off else np.nan,
            }
        )
    return pd.DataFrame(rows)


def applied_day_compare(regime: dict, start, end) -> dict:
    """13 标的联合日历 vs 四资产日历上的已生效 risk-off 天数。"""
    applied_u = regime["applied_union"]
    applied_u = applied_u.loc[(applied_u.index >= start) & (applied_u.index <= end)]
    daily = regime["daily"]
    four = daily["applied_risk_off"]
    four = four.loc[(four.index >= start) & (four.index <= end)]
    four_on = four[four].index
    union_on = applied_u[applied_u].index
    extra = union_on.difference(four_on)
    missing = four_on.difference(union_on)
    extra_why = []
    for d in extra:
        # 四资产当日无 bar，或当日四资产 applied 为 False
        in_four_cal = d in daily.index
        four_flag = bool(four.loc[d]) if d in four.index else False
        extra_why.append(
            {
                "date": pd.Timestamp(d).date().isoformat(),
                "在四资产日历": in_four_cal,
                "四资产当日applied": four_flag if in_four_cal else None,
                "说明": (
                    "联合日历上的额外日（典型：美股休市但外汇有 bar，沿用上一个四资产日的已生效状态）"
                    if not in_four_cal
                    else "四资产日但 applied 为 False，却出现在联合已生效集合（不应发生）"
                ),
            }
        )
    return {
        "union_days": int(len(applied_u)),
        "union_off": int(applied_u.sum()),
        "four_days": int(len(four)),
        "four_off": int(four.sum()),
        "extra_carry_days": [pd.Timestamp(d).date().isoformat() for d in extra],
        "missing_from_union": [pd.Timestamp(d).date().isoformat() for d in missing],
        "extra_why": extra_why,
    }


def flatten_event_totals(ev: pd.DataFrame) -> dict:
    out = {}
    if ev is None or ev.empty:
        return out
    for layer in (1, 2):
        sub = ev[ev["layer"] == layer]
        for typ in ("regime平多", "regime平空", "regime拦开仓", "regime拦加仓"):
            s = sub[sub["类型"] == typ]
            out[f"L{layer}_{typ}_lots或次数"] = int(s["次数"].sum()) if not s.empty else 0
            out[f"L{layer}_{typ}_标的日数"] = int(s["ticker"].nunique()) if not s.empty else 0
            # 上面 nunique 是 ticker count not ticker-days. 次数 already is lot or event count.
            # ticker-days: for flatten, multiple lots same ticker-day possible.
        # recompute ticker-days from trades later if needed
    return out


def ticker_day_event_counts(sim, start, end, layer) -> pd.DataFrame:
    """平仓按 lot 与按标的日；拦截已是事件次数。"""
    start, end = pd.Timestamp(start), pd.Timestamp(end)
    rows = []
    closed = sim["closed"]
    if closed is not None and not closed.empty:
        c = closed.copy()
        c["date"] = pd.to_datetime(c["date"])
        c = c[(c["date"] >= start) & (c["date"] <= end)]
        for reason in ("regime平多", "regime平空"):
            sub = c[c["reason"] == reason]
            lots = int(len(sub))
            tdays = int(sub.groupby(["date", "ticker"]).ngroups) if not sub.empty else 0
            rows.append({"layer": layer, "类型": reason, "lot次数": lots, "标的日数": tdays})
    blocked = sim.get("blocked")
    if blocked is not None and not blocked.empty:
        b = blocked.copy()
        b["date"] = pd.to_datetime(b["date"])
        b = b[(b["date"] >= start) & (b["date"] <= end)]
        if "kind" in b.columns:
            for kind, label in (("开仓", "regime拦开仓"), ("加仓", "regime拦加仓")):
                sub = b[b["kind"] == kind]
                n = int(len(sub))
                tdays = int(sub.groupby(["date", "ticker"]).ngroups) if not sub.empty else 0
                rows.append({"layer": layer, "类型": label, "lot次数": n, "标的日数": tdays})
    return pd.DataFrame(rows)


def main_13_corr02(
    *,
    with_benchmark: bool = True,
    cta_stop_reenter: bool = False,
    chandelier_stop: bool = False,
) -> dict:
    if cta_stop_reenter and chandelier_stop:
        raise SystemExit("不能同时指定 --cta-stop-reenter 与 --chandelier-stop。")
    stop_kw: dict = {}
    if chandelier_stop:
        out = Path(OUTPUT_13_REGIME_CORR02_CHANDELIER_DIR)
        cta_stop_block_same_dir = None
        study_id = "13_regime_corr02_chandelier"
        corr02_ref = Path(OUTPUT_13_REGIME_CORR02_DIR)
        stop_kw = dict(
            stop_mode="chandelier",
            stop_trigger="intrabar",
            chandelier_lookback=CHANDELIER_LOOKBACK,
        )
    elif cta_stop_reenter:
        out = Path(OUTPUT_13_REGIME_CORR02_CTA_REENTER_DIR)
        cta_stop_block_same_dir = False
        study_id = "13_regime_corr02_cta_reenter"
        corr02_ref = Path(OUTPUT_13_REGIME_CORR02_DIR)
    else:
        out = Path(OUTPUT_13_REGIME_CORR02_DIR)
        cta_stop_block_same_dir = None
        study_id = "13_regime_corr02"
        corr02_ref = None
    base = Path(OUTPUT_13_DIR)
    if not (base / "equity_portfolio_l2.csv").is_file():
        raise SystemExit("还没有 output_13/ 的 13 标的未加结果，已停止。请先跑 run_13.py。")

    print("加载 13 标的日线、预设、信号…")
    books = clip_books(load_universe(TICKERS_13), SAMPLE_END)
    if "ASHR" in TICKERS_13 or "ASHR" in books:
        raise SystemExit("13 标的名单或账本里出现了 ASHR，已停止。")
    common = first_all_tradable(books, TICKERS_13)
    if pd.Timestamp(common) != EXPECTED_START:
        raise SystemExit(
            f"13 标的共同起点是 {pd.Timestamp(common).date()}，期望 {EXPECTED_START.date()}。已停止。"
        )
    print(f"共同起点 {pd.Timestamp(common).date()}。")

    regime_ref = Path(OUTPUT_13_REGIME_CORR02_DIR)
    reuse_regime = (cta_stop_reenter or chandelier_stop) and (regime_ref / "regime_daily.csv").is_file()
    if reuse_regime:
        label = "cta_stop_reenter" if cta_stop_reenter else "chandelier_stop"
        print(f"复用已交付 regime 快照：{regime_ref}（{label} 实验，跳过 gate 重算）…")
        regime = load_regime_snapshot(
            regime_ref, books, end=SAMPLE_END, corr_thresh=CORR_THRESH, tickers=TICKERS_13
        )
        check = regime["check"]
    else:
        print("计算冻结相关 regime（|corr|>0.2），并与 gate_z_grid_daily.csv 对照至 2026-11-13…")
        regime = build_regime(books, end=SAMPLE_END, corr_thresh=CORR_THRESH, tickers=TICKERS_13)
        check = regime["check"]
        print(
            f"  z_match={check.get('z_match')} maxabs={check.get('z_maxabs')} "
            f"signal_mismatches={check.get('signal_mismatches')}"
        )
        if not check.get("z_match") or int(check.get("signal_mismatches", -1)) != 0:
            _fail(f"与 gate_z_grid_daily.csv 对照失败：{check}")

    out.mkdir(parents=True, exist_ok=True)
    write_csv(regime["sources"], "regime_data_sources.csv", out)
    write_csv(regime["daily"].reset_index(), "regime_daily.csv", out)
    write_csv(regime["corrs"].reset_index().rename(columns={"index": "date"}), "corr_spy_60.csv", out)
    write_csv(confirm_counts(books, common, SAMPLE_END), "presets_and_confirms.csv", out)

    applied_info = applied_day_compare(regime, common, SAMPLE_END)
    print(
        f"主样本已生效 risk-off：联合日历 {applied_info['union_off']} / {applied_info['union_days']}，"
        f"四资产日历 {applied_info['four_off']} / {applied_info['four_days']}，"
        f"额外沿用日 {applied_info['extra_carry_days']}"
    )
    write_csv(pd.DataFrame(applied_info["extra_why"]), "applied_extra_union_days.csv", out)
    (out / "applied_day_counts.json").write_text(
        json.dumps({k: v for k, v in applied_info.items() if k != "extra_why"}, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    eps = regime["episodes_full"]
    if not eps.empty:
        eps_c = eps[(eps["end"] >= common) & (eps["start"] <= SAMPLE_END)].copy()
    else:
        eps_c = pd.DataFrame(columns=["start", "end", "days"])
    write_csv(eps_c, "regime_episodes.csv", out)
    print(f"主样本相关片段 {len(eps_c)} 段")

    print("开始跑 13 标的未加 + |corr|>0.2 regime 覆盖…")
    result = main(
        output_dir=out,
        net_scale=None,
        books=books,
        regime=regime,
        tickers=TICKERS_13,
        n_tickers=N_TICKERS_13,
        cta_stop_block_same_dir=cta_stop_block_same_dir,
        **stop_kw,
    )
    if int(result["port_l1"]["n_tickers"]) != N_TICKERS_13:
        _fail("simulate 未使用 n_tickers=13")

    notes = {}
    skip_regime_inv = bool(regime["check"].get("regime_snapshot"))
    if skip_regime_inv:
        print("  跳过 regime 不变量断言（复用已交付 regime 快照；本地日线缓存可能与交付跑法不一致）。")
    for layer, sim in ((1, result["port_l1"]), (2, result["port_l2"])):
        if not skip_regime_inv:
            notes[layer] = assert_regime_invariants(sim, regime, layer)
            print(f"  第{layer}层断言通过。无 bar 例外 {notes[layer]['n_no_bar_exceptions']} 条。")
        assert_cta_stop_lock_not_from_regime(sim)
    if notes:
        exc = pd.DataFrame(notes[1]["no_bar_exceptions"] + notes[2]["no_bar_exceptions"])
    else:
        exc = pd.DataFrame(columns=["date", "ticker", "layer", "corr", "forbidden"])
    write_csv(
        exc if not exc.empty else pd.DataFrame(columns=["date", "ticker", "layer", "corr", "forbidden"]),
        "regime_no_bar_exceptions.csv",
        out,
    )

    corr_overlays = ["regime_corr02"]
    if cta_stop_reenter:
        corr_overlays = ["regime_corr02", "cta_stop_reenter"]
    elif chandelier_stop:
        corr_overlays = ["regime_corr02", "chandelier_stop"]
    summary_rows = [
        pack_perf_row("第1层 未加", 1, "未加", base / "equity_portfolio_l1.csv", common, overlays=[]),
        pack_perf_row("第2层 未加", 2, "未加", base / "equity_portfolio_l2.csv", common, overlays=[]),
        pack_perf_row(
            "第1层 corr02",
            1,
            "corr>0.2",
            out / "equity_portfolio_l1.csv",
            common,
            overlays=corr_overlays,
            extra={"corr_thresh": CORR_THRESH},
        ),
        pack_perf_row(
            "第2层 corr02",
            2,
            "corr>0.2",
            out / "equity_portfolio_l2.csv",
            common,
            overlays=corr_overlays,
            extra={"corr_thresh": CORR_THRESH},
        ),
    ]
    if (cta_stop_reenter or chandelier_stop) and corr02_ref and (corr02_ref / "equity_portfolio_l2.csv").is_file():
        base_label = "第2层 corr02（锁定同向）" if cta_stop_reenter else "第2层 corr02（latest_fill 基线）"
        summary_rows.append(
            pack_perf_row(
                base_label,
                2,
                "corr>0.2 基线",
                corr02_ref / "equity_portfolio_l2.csv",
                common,
                overlays=["regime_corr02"],
                extra={
                    "corr_thresh": CORR_THRESH,
                    "cta_stop_block_same_dir": True,
                    "stop_mode": "latest_fill",
                    "stop_trigger": "close",
                },
            )
        )
    summary = pd.DataFrame(summary_rows)

    eq_u1 = load_equity_csv(base / "equity_portfolio_l1.csv")["equity"]
    eq_u2 = load_equity_csv(base / "equity_portfolio_l2.csv")["equity"]
    eq_c1 = load_equity_csv(out / "equity_portfolio_l1.csv")["equity"]
    eq_c2 = load_equity_csv(out / "equity_portfolio_l2.csv")["equity"]

    yearly = yearly_table(
        {
            "第1层 未加": eq_u1,
            "第2层 未加": eq_u2,
            "第1层 corr02": eq_c1,
            "第2层 corr02": eq_c2,
        },
        common,
    )
    write_csv(yearly, "comparison_yearly.csv", out)
    rank_y = yearly_rank_changes(yearly, "第2层 未加", "第2层 corr02", "第1层 未加")

    ev = pd.concat(
        [
            event_stats(result["port_l1"], common, SAMPLE_END, 1),
            event_stats(result["port_l2"], common, SAMPLE_END, 2),
        ],
        ignore_index=True,
    )
    write_csv(ev, "regime_event_counts.csv", out)
    totals = pd.concat(
        [
            ticker_day_event_counts(result["port_l1"], common, SAMPLE_END, 1),
            ticker_day_event_counts(result["port_l2"], common, SAMPLE_END, 2),
        ],
        ignore_index=True,
    )
    write_csv(totals, "regime_event_totals.csv", out)
    bands = corr_band_stats(regime, common, SAMPLE_END, TICKERS_13, CORR_THRESH)
    write_csv(bands, "corr_band_on_riskoff.csv", out)
    print("新三名在已生效 risk-off 日的 60 日相关分档：")
    print(bands[bands["ticker"].isin(NEW_NAMES)].to_string(index=False))

    mech = write_mechanism_reports(
        out,
        equity_l2_path=out / "equity_portfolio_l2.csv",
        equity_baseline_l2=base / "equity_portfolio_l2.csv",
        regime_daily_path=out / "regime_daily.csv",
        trades_closed_path=out / "trades_closed_l2.csv",
        common=common,
        study_label="第2层 corr02",
        file_tag="corr02_l2",
    )
    write_mechanism_reports(
        out,
        equity_l2_path=base / "equity_portfolio_l2.csv",
        equity_baseline_l2=None,
        regime_daily_path=out / "regime_daily.csv",
        trades_closed_path=base / "trades_closed_l2.csv",
        common=common,
        study_label="第2层 未加",
        file_tag="uncapped_l2",
    )

    start_s = pd.Timestamp(common).date().isoformat()
    manifest = build_manifest(
        universe="tickers_13",
        n_sleeves=N_TICKERS_13,
        common_start=common,
        baseline_ref=str(base.resolve()),
        sample_end=SAMPLE_END,
        study_id=study_id,
        variants=[
            {"label": r["组合"], "layer": int(r["层级"]), "overlays": r.get("overlays", []), "方法": r["方法"]}
            for r in summary_rows
        ],
        extra={
            "corr_thresh": CORR_THRESH,
            "cta_stop_block_same_dir": (
                False
                if cta_stop_reenter
                else (CTA_STOP_BLOCK_SAME_DIR if cta_stop_block_same_dir is None else bool(cta_stop_block_same_dir))
            ),
            "corr02_baseline_ref": str(corr02_ref.resolve()) if corr02_ref is not None else None,
            "stop_mode": stop_kw.get("stop_mode", STOP_MODE),
            "stop_trigger": stop_kw.get("stop_trigger", STOP_TRIGGER),
            "chandelier_lookback": stop_kw.get("chandelier_lookback", CHANDELIER_LOOKBACK),
            "applied": applied_info,
            "gate_check": {k: (float(v) if isinstance(v, (np.floating,)) else v) for k, v in check.items() if k != "detail"},
        },
    )
    extra_sections = [
        ("## regime 事件合计（主样本）", totals.to_string(index=False) if not totals.empty else "（无）"),
        (
            "## 新三名 60 日相关分档（已生效 risk-off 日）",
            bands[bands["ticker"].isin(NEW_NAMES)].to_string(index=False),
        ),
        (
            "## 机制：risk-off 日盈亏（corr02 L2，见 mechanism_risk_off_pnl_corr02_l2.csv）",
            mech["risk_off"].to_string(index=False),
        ),
        (
            "## 机制：L2 corr02 vs 未加（risk-off / risk-on 盈亏差）",
            mech["delta"].to_string(index=False) if mech.get("delta") is not None else "（无基线）",
        ),
        (
            "## 分年：第2层 corr02 vs 未加（相对第1层未加排序是否变化）",
            rank_y.to_string(index=False) if not rank_y.empty else "（无）",
        ),
    ]
    finalize_study(
        out,
        manifest,
        summary,
        title=(
            "# 13 标的 corr02：CTA 止损后再进"
            if cta_stop_reenter
            else (
                "# 13 标的 corr02：吊灯止损"
                if chandelier_stop
                else "# 13 标的未加 vs |corr|>0.2 对照"
            )
        ),
        intro_lines=[
            f"- 共同起点：{start_s}（全部 13 个可交易的第一天）。样本结束 {SAMPLE_END.date()}。",
            "- 本对照只用 13 标的、同一共同样本。不可与 11 标的 2008-01-07 样本或 14 标的样本比净值或年化。",
            *(
                [
                    "- 本目录第二层 corr02 使用 `cta_stop_block_same_dir=False`（止损后次日可同向 CTA开仓）。",
                    f"- 锁定同向基线：`{corr02_ref}`（comparison 表内「第2层 corr02（锁定同向）」）。",
                ]
                if cta_stop_reenter
                else []
            ),
            *(
                [
                    f"- 本目录第二层 corr02 使用吊灯止损（lookback={CHANDELIER_LOOKBACK}，2×N，日内刺破触发）。",
                    f"- latest_fill 基线：`{corr02_ref}`。",
                    "- 对照口径：吊灯锚定 + intrabar 相对 baseline 的 latest_fill + 收盘。",
                ]
                if chandelier_stop
                else []
            ),
            f"- 已生效 risk-off：联合日历 {applied_info['union_off']} / {applied_info['union_days']} 日；"
            f"四资产日历 {applied_info['four_off']} / {applied_info['four_days']} 日；"
            f"额外沿用日 {applied_info['extra_carry_days']}。",
            f"- 与 gate 对照至 2026-11-13：z_match={check.get('z_match')}，"
            f"maxabs={check.get('z_maxabs')}，信号不一致 {check.get('signal_mismatches')} 日。",
            f"- 对照清单：`comparison_manifest.json`。",
        ],
        extra_sections=extra_sections,
        provenance_info=provenance(out, universe="tickers_13", tickers=list(TICKERS_13)),
        yearly_rank=rank_y,
    )

    # charts: 13 标的未加 vs corr02 only
    nav_u1 = nav_from_equity(eq_u1, common)
    nav_u2 = nav_from_equity(eq_u2, common)
    nav_c1 = nav_from_equity(eq_c1, common)
    nav_c2 = nav_from_equity(eq_c2, common)
    plot_nav_overlay(
        out / "nav_l1_l2_uncapped_vs_corr02.png",
        f"13 标的组合净值：未加 vs |corr|>0.2（共同起点 {start_s} 净值=1）",
        [
            ("第1层 未加", nav_u1, "-"),
            ("第1层 |corr|>0.2", nav_c1, "--"),
            ("第2层 未加", nav_u2, "-"),
            ("第2层 |corr|>0.2", nav_c2, "--"),
        ],
        start_s,
    )
    pos_u2 = position_from_shares(
        pd.read_csv(base / "position_portfolio_l2.csv", parse_dates=["date"]),
        load_equity_csv(base / "equity_portfolio_l2.csv").reset_index(),
        common,
    )
    pos_c2 = position_from_shares(
        result["port_l2"]["position"],
        result["port_l2"]["equity"],
        common,
    )
    plot_portfolio_with_position(
        out / "nav_and_exposure_l2_uncapped.png",
        f"13 标的第2层未加净值（起点 {start_s}）",
        [("第2层 未加", nav_u2, "-")],
        start_s,
        pos_u2,
        "第2层未加 总仓位/净仓位占权益（虚线 ±100% 仅示意，本路径不缩小）",
        cap_level=1.0,
    )
    plot_portfolio_with_position(
        out / "nav_and_exposure_l2_corr02.png",
        f"13 标的第2层 |corr|>0.2 净值（起点 {start_s}）",
        [("第2层 |corr|>0.2", nav_c2, "-")],
        start_s,
        pos_c2,
        "第2层 |corr|>0.2 总仓位/净仓位占权益（虚线 ±100% 仅示意，本路径不缩小）",
        cap_level=1.0,
    )

    if with_benchmark:
        from enrich_benchmark import enrich_output_dir

        print("叠加 SPY buy-and-hold 与 rolling Sharpe…")
        enrich_output_dir(out, refresh_main_charts=False)
        update_manifest_benchmark(out, enriched=True, rolling_window=ROLLING_SHARPE_WINDOW)
    print((out / "comparison.md").read_text(encoding="utf-8"))
    print("\n对照：python study_compare.py | python chandelier_eval.py")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="13 标的未加 + regime corr02 对照")
    parser.add_argument(
        "--with-benchmark",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="写 rolling Sharpe / SPY（默认开启）",
    )
    parser.add_argument(
        "--cta-stop-reenter",
        action="store_true",
        help=f"写到 {OUTPUT_13_REGIME_CORR02_CTA_REENTER_DIR.name}/，cta_stop_block_same_dir=False",
    )
    parser.add_argument(
        "--chandelier-stop",
        action="store_true",
        help=f"写到 {OUTPUT_13_REGIME_CORR02_CHANDELIER_DIR.name}/，吊灯+intrabar",
    )
    args = parser.parse_args()
    main_13_corr02(
        with_benchmark=args.with_benchmark,
        cta_stop_reenter=args.cta_stop_reenter,
        chandelier_stop=args.chandelier_stop,
    )
