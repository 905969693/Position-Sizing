"""从已有 output 目录重算对照 manifest、机制分解与 benchmark（不重跑 engine）。"""
from __future__ import annotations

import json
import sys
from pathlib import Path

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
    N_TICKERS_13,
    OUTPUT_13_DIR,
    OUTPUT_13_REGIME_CORR02_DIR,
    ROLLING_SHARPE_WINDOW,
    SAMPLE_END,
    TICKERS_13,
)
from compare_report import load_equity_csv


def _write_csv(df: pd.DataFrame, name: str, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_dir / name, index=False)


def refresh_13_corr02(*, with_benchmark: bool = True) -> None:
    out = Path(OUTPUT_13_REGIME_CORR02_DIR)
    base = Path(OUTPUT_13_DIR)
    common = pd.Timestamp("2017-12-01")
    applied_info = {}
    ap = out / "applied_day_counts.json"
    if ap.is_file():
        applied_info = json.loads(ap.read_text(encoding="utf-8"))
    check = {}
    snap = out / "comparison_snapshot.json"
    if snap.is_file():
        check = json.loads(snap.read_text(encoding="utf-8")).get("check", {})

    summary_rows = [
        pack_perf_row("第1层 未加", 1, "未加", base / "equity_portfolio_l1.csv", common, overlays=[]),
        pack_perf_row("第2层 未加", 2, "未加", base / "equity_portfolio_l2.csv", common, overlays=[]),
        pack_perf_row(
            "第1层 corr02", 1, "corr>0.2", out / "equity_portfolio_l1.csv", common,
            overlays=["regime_corr02"], extra={"corr_thresh": 0.2},
        ),
        pack_perf_row(
            "第2层 corr02", 2, "corr>0.2", out / "equity_portfolio_l2.csv", common,
            overlays=["regime_corr02"], extra={"corr_thresh": 0.2},
        ),
    ]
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
    _write_csv(yearly, "comparison_yearly.csv", out)
    rank_y = yearly_rank_changes(yearly, "第2层 未加", "第2层 corr02", "第1层 未加")

    if (out / "regime_daily.csv").is_file() and (out / "trades_closed_l2.csv").is_file():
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
    else:
        mech = {"risk_off": pd.DataFrame(), "delta": None}

    start_s = common.date().isoformat()
    manifest = build_manifest(
        universe="tickers_13",
        n_sleeves=N_TICKERS_13,
        common_start=common,
        baseline_ref=str(base.resolve()),
        sample_end=SAMPLE_END,
        study_id="13_regime_corr02",
        variants=[
            {"label": r["组合"], "layer": int(r["层级"]), "overlays": r.get("overlays", []), "方法": r["方法"]}
            for r in summary_rows
        ],
        extra={"corr_thresh": 0.2, "applied": applied_info, "gate_check": check},
    )
    bands = pd.read_csv(out / "corr_band_on_riskoff.csv") if (out / "corr_band_on_riskoff.csv").is_file() else pd.DataFrame()
    totals = pd.read_csv(out / "regime_event_totals.csv") if (out / "regime_event_totals.csv").is_file() else pd.DataFrame()
    extra_sections = [
        ("## regime 事件合计（主样本）", totals.to_string(index=False) if not totals.empty else "（无）"),
    ]
    if not bands.empty and "ticker" in bands.columns:
        extra_sections.append(
            (
                "## 新三名 60 日相关分档（已生效 risk-off 日）",
                bands[bands["ticker"].isin(("TLT", "EWJ"))].to_string(index=False),
            )
        )
    if not mech["risk_off"].empty:
        extra_sections.append(
            ("## 机制：risk-off 日盈亏（corr02 L2）", mech["risk_off"].to_string(index=False)),
        )
    if mech.get("delta") is not None and not mech["delta"].empty:
        extra_sections.append(
            ("## 机制：L2 corr02 vs 未加（盈亏差）", mech["delta"].to_string(index=False)),
        )
    extra_sections.append(
        ("## 分年：第2层 corr02 vs 未加", rank_y.to_string(index=False) if not rank_y.empty else "（无）"),
    )
    finalize_study(
        out,
        manifest,
        summary,
        title="# 13 标的未加 vs |corr|>0.2 对照",
        intro_lines=[
            f"- 共同起点：{start_s}。样本结束 {SAMPLE_END.date()}。",
            "- 本对照只用 13 标的。不可与 11 标的 2008 样本比净值。",
            f"- 对照清单：`comparison_manifest.json`（refresh_study_reports 生成）。",
        ],
        extra_sections=extra_sections,
        provenance_info=provenance(out, universe="tickers_13", tickers=list(TICKERS_13)),
        yearly_rank=rank_y,
    )
    if with_benchmark:
        from enrich_benchmark import enrich_output_dir

        enrich_output_dir(out, refresh_main_charts=False)
        update_manifest_benchmark(out, enriched=True, rolling_window=ROLLING_SHARPE_WINDOW)
    print(f"已刷新 {out}")


if __name__ == "__main__":
    refresh_13_corr02(with_benchmark="--no-benchmark" not in sys.argv)