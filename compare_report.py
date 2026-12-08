"""研究对照：统一 manifest、Markdown 摘要、分年排序变化。"""
from __future__ import annotations

import hashlib
import json
import subprocess
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from parameters import ROOT, SAMPLE_END

UNTIL_2024 = pd.Timestamp("2024-12-31")


def load_equity_csv(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, parse_dates=["date"]).set_index("date").sort_index()


def perf_until(equity: pd.Series, start, end) -> dict:
    from report import performance

    s = equity.sort_index()
    s = s.loc[(s.index >= pd.Timestamp(start)) & (s.index <= pd.Timestamp(end))]
    if s.empty:
        return performance(s, s)
    nav = s / float(s.iloc[0])
    ret = equity.sort_index().pct_change()
    return performance(nav, ret, float(s.iloc[-1]))


def equity_perf_from_csv(path: Path, start, end=SAMPLE_END) -> dict:
    eq = load_equity_csv(path)
    s = eq["equity"].sort_index()
    s = s.loc[(s.index >= pd.Timestamp(start)) & (s.index <= pd.Timestamp(end))]
    nav = s / float(s.iloc[0])
    ret = s.pct_change()
    from report import performance

    perf = performance(nav, ret, float(s.iloc[-1]))
    perf["共同起点权益"] = float(s.iloc[0])
    thru = perf_until(eq["equity"], start, UNTIL_2024)
    perf["截至2024-12-31年化收益"] = thru["年化收益"]
    perf["截至2024-12-31净值"] = thru["期末净值"]
    perf["起始"] = perf.get("起始") or pd.Timestamp(s.index[0]).date().isoformat()
    perf["结束"] = perf.get("结束") or pd.Timestamp(s.index[-1]).date().isoformat()
    return perf


def pack_perf_row(
    label: str,
    layer: int,
    method: str,
    equity_path: Path,
    start,
    overlays: list[str] | None = None,
    extra: dict | None = None,
) -> dict:
    p = equity_perf_from_csv(equity_path, start)
    row = {
        "组合": label,
        "层级": layer,
        "方法": method,
        "overlays": overlays or [],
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
        "equity_path": str(equity_path),
    }
    if extra:
        row.update(extra)
    return row


def yearly_table(series: dict[str, pd.Series], start, end=SAMPLE_END) -> pd.DataFrame:
    from report import yearly_returns

    parts = []
    for name, eq in series.items():
        y = yearly_returns(eq, start)
        y.insert(0, "组合", name)
        parts.append(y)
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()


def yearly_rank_changes(
    yearly: pd.DataFrame,
    a_col: str,
    b_col: str,
    ref_col: str | None = None,
) -> pd.DataFrame:
    """比较两列年度收益相对第三列（或彼此）的排序是否变化。"""
    wide = yearly.pivot_table(index="年", columns="组合", values="收益率", aggfunc="first")
    if a_col not in wide.columns or b_col not in wide.columns:
        return pd.DataFrame()
    ref = ref_col if ref_col and ref_col in wide.columns else None

    def rank_pair(l1, l2):
        if not (np.isfinite(l1) and np.isfinite(l2)):
            return ""
        if l2 > l1:
            return "B>A"
        if l2 < l1:
            return "B<A"
        return "B=A"

    rows = []
    for year, r in wide.iterrows():
        u, c = r.get(a_col), r.get(b_col)
        row = {"年": int(year), a_col: u, b_col: c}
        if ref is not None:
            l1 = r.get(ref)
            row["参考列"] = ref
            row["未加排序_Bvs参考"] = rank_pair(l1, c)
            row["排序相对参考是否变"] = rank_pair(l1, u) != rank_pair(l1, c)
        row["B相对A"] = rank_pair(u, c)
        if np.isfinite(u) and np.isfinite(c) and (np.sign(u) != np.sign(c)) and not (u == 0 and c == 0):
            row["符号是否变化"] = True
        else:
            row["符号是否变化"] = bool(np.isfinite(u) and np.isfinite(c) and np.sign(u) != np.sign(c))
        rows.append(row)
    return pd.DataFrame(rows)


def _file_digest(path: Path) -> str | None:
    if not path.is_file():
        return None
    h = hashlib.sha256()
    h.update(path.read_bytes())
    return h.hexdigest()[:16]


def provenance(out_dir: Path, *, universe: str, tickers: list[str] | None = None) -> dict:
    git_hash = None
    try:
        r = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=ROOT,
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        if r.returncode == 0:
            git_hash = r.stdout.strip()
    except (OSError, subprocess.SubprocessError):
        pass
    meta = out_dir / "cache_meta.csv"
    cache_digest = _file_digest(meta)
    cache_rows = 0
    if meta.is_file():
        try:
            cache_rows = len(pd.read_csv(meta))
        except Exception:
            cache_rows = -1
    reg_cache = ROOT / "cache_regime"
    reg_files = []
    if reg_cache.is_dir():
        for p in sorted(reg_cache.glob("*"))[:20]:
            if p.is_file():
                reg_files.append({"name": p.name, "sha256_16": _file_digest(p)})
    return {
        "git_head": git_hash,
        "cache_meta_sha256_16": cache_digest,
        "cache_meta_rows": cache_rows,
        "tickers": tickers,
        "universe": universe,
        "regime_cache_files_sample": reg_files,
    }


def build_manifest(
    *,
    universe: str,
    n_sleeves: int,
    common_start,
    baseline_ref: str | Path,
    variants: list[dict],
    sample_end=SAMPLE_END,
    study_id: str = "",
    extra: dict | None = None,
) -> dict:
    cs = pd.Timestamp(common_start).date().isoformat()
    se = pd.Timestamp(sample_end).date().isoformat()
    return {
        "schema_version": 1,
        "study_id": study_id,
        "universe": universe,
        "n_sleeves": int(n_sleeves),
        "common_start": cs,
        "sample_end": se,
        "baseline_ref": str(baseline_ref),
        "variants": variants,
        "extra": extra or {},
    }


def write_manifest(out_dir: Path, manifest: dict, provenance_info: dict | None = None) -> Path:
    out_dir = Path(out_dir)
    if provenance_info:
        manifest = dict(manifest)
        manifest["provenance"] = provenance_info
    path = out_dir / "comparison_manifest.json"
    path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2, default=str) + "\n", encoding="utf-8")
    return path


def update_manifest_benchmark(out_dir: Path, *, enriched: bool, rolling_window: int) -> None:
    path = Path(out_dir) / "comparison_manifest.json"
    if not path.is_file():
        return
    data = json.loads(path.read_text(encoding="utf-8"))
    data["benchmark"] = {
        "enriched": enriched,
        "spy_buy_hold": enriched,
        "rolling_sharpe_window": rolling_window,
        "rolling_sharpe_csv": "rolling_sharpe_360d_common.csv",
    }
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, default=str) + "\n", encoding="utf-8")


def fmt_perf_row(row: dict) -> str:
    return (
        f"CAGR {row['年化收益']*100:.2f}%，波动 {row['年化波动']*100:.2f}%，"
        f"夏普 {row['夏普']:.2f}，MDD {row['最大回撤']*100:.2f}%，"
        f"净值 {row['期末净值']:.4f}，起点权益 {row['共同起点权益']:,.2f}，"
        f"期末权益 {row['期末权益']:,.2f}，"
        f"至2024-12-31 CAGR {row['截至2024-12-31年化收益']*100:.2f}% / "
        f"净值 {row['截至2024-12-31净值']:.4f}"
    )


def write_comparison_markdown(
    out_dir: Path,
    *,
    title: str,
    intro_lines: list[str],
    summary_rows: list[dict],
    extra_sections: list[tuple[str, str]] | None = None,
) -> Path:
    lines = [title, ""]
    lines.extend(intro_lines)
    lines.append("")
    lines.append("## 主样本绩效（从权益 CSV 重算）")
    for row in summary_rows:
        lines.append(f"- {row['组合']}：{fmt_perf_row(row)}")
    if extra_sections:
        for heading, body in extra_sections:
            lines.append("")
            lines.append(heading)
            lines.append(body)
    path = Path(out_dir) / "comparison.md"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def finalize_study(
    out_dir: Path,
    manifest: dict,
    summary_df: pd.DataFrame,
    *,
    title: str,
    intro_lines: list[str],
    extra_sections: list[tuple[str, str]] | None = None,
    provenance_info: dict | None = None,
    yearly_rank: pd.DataFrame | None = None,
) -> None:
    out_dir = Path(out_dir)
    write_manifest(out_dir, manifest, provenance_info)
    summary_df.to_csv(out_dir / "comparison_summary.csv", index=False)
    rows = summary_df.to_dict(orient="records")
    write_comparison_markdown(
        out_dir,
        title=title,
        intro_lines=intro_lines,
        summary_rows=rows,
        extra_sections=extra_sections,
    )
    if yearly_rank is not None and not yearly_rank.empty:
        yearly_rank.to_csv(out_dir / "comparison_yearly_rank.csv", index=False)