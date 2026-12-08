"""多目录研究对照：生成单一对照包（默认 reports/research_13/），只读各 output_*。"""
from __future__ import annotations

import argparse
import json
import sys
import warnings
from datetime import datetime, timezone
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from compare_report import load_equity_csv, pack_perf_row
from mechanism_decomp import closed_pnl_by_reason
from parameters import (
    OUTPUT_13_DIR,
    OUTPUT_13_REGIME_CORR02_CTA_REENTER_DIR,
    OUTPUT_13_REGIME_CORR02_DIR,
    ROOT as PROJECT_ROOT,
    SAMPLE_END,
)
from report import nav_from_equity, plot_nav_overlay

COMMON_START = pd.Timestamp("2017-12-01")
DEFAULT_OUT = PROJECT_ROOT / "reports" / "research_13"

DEFAULT_ARMS: list[tuple[Path, str, str, list[str]]] = [
    (OUTPUT_13_DIR, "L2_未加", "未加", []),
    (OUTPUT_13_REGIME_CORR02_DIR, "L2_corr02", "corr>0.2", ["regime_corr02"]),
    (
        OUTPUT_13_REGIME_CORR02_CTA_REENTER_DIR,
        "L2_corr02_cta_reenter",
        "corr>0.2 + cta_stop_reenter",
        ["regime_corr02", "cta_stop_reenter"],
    ),
]

BUCKET_CSV_CANDIDATES = (
    "mechanism_closed_pnl_buckets_corr02_l2.csv",
    "mechanism_closed_pnl_buckets_uncapped_l2.csv",
)


def _read_manifest(study_dir: Path) -> dict | None:
    path = study_dir / "comparison_manifest.json"
    if not path.is_file():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return None


def _manifest_label(manifest: dict | None, layer: int = 2) -> str | None:
    if not manifest:
        return None
    for v in manifest.get("variants") or []:
        if int(v.get("layer", 0)) != layer:
            continue
        overlays = list(v.get("overlays") or [])
        if "regime_corr02" in overlays or (layer == 2 and not overlays):
            return str(v.get("label") or "")
    return None


def _resolve_arm(
    study_dir: Path,
    default_label: str,
    method: str,
    overlays: list[str],
) -> dict | None:
    study_dir = Path(study_dir).resolve()
    eq_l2 = study_dir / "equity_portfolio_l2.csv"
    if not eq_l2.is_file():
        warnings.warn(f"跳过 {study_dir.name}：缺少 equity_portfolio_l2.csv")
        return None
    manifest = _read_manifest(study_dir)
    label = _manifest_label(manifest, layer=2) or default_label
    if study_dir == OUTPUT_13_DIR.resolve():
        label = default_label
    row = pack_perf_row(label, 2, method, eq_l2, COMMON_START, overlays=overlays)
    row["arm_label"] = default_label
    row["study_dir"] = str(study_dir)
    row["study_id"] = (manifest or {}).get("study_id")
    extra = (manifest or {}).get("extra") or {}
    if "cta_stop_block_same_dir" in extra:
        row["cta_stop_block_same_dir"] = extra["cta_stop_block_same_dir"]
    return row


def _load_buckets(study_dir: Path, arm_label: str) -> pd.DataFrame:
    study_dir = Path(study_dir)
    for name in BUCKET_CSV_CANDIDATES:
        path = study_dir / name
        if path.is_file():
            df = pd.read_csv(path)
            if "bucket" in df.columns and "累计美元盈亏" in df.columns:
                out = df[["bucket", "累计美元盈亏", "笔数"]].copy()
                out["arm"] = arm_label
                return out
    closed = study_dir / "trades_closed_l2.csv"
    if closed.is_file():
        _, by_bucket = closed_pnl_by_reason(closed, COMMON_START, SAMPLE_END, layer=2)
        if not by_bucket.empty:
            by_bucket = by_bucket.rename(columns={"累计美元盈亏": "累计美元盈亏"})
            by_bucket["arm"] = arm_label
            return by_bucket[["bucket", "累计美元盈亏", "笔数", "arm"]]
    warnings.warn(f"{study_dir.name}：无 mechanism bucket CSV 且无法从 trades_closed_l2 聚合")
    return pd.DataFrame(columns=["bucket", "累计美元盈亏", "笔数", "arm"])


def _reason_counts(study_dir: Path, arm_label: str) -> dict:
    study_dir = Path(study_dir)
    closed = study_dir / "trades_closed_l2.csv"
    opened = study_dir / "trades_opened_l2.csv"
    keys = ["CTA止损", "CTA开仓", "CTA换向开仓", "CTA方向变化", "背离持有期止损", "背离到期", "背离覆盖"]
    row: dict = {"arm": arm_label, "study_dir": str(study_dir)}
    if closed.is_file():
        df = pd.read_csv(closed, parse_dates=["date"])
        df = df[(df["date"] >= COMMON_START) & (df["date"] <= SAMPLE_END)]
        if "layer" in df.columns:
            df = df[df["layer"] == 2]
        for k in keys:
            row[f"closed_{k}"] = int((df["reason"] == k).sum()) if "reason" in df.columns else 0
    if opened.is_file():
        op = pd.read_csv(opened, parse_dates=["date"])
        op = op[(op["date"] >= COMMON_START) & (op["date"] <= SAMPLE_END)]
        if "layer" in op.columns:
            op = op[op["layer"] == 2]
        for k in ("CTA开仓", "CTA换向开仓", "背离开仓", "加仓"):
            row[f"opened_{k}"] = int((op["reason"] == k).sum()) if "reason" in op.columns else 0
    return row


def plot_bucket_compare(by_arm: dict[str, pd.DataFrame], path: Path, title: str) -> None:
    frames = []
    for arm, df in by_arm.items():
        if df is None or df.empty:
            continue
        frames.append(df)
    if not frames:
        return
    all_b = pd.concat(frames, ignore_index=True)
    buckets = list(dict.fromkeys(all_b["bucket"].tolist()))
    arms = list(by_arm.keys())
    x = np.arange(len(buckets))
    width = 0.8 / max(len(arms), 1)
    fig, ax = plt.subplots(figsize=(9, 4.5))
    for i, arm in enumerate(arms):
        sub = by_arm[arm]
        if sub.empty:
            continue
        lookup = sub.set_index("bucket")["累计美元盈亏"].to_dict()
        vals = [float(lookup.get(b, 0.0)) for b in buckets]
        offset = (i - (len(arms) - 1) / 2) * width
        ax.bar(x + offset, vals, width=width * 0.95, label=arm)
    ax.axhline(0, color="#333", lw=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(buckets, rotation=20, ha="right")
    ax.set_ylabel("累计美元盈亏")
    ax.set_title(title)
    ax.legend(frameon=False, fontsize=8)
    ax.grid(True, axis="y", alpha=0.3)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=120)
    plt.close(fig)


def _rel_link(from_dir: Path, target: Path) -> str:
    try:
        return Path(target).resolve().relative_to(Path(from_dir).resolve()).as_posix()
    except ValueError:
        return str(target)


def write_index_md(
    out_dir: Path,
    summary: pd.DataFrame,
    sources: dict,
    missing: list[str],
) -> None:
    lines = [
        "# 13 标的研究对照包",
        "",
        f"生成于 {sources.get('generated_at', '')}。共同样本 **{COMMON_START.date().isoformat()}** 起。",
        "",
        "## 阅读顺序（建议只看本目录）",
        "",
        "1. **[variants_summary.csv](variants_summary.csv)** — 各臂 L2 绩效一行对比。",
        "2. **[nav_l2_overlay.png](nav_l2_overlay.png)** — L2 净值叠加（主样本起点重设为 1）。",
        "3. **[mechanism_buckets_l2.png](mechanism_buckets_l2.png)** — 平仓 reason **bucket** 累计盈亏并排。",
        "4. **[trades_reason_counts.csv](trades_reason_counts.csv)** — 止损/开仓等 reason 笔数（看换手）。",
        "",
        "深度细节仍在各 `output_*` 目录（约 50+ 文件）；从下面链接进入各目录的 `comparison.md`。",
        "",
        "## 各臂摘要",
        "",
    ]
    for _, r in summary.iterrows():
        arm = r.get("arm_label", r.get("组合"))
        lines.append(
            f"- **{arm}**：CAGR {r['年化收益']*100:.2f}%，夏普 {r['夏普']:.2f}，"
            f"MDD {r['最大回撤']*100:.2f}%，期末净值 {r['期末净值']:.4f}。"
        )
    if missing:
        lines.append("")
        lines.append("## 未纳入的臂")
        for m in missing:
            lines.append(f"- {m}")
    lines.append("")
    lines.append("## 各 output 目录（详细报告）")
    lines.append("")
    for entry in sources.get("arms", []):
        sd = Path(entry["study_dir"])
        cmp_md = sd / "comparison.md"
        if cmp_md.is_file():
            link = _rel_link(out_dir, cmp_md)
            lines.append(f"- [{entry['arm_label']}]({link}) — `{sd.name}/comparison.md`")
        else:
            sum_md = sd / "summary.md"
            if sum_md.is_file():
                link = _rel_link(out_dir, sum_md)
                lines.append(f"- [{entry['arm_label']}]({link}) — `{sd.name}/summary.md`（无 comparison.md）")
    lines.append("")
    (out_dir / "index.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def build_research_bundle(
    arms: list[tuple[Path, str, str, list[str]]],
    out_dir: Path,
) -> None:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    missing: list[str] = []
    summary_rows: list[dict] = []
    nav_series: list[tuple[str, pd.Series, str]] = []
    styles = ["-", "--", "-."]
    by_arm_buckets: dict[str, pd.DataFrame] = {}
    reason_rows: list[dict] = []
    source_arms: list[dict] = []

    for i, (study_dir, default_label, method, overlays) in enumerate(arms):
        study_dir = Path(study_dir)
        if not study_dir.is_dir():
            missing.append(f"{default_label}（目录不存在：{study_dir}）")
            continue
        row = _resolve_arm(study_dir, default_label, method, overlays)
        if row is None:
            missing.append(f"{default_label}（无 L2 权益 CSV）")
            continue
        summary_rows.append(row)
        eq = load_equity_csv(Path(row["equity_path"]))["equity"]
        nav = nav_from_equity(eq, COMMON_START)
        style = styles[i % len(styles)]
        display = str(row.get("组合", default_label))
        nav_series.append((display, nav, style))
        by_arm_buckets[default_label] = _load_buckets(study_dir, default_label)
        reason_rows.append(_reason_counts(study_dir, default_label))
        source_arms.append(
            {
                "arm_label": default_label,
                "study_dir": str(study_dir.resolve()),
                "study_id": row.get("study_id"),
                "manifest_label": row.get("组合"),
                "cta_stop_block_same_dir": row.get("cta_stop_block_same_dir"),
            }
        )

    if not summary_rows:
        raise SystemExit("没有可用的研究臂（至少需要一个含 equity_portfolio_l2.csv 的目录）。")

    summary = pd.DataFrame(summary_rows)
    summary.to_csv(out_dir / "variants_summary.csv", index=False)

    start_s = COMMON_START.date().isoformat()
    plot_nav_overlay(
        out_dir / "nav_l2_overlay.png",
        f"13 标的 L2 净值叠加（主样本 {start_s} 起）",
        nav_series,
        f"起点 {start_s}，净值=1",
    )
  # CSV for overlay
    nav_frames = []
    for name, nav, _ in nav_series:
        if nav is not None and not nav.empty:
            nav_frames.append(nav.rename(name))
    if nav_frames:
        pd.concat(nav_frames, axis=1, sort=True).to_csv(out_dir / "nav_l2_overlay.csv")

    bucket_parts = [df for df in by_arm_buckets.values() if not df.empty]
    if bucket_parts:
        bucket_all = pd.concat(bucket_parts, ignore_index=True)
        bucket_all.to_csv(out_dir / "mechanism_buckets_l2.csv", index=False)
        plot_bucket_compare(
            by_arm_buckets,
            out_dir / "mechanism_buckets_l2.png",
            f"主样本 L2：closed PnL by bucket（{start_s} 起）",
        )

    if reason_rows:
        pd.DataFrame(reason_rows).to_csv(out_dir / "trades_reason_counts.csv", index=False)

    sources = {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "common_start": start_s,
        "sample_end": pd.Timestamp(SAMPLE_END).date().isoformat(),
        "output_bundle": str(out_dir.resolve()),
        "arms": source_arms,
        "missing": missing,
    }
    (out_dir / "sources.json").write_text(
        json.dumps(sources, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    write_index_md(out_dir, summary, sources, missing)
    print(f"对照包已写入 {out_dir.resolve()}")
    print(f"  打开 {out_dir / 'index.md'}")


def _parse_arm(s: str) -> tuple[Path, str, str, list[str]]:
    """DIR:LABEL 或 DIR:LABEL:method:overlay1,overlay2"""
    parts = s.split(":")
    if len(parts) < 2:
        raise argparse.ArgumentTypeError(f"--arm 须为 DIR:LABEL（可选 :方法:overlays）: {s}")
    d = Path(parts[0])
    if not d.is_absolute():
        d = ROOT / d
    label = parts[1]
    method = parts[2] if len(parts) > 2 else label
    overlays = parts[3].split(",") if len(parts) > 3 and parts[3] else []
    return (d, label, method, [o for o in overlays if o])


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="13 标的研究向多目录对照包（只读 output）")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT, help=f"输出目录（默认 {DEFAULT_OUT}）")
    parser.add_argument(
        "--arm",
        action="append",
        default=None,
        help="覆盖默认臂：DIR:LABEL[:方法:overlay1,overlay2]",
    )
    args = parser.parse_args(argv)
    if args.arm:
        arms = [_parse_arm(a) for a in args.arm]
    else:
        arms = DEFAULT_ARMS
    build_research_bundle(arms, args.out)


if __name__ == "__main__":
    main()