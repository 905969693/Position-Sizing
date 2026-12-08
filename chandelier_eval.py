"""吊灯止损实验相对已交付 baseline 的增益报告（只读 CSV）。"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from compare_report import equity_perf_from_csv, load_equity_csv
from mechanism_decomp import closed_pnl_by_reason
from parameters import (
    OUTPUT_13_CHANDELIER_DIR,
    OUTPUT_13_DIR,
    OUTPUT_13_REGIME_CORR02_CHANDELIER_DIR,
    OUTPUT_13_REGIME_CORR02_DIR,
    SAMPLE_END,
)
from study_compare import build_research_bundle

COMMON_START = pd.Timestamp("2017-12-01")
REPORT_PATH = ROOT / "reports" / "chandelier_gain.md"
AB_OUT = ROOT / "reports" / "chandelier_ab"

PAIRS = [
    (
        "未加 L2",
        OUTPUT_13_DIR,
        OUTPUT_13_CHANDELIER_DIR,
    ),
    (
        "corr02 L2",
        OUTPUT_13_REGIME_CORR02_DIR,
        OUTPUT_13_REGIME_CORR02_CHANDELIER_DIR,
    ),
]


def _perf_row(path: Path) -> dict:
    p = equity_perf_from_csv(path, COMMON_START)
    return {
        "年化收益": p["年化收益"],
        "夏普": p["夏普"],
        "最大回撤": p["最大回撤"],
        "期末净值": p["期末净值"],
        "期末权益": p["期末权益"],
    }


def _reason_counts(study_dir: Path) -> dict:
    closed = study_dir / "trades_closed_l2.csv"
    if not closed.is_file():
        return {}
    df = pd.read_csv(closed, parse_dates=["date"])
    df = df[(df["date"] >= COMMON_START) & (df["date"] <= SAMPLE_END)]
    if "layer" in df.columns:
        df = df[df["layer"] == 2]
    out = {}
    for r in ("CTA止损", "背离持有期止损"):
        out[r] = int((df["reason"] == r).sum()) if "reason" in df.columns else 0
    return out


def _bucket_pnl(study_dir: Path) -> dict:
    path = study_dir / "trades_closed_l2.csv"
    if not path.is_file():
        return {}
    _, by_bucket = closed_pnl_by_reason(path, COMMON_START, SAMPLE_END, layer=2)
    if by_bucket.empty:
        return {}
    return dict(zip(by_bucket["bucket"], by_bucket["累计美元盈亏"]))


def _fmt_pct(x: float) -> str:
    return f"{x * 100:.2f}%" if pd.notna(x) else "—"


def _compare_block(label: str, base_dir: Path, ch_dir: Path) -> list[str]:
    lines = [f"### {label}", ""]
    beq = base_dir / "equity_portfolio_l2.csv"
    ceq = ch_dir / "equity_portfolio_l2.csv"
    if not beq.is_file():
        lines.append(f"- 基线缺失：`{base_dir}`")
        return lines
    if not ceq.is_file():
        lines.append(f"- 吊灯臂缺失：`{ch_dir}`（先跑 run_13 --chandelier-stop / run_13_regime_corr02 --chandelier-stop）")
        return lines
    b = _perf_row(beq)
    c = _perf_row(ceq)
    lines.append("| 指标 | 基线 (latest_fill+收盘) | 吊灯 (HH/LL+intrabar) | 差 (吊灯−基线) |")
    lines.append("|------|-------------------------|------------------------|----------------|")
    for k in ("年化收益", "夏普", "最大回撤", "期末净值"):
        bv, cv = b[k], c[k]
        d = cv - bv if k != "最大回撤" else cv - bv
        if k in ("年化收益", "最大回撤"):
            lines.append(f"| {k} | {_fmt_pct(bv)} | {_fmt_pct(cv)} | {_fmt_pct(d)} |")
        else:
            lines.append(f"| {k} | {bv:.4f} | {cv:.4f} | {d:+.4f} |")
    br = _reason_counts(base_dir)
    cr = _reason_counts(ch_dir)
    lines.append("")
    lines.append(f"- CTA止损笔数：基线 {br.get('CTA止损', '—')} → 吊灯 {cr.get('CTA止损', '—')}")
    lines.append(f"- 背离持有期止损笔数：基线 {br.get('背离持有期止损', '—')} → 吊灯 {cr.get('背离持有期止损', '—')}")
    bb = _bucket_pnl(base_dir)
    cb = _bucket_pnl(ch_dir)
    for bucket in sorted(set(bb) | set(cb)):
        lines.append(f"- bucket **{bucket}** 累计盈亏：{bb.get(bucket, 0):,.0f} → {cb.get(bucket, 0):,.0f}")
    lines.append("")
    return lines


def _verdict(sections: list[tuple[str, dict | None]]) -> list[str]:
    lines = ["## Verdict", ""]
    verdicts = []
    for label, delta in sections:
        if delta is None:
            verdicts.append((label, None))
            continue
        nav_up = delta["期末净值"] > 0
        sharpe_up = delta["夏普"] > 0
        mdd_worse = delta["最大回撤"] < 0  # more negative = worse for long-only portfolio
        if nav_up and sharpe_up and not mdd_worse:
            v = "有额外增益（净值与夏普均改善且回撤未恶化）。"
        elif nav_up or sharpe_up:
            v = "部分增益（净值或夏普改善，但需权衡回撤与换手）。"
        else:
            v = "未见可靠额外增益。"
        verdicts.append((label, v))
        lines.append(f"- **{label}**：{v}")
    lines.append("")
    any_gain = any(v and "有额外增益" in v for _, v in verdicts)
    lines.append(
        "### 总结"
    )
    if any_gain:
        lines.append(
            "至少一条研究臂上吊灯相对 baseline 在净值与夏普上同时改善；**仍不建议**自动改默认实施 "
            "（对照含 intrabar 触发差异，且 13 样本为研究口径）。"
        )
    else:
        lines.append(
            "在当前 13 标的主样本上，**吊灯止损（含 intrabar）相对 latest_fill+收盘 baseline "
            "没有足够证据支持额外增益**；保持默认 `STOP_MODE=latest_fill`、`STOP_TRIGGER=close`。"
        )
    lines.append("")
    lines.append(
        "说明：baseline 为已交付 `output_13` / `output_13_regime_corr02`；吊灯为 "
        "`chandelier` + `intrabar`，锚定 `CHANDELIER_LOOKBACK` 根 high/low。"
    )
    lines.append("")
    return lines


def write_gain_report() -> Path:
    deltas_for_verdict: list[tuple[str, dict | None]] = []
    body = [
        "# 吊灯止损增益评估",
        "",
        f"共同样本：**{COMMON_START.date().isoformat()}** 起。",
        "",
        "对照：已交付 baseline（最新单 2N + 收盘触发）vs 吊灯（回看 high/low 2N + 日内刺破，平仓仍用收盘价）。",
        "",
    ]
    for label, base_dir, ch_dir in PAIRS:
        body.extend(_compare_block(label, Path(base_dir), Path(ch_dir)))
        beq = Path(base_dir) / "equity_portfolio_l2.csv"
        ceq = Path(ch_dir) / "equity_portfolio_l2.csv"
        if beq.is_file() and ceq.is_file():
            b = _perf_row(beq)
            c = _perf_row(ceq)
            deltas_for_verdict.append((label, {k: c[k] - b[k] for k in b}))
        else:
            deltas_for_verdict.append((label, None))
    body.extend(_verdict(deltas_for_verdict))
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text("\n".join(body), encoding="utf-8")
    return REPORT_PATH


def main() -> None:
    path = write_gain_report()
    print(f"已写入 {path}")
    try:
        arms = [
            (OUTPUT_13_DIR, "L2_未加_baseline", "未加", []),
            (OUTPUT_13_CHANDELIER_DIR, "L2_未加_chandelier", "未加+吊灯", ["chandelier_stop"]),
            (OUTPUT_13_REGIME_CORR02_DIR, "L2_corr02_baseline", "corr>0.2", ["regime_corr02"]),
            (
                OUTPUT_13_REGIME_CORR02_CHANDELIER_DIR,
                "L2_corr02_chandelier",
                "corr>0.2+吊灯",
                ["regime_corr02", "chandelier_stop"],
            ),
        ]
        build_research_bundle(arms, AB_OUT)
    except SystemExit as e:
        print(f"对照包跳过（{e}）")
    print(path.read_text(encoding="utf-8"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="吊灯 vs baseline 增益报告")
    parser.parse_args()
    main()