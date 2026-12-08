"""regime/corr02 描述性分解：risk-off 收益、平仓 reason 归因。"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from parameters import SAMPLE_END
from compare_report import load_equity_csv


def _reason_bucket(reason: str) -> str:
    r = str(reason or "")
    if "regime" in r.lower():
        return "regime"
    if "背离" in r or r.startswith("div") or "pivot" in r.lower():
        return "背离"
    if "CTA" in r:
        return "CTA"
    return "其他"


def risk_off_pnl_contribution(
    equity_path: Path,
    regime_daily_path: Path,
    common,
    end=SAMPLE_END,
) -> pd.DataFrame:
    eq = load_equity_csv(equity_path)
    eq = eq.loc[(eq.index >= pd.Timestamp(common)) & (eq.index <= pd.Timestamp(end))]
    reg = pd.read_csv(regime_daily_path, parse_dates=["date"]).set_index("date").sort_index()
    if "applied_risk_off" not in reg.columns:
        raise ValueError("regime_daily 缺少 applied_risk_off")
    off = reg["applied_risk_off"].reindex(eq.index).fillna(False).astype(bool)
    pnl = eq["pnl"].astype(float) if "pnl" in eq.columns else eq["equity"].astype(float).diff().fillna(0.0)
    rows = []
    for label, mask in (("risk_off", off), ("risk_on", ~off)):
        sub_pnl = pnl[mask]
        sub_eq = eq.loc[mask, "equity"]
        rows.append(
            {
                "状态": label,
                "天数": int(mask.sum()),
                "累计美元盈亏": float(sub_pnl.sum()),
                "日均美元盈亏": float(sub_pnl.mean()) if len(sub_pnl) else np.nan,
                "平均权益": float(sub_eq.mean()) if len(sub_eq) else np.nan,
            }
        )
    total = float(pnl.sum())
    df = pd.DataFrame(rows)
    df["占全样本累计盈亏比例"] = df["累计美元盈亏"] / total if abs(total) > 1e-9 else np.nan
    return df


def compare_risk_off_delta(
    equity_uncapped: Path,
    equity_overlay: Path,
    regime_daily_path: Path,
    common,
    end=SAMPLE_END,
) -> pd.DataFrame:
    """未加 vs overlay：仅在 risk-off 日的权益增量（overlay - base）。"""
    e0 = load_equity_csv(equity_uncapped)
    e1 = load_equity_csv(equity_overlay)
    idx = e0.index.intersection(e1.index)
    idx = idx[(idx >= pd.Timestamp(common)) & (idx <= pd.Timestamp(end))]
    e0 = e0.loc[idx]
    e1 = e1.loc[idx]
    reg = pd.read_csv(regime_daily_path, parse_dates=["date"]).set_index("date")
    off = reg["applied_risk_off"].reindex(e0.index).fillna(False).astype(bool)
    d_eq = e1["equity"] - e0["equity"]
    d_pnl = e1["pnl"] - e0["pnl"] if "pnl" in e0.columns else d_eq.diff().fillna(0.0)
    return pd.DataFrame(
        [
            {
                "状态": "risk_off",
                "天数": int(off.sum()),
                "累计权益差": float(d_eq.loc[off].iloc[-1] - d_eq.loc[off].iloc[0]) if off.any() else 0.0,
                "累计日盈亏差": float(d_pnl.loc[off].sum()),
                "日均日盈亏差": float(d_pnl.loc[off].mean()) if off.any() else np.nan,
            },
            {
                "状态": "risk_on",
                "天数": int((~off).sum()),
                "累计权益差": float(d_eq.loc[~off].iloc[-1] - d_eq.loc[~off].iloc[0]) if (~off).any() else 0.0,
                "累计日盈亏差": float(d_pnl.loc[~off].sum()),
                "日均日盈亏差": float(d_pnl.loc[~off].mean()) if (~off).any() else np.nan,
            },
        ]
    )


def closed_pnl_by_reason(trades_closed_path: Path, common, end=SAMPLE_END, layer: int = 2) -> pd.DataFrame:
    df = pd.read_csv(trades_closed_path, parse_dates=["date", "fill_date"])
    df = df[df["layer"] == layer] if "layer" in df.columns else df
    df = df[(df["date"] >= pd.Timestamp(common)) & (df["date"] <= pd.Timestamp(end))]
    empty_d = pd.DataFrame(columns=["bucket", "reason", "笔数", "累计美元盈亏", "平均每笔"])
    empty_b = pd.DataFrame(columns=["bucket", "笔数", "累计美元盈亏", "平均每笔"])
    if df.empty:
        return empty_d, empty_b
    df["bucket"] = df["reason"].map(_reason_bucket)
    rows = []
    for (bucket, reason), g in df.groupby(["bucket", "reason"], sort=False):
        rows.append(
            {
                "bucket": bucket,
                "reason": reason,
                "笔数": int(len(g)),
                "累计美元盈亏": float(g["pnl"].sum()),
                "平均每笔": float(g["pnl"].mean()),
            }
        )
    out = pd.DataFrame(rows).sort_values(["bucket", "累计美元盈亏"], ascending=[True, False])
    by_bucket = (
        df.groupby("bucket", sort=False)["pnl"]
        .agg(笔数="count", 累计美元盈亏="sum", 平均每笔="mean")
        .reset_index()
    )
    return out, by_bucket


def plot_reason_buckets(by_bucket: pd.DataFrame, path: Path, title: str) -> None:
    if by_bucket.empty:
        return
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(8, 4.2))
    x = np.arange(len(by_bucket))
    vals = by_bucket["累计美元盈亏"].to_numpy(dtype=float)
    ax.bar(x, vals, color="#4C78A8")
    ax.axhline(0, color="#333", lw=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(by_bucket["bucket"].tolist(), rotation=20, ha="right")
    ax.set_ylabel("累计美元盈亏")
    ax.set_title(title)
    ax.grid(True, axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def write_mechanism_reports(
    out_dir: Path,
    *,
    equity_l2_path: Path,
    equity_baseline_l2: Path | None,
    regime_daily_path: Path,
    trades_closed_path: Path,
    common,
    study_label: str = "L2",
    end=SAMPLE_END,
    file_tag: str = "",
) -> dict:
    out_dir = Path(out_dir)
    common = pd.Timestamp(common)
    tag = f"_{file_tag}" if file_tag else ""
    ro = risk_off_pnl_contribution(equity_l2_path, regime_daily_path, common, end)
    ro.to_csv(out_dir / f"mechanism_risk_off_pnl{tag}.csv", index=False)
    delta = None
    if equity_baseline_l2 is not None and equity_baseline_l2.is_file():
        delta = compare_risk_off_delta(equity_baseline_l2, equity_l2_path, regime_daily_path, common, end)
        delta.to_csv(out_dir / f"mechanism_risk_off_delta_vs_base{tag}.csv", index=False)
    detail, by_bucket = closed_pnl_by_reason(trades_closed_path, common, end, layer=2)
    detail.to_csv(out_dir / f"mechanism_closed_pnl_by_reason{tag}.csv", index=False)
    by_bucket.to_csv(out_dir / f"mechanism_closed_pnl_buckets{tag}.csv", index=False)
    plot_reason_buckets(
        by_bucket,
        out_dir / f"mechanism_closed_pnl_buckets{tag}.png",
        f"{study_label} 主样本：平仓 reason bucket 累计盈亏",
    )
    return {"risk_off": ro, "delta": delta, "buckets": by_bucket}