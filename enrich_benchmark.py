"""在不重跑 engine 的前提下，从已有 equity / position 输出叠加 SPY buy-and-hold 与滚动夏普。"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from parameters import (
    INITIAL_EQUITY,
    OUTPUT_DIR,
    OUTPUT_NETSCALE_DIR,
    OUTPUT_UNCAPPED_DIR,
    OUTPUT_13_DIR,
    OUTPUT_13_REGIME_CORR02_DIR,
    OUTPUT_REGIME_DIR,
    ROLLING_SHARPE_WINDOW,
)
from compare_report import update_manifest_benchmark
from report import (
    daily_returns_from_equity,
    nav_from_equity,
    performance,
    plot_nav_overlay,
    plot_portfolio,
    plot_portfolio_with_position,
    plot_rolling_sharpe,
    position_from_shares,
    rolling_sharpe_table,
    spy_buy_hold,
)


def _common_start(out_dir: Path) -> pd.Timestamp:
    man = out_dir / "comparison_manifest.json"
    if man.is_file():
        data = json.loads(man.read_text(encoding="utf-8"))
        if data.get("common_start"):
            return pd.Timestamp(data["common_start"])
    snap = out_dir / "run_snapshot.json"
    if snap.is_file():
        data = json.loads(snap.read_text(encoding="utf-8"))
        if data.get("common_start"):
            return pd.Timestamp(data["common_start"])
    meta = out_dir / "cache_meta.csv"
    if meta.is_file():
        df = pd.read_csv(meta)
        if "可交易起始" in df.columns:
            return pd.Timestamp(df["可交易起始"].max())
    raise FileNotFoundError(f"{out_dir} 缺少 run_snapshot.json 或 cache_meta.csv，无法确定共同起点")


def _read_equity(path: Path) -> pd.Series:
    df = pd.read_csv(path, parse_dates=["date"]).set_index("date").sort_index()
    return df["equity"].astype(float)


def enrich_output_dir(out_dir: Path, *, refresh_main_charts: bool = True) -> dict:
    out_dir = Path(out_dir)
    l1_path = out_dir / "equity_portfolio_l1.csv"
    l2_path = out_dir / "equity_portfolio_l2.csv"
    pos_path = out_dir / "position_portfolio_l2.csv"
    for p in (l1_path, l2_path, pos_path):
        if not p.is_file():
            raise FileNotFoundError(f"缺少 {p}")

    common = _common_start(out_dir)
    common_s = common.date().isoformat()
    eq1 = _read_equity(l1_path)
    eq2 = _read_equity(l2_path)
    calendar = eq1.index.union(eq2.index).sort_values()
    position = pd.read_csv(pos_path, parse_dates=["date"])

    nav1 = nav_from_equity(eq1, common)
    nav2 = nav_from_equity(eq2, common)
    r1 = daily_returns_from_equity(eq1).loc[calendar]
    r2 = daily_returns_from_equity(eq2).loc[calendar]
    r1_c = r1.loc[r1.index >= common]
    r2_c = r2.loc[r2.index >= common]
    spy_nav, spy_ret = spy_buy_hold(calendar, common, position=position)
    spy_ret_c = spy_ret.loc[spy_ret.index >= common]
    perf_spy = performance(spy_nav, spy_ret, INITIAL_EQUITY * float(spy_nav.iloc[-1]))

    sharpe_tbl = rolling_sharpe_table(
        {"第一层": r1_c, "第二层": r2_c, "SPY buy-and-hold": spy_ret_c},
        window=ROLLING_SHARPE_WINDOW,
    )
    sharpe_tbl.reset_index().to_csv(out_dir / "rolling_sharpe_360d_common.csv", index=False)
    plot_rolling_sharpe(
        out_dir / "rolling_sharpe_360d_common.png",
        f"组合 vs SPY buy-and-hold：{ROLLING_SHARPE_WINDOW} 日滚动夏普（主样本 {common_s} 起）",
        [
            ("第一层", r1_c, "-"),
            ("第二层", r2_c, "-"),
            ("SPY buy-and-hold", spy_ret_c, ":"),
        ],
        f"日收益在组合日历上；SPY 非交易日用上一 SPY 收盘前向填充。窗口满 {ROLLING_SHARPE_WINDOW} 日后才有值。",
        window=ROLLING_SHARPE_WINDOW,
    )

    spy_style = ":"
    if refresh_main_charts:
        pos_l2 = position_from_shares(position, pd.DataFrame({"equity": eq2}), common)
        e1 = float(eq1.loc[eq1.index >= common].iloc[0])
        e2 = float(eq2.loc[eq2.index >= common].iloc[0])
        snap = {}
        if (out_dir / "run_snapshot.json").is_file():
            snap = json.loads((out_dir / "run_snapshot.json").read_text(encoding="utf-8"))
        cap = snap.get("net_scale") if snap.get("net_scale") is not None else snap.get("net_cap")
        title_tag = ""
        if snap.get("net_scale") is not None:
            title_tag = "（等比缩小）"
        elif snap.get("net_cap") is not None:
            title_tag = "（加上限）"
        plot_portfolio_with_position(
            out_dir / "equity_portfolio_common.png",
            f"组合净值：第一层 vs 第二层 vs SPY buy-and-hold{title_tag}（主样本 {common_s} 起，净值=1）",
            [
                (f"第一层 只持1个单位{title_tag}", nav1, "-"),
                (f"第二层 加减仓{title_tag}", nav2, "-"),
                ("SPY buy-and-hold", spy_nav, spy_style),
            ],
            f"起点 {common_s} 净值=1。第一层当日权益 {e1:,.0f}，第二层当日权益 {e2:,.0f}。SPY 在组合日历上对齐。",
            pos_l2,
            f"第二层仓位 / 权益（{common_s} 起）",
            cap_level=cap,
        )
        if (out_dir / "equity_portfolio_extended.png").is_file():
            earliest = pd.Timestamp(eq1.index[0])
            nav1_e = nav_from_equity(eq1, earliest)
            nav2_e = nav_from_equity(eq2, earliest)
            spy_nav_e, _ = spy_buy_hold(calendar, earliest, position=position)
            plot_portfolio(
                out_dir / "equity_portfolio_extended.png",
                f"组合净值扩展样本 vs SPY buy-and-hold（从 {earliest.date().isoformat()} 起）",
                [
                    ("第一层 只持1个单位", nav1_e, "-"),
                    ("第二层 加减仓", nav2_e, "-"),
                    ("SPY buy-and-hold", spy_nav_e, spy_style),
                ],
                f"起点 {earliest.date().isoformat()} 净值=1；扩展样本与主样本不可直接相比。",
            )

    perf1 = performance(nav1, r1, float(eq1.loc[eq1.index >= common].iloc[-1]))
    perf2 = performance(nav2, r2, float(eq2.loc[eq2.index >= common].iloc[-1]))
    summary_path = out_dir / "summary.csv"
    if summary_path.is_file():
        summary = pd.read_csv(summary_path)
        summary = summary[
            ~((summary["标的"] == "SPY buy-and-hold") & (summary["样本"].astype(str).str.contains("主样本")))
        ]
        new_rows = pd.DataFrame(
            [
                {
                    "标的": "SPY buy-and-hold",
                    "层级": "-",
                    "样本": "全部11个可交易起（主样本）",
                    "分组": "基准",
                    **perf_spy,
                }
            ]
        )
        summary = pd.concat([summary, new_rows], ignore_index=True)
        summary.to_csv(summary_path, index=False)

    update_manifest_benchmark(out_dir, enriched=True, rolling_window=ROLLING_SHARPE_WINDOW)
    return {
        "common": common,
        "perf_spy": perf_spy,
        "perf1": perf1,
        "perf2": perf2,
        "out_dir": out_dir,
    }


def enrich_comparison_overlay(
    out_dir: Path,
    overlay_png: Path,
    overlay_title: str,
    series: list,
    start_label: str,
) -> None:
    """在已有叠图 png 旁写 rolling sharpe；若 series 已含 SPY 则只负责 rolling。"""
    out_dir = Path(out_dir)
    common = _common_start(out_dir)
    l1_path = out_dir / "equity_portfolio_l1.csv"
    l2_path = out_dir / "equity_portfolio_l2.csv"
    pos_path = out_dir / "position_portfolio_l2.csv"
    eq1 = _read_equity(l1_path)
    eq2 = _read_equity(l2_path)
    calendar = eq1.index.union(eq2.index).sort_values()
    position = pd.read_csv(pos_path, parse_dates=["date"])
    spy_nav, spy_ret = spy_buy_hold(calendar, common, position=position)
    spy_ret_c = spy_ret.loc[spy_ret.index >= common]
    full_series = list(series) + [("SPY buy-and-hold", spy_nav, ":")]
    plot_nav_overlay(overlay_png, overlay_title, full_series, start_label)

    rets: dict[str, pd.Series] = {"SPY buy-and-hold": spy_ret_c}
    for name, nav, _ in series:
        if "第一层" in name and "未加" in name:
            rets["第一层 未加上限"] = daily_returns_from_equity(eq1).loc[calendar]
        elif "第一层" in name and ("加上限" in name or "等比" in name):
            rets["第一层"] = daily_returns_from_equity(eq1).loc[calendar]
        elif "第二层" in name and "未加" in name:
            rets["第二层 未加上限"] = daily_returns_from_equity(eq2).loc[calendar]
        elif "第二层" in name:
            rets[name] = daily_returns_from_equity(eq2).loc[calendar]
    # 简化：主样本三层 L1/L2 未加/加 + SPY
    r1 = daily_returns_from_equity(eq1).loc[calendar]
    r2 = daily_returns_from_equity(eq2).loc[calendar]
    plot_rolling_sharpe(
        out_dir / "rolling_sharpe_360d_common.png",
        f"组合 vs SPY buy-and-hold：{ROLLING_SHARPE_WINDOW} 日滚动夏普（{common.date().isoformat()} 起）",
        _rolling_series_from_overlay(series, r1, r2, spy_ret_c, common),
        f"窗口 {ROLLING_SHARPE_WINDOW} 日；组合日历。",
        window=ROLLING_SHARPE_WINDOW,
    )


def _rolling_series_from_overlay(series, r1, r2, spy_ret, common):
    out = []
    for name, _nav, style in series:
        if "第一层" in name:
            out.append((name, r1.loc[r1.index >= common], style))
        elif "第二层" in name:
            out.append((name, r2.loc[r2.index >= common], style))
    out.append(("SPY buy-and-hold", spy_ret, ":"))
    return out


def append_spy_comparison_row(cmp_path: Path, common, position: pd.DataFrame, calendar) -> None:
    if not cmp_path.is_file():
        return
    cmp = pd.read_csv(cmp_path)
    cmp = cmp[cmp["组合"] != "SPY buy-and-hold"]
    spy_nav, spy_ret = spy_buy_hold(calendar, common, position=position)
    perf = performance(spy_nav, spy_ret, INITIAL_EQUITY * float(spy_nav.iloc[-1]))
    row = {
        "组合": "SPY buy-and-hold",
        "层级": "-",
        "是否上限": "基准",
        "样本": f"全部11个可交易起（主样本）自 {pd.Timestamp(common).date().isoformat()}",
        "起始": perf["起始"],
        "结束": perf["结束"],
        "年化收益": perf["年化收益"],
        "年化波动": perf["年化波动"],
        "夏普": perf["夏普"],
        "最大回撤": perf["最大回撤"],
        "期末净值": perf["期末净值"],
        "期末权益": perf["期末权益"],
        "共同起点权益": "",
    }
    for col in cmp.columns:
        row.setdefault(col, "")
    cmp = pd.concat([cmp, pd.DataFrame([row])], ignore_index=True)
    cmp.to_csv(cmp_path, index=False)


def main(argv: list[str] | None = None) -> None:
    argv = argv or sys.argv[1:]
    dirs = (
        [Path(p) for p in argv]
        if argv
        else [OUTPUT_DIR, OUTPUT_UNCAPPED_DIR, OUTPUT_NETSCALE_DIR, OUTPUT_13_DIR, OUTPUT_13_REGIME_CORR02_DIR, OUTPUT_REGIME_DIR]
    )
    for d in dirs:
        if not d.is_dir():
            print(f"跳过（不是目录）: {d}")
            continue
        print(f"叠加 SPY 基准: {d}")
        meta = enrich_output_dir(d)
        print(
            f"  主样本 SPY buy-and-hold：CAGR {meta['perf_spy']['年化收益']:.2%}，"
            f"夏普 {meta['perf_spy']['夏普']:.2f}，最大回撤 {meta['perf_spy']['最大回撤']:.2%}"
        )
        cmp = d / "comparison_summary.csv"
        if cmp.is_file():
            pos = pd.read_csv(d / "position_portfolio_l2.csv", parse_dates=["date"])
            eq = _read_equity(d / "equity_portfolio_l2.csv")
            append_spy_comparison_row(cmp, meta["common"], pos, eq.index)


if __name__ == "__main__":
    main()