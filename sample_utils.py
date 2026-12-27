"""主样本裁剪、未加路径核对、以及对照里共用的绩效/仓位统计。"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from compare_report import load_equity_csv
from parameters import (
    N_TICKERS_13,
    OUTPUT_13_DIR,
    OUTPUT_13_REGIME_CORR02_DIR,
    OUTPUT_UNCAPPED_DIR,
    SAMPLE_END,
)
from report import daily_returns_from_equity, nav_from_equity, performance

ROOT = Path(__file__).resolve().parent

# 已交付的未加上限主样本（与当时报告一致，用于漂移检查）
BASELINE = {
    1: {
        "年化收益": 0.033627,
        "夏普": 0.678728,
        "最大回撤": -0.080999,
        "期末净值": 1.868211,
        "共同起点权益": 1_195_926,
        "期末权益": 2_234_242,
        "起始": "2008-01-07",
    },
    2: {
        "年化收益": 0.095279,
        "夏普": 0.745612,
        "最大回撤": -0.225010,
        "期末净值": 5.583238,
        "共同起点权益": 1_662_359,
        "期末权益": 9_281_347,
        "起始": "2008-01-07",
    },
}

# output_13/ 主样本（2017-12-01 起）已交付第二层，用于只读漂移检查
BASELINE_13_L2 = {
    "年化收益": 0.088422062636065,
    "夏普": 0.645724946259175,
    "最大回撤": -0.24250452153434499,
    "期末净值": 2.1431377996719556,
    "共同起点权益": 3_165_872.1123362435,
    "期末权益": 6_784_900.192875103,
    "起始": "2017-12-01",
}

BASELINE_13_REGIME_CORR02_L2 = {
    "年化收益": 0.10090032398567961,
    "夏普": 0.742847380363123,
    "最大回撤": -0.24645730112000785,
    "期末净值": 2.374592660057303,
    "共同起点权益": 2_972_171.8871721933,
    "期末权益": 7_057_697.547707752,
    "起始": "2017-12-01",
}


def clip_books(books, end=SAMPLE_END) -> dict:
    out = {}
    trimmed = []
    for ticker, book in books.items():
        idx = book["index"]
        keep = idx <= end
        n = int(keep.sum())
        if n == len(idx):
            out[ticker] = book
            continue
        b = dict(book)
        b["daily"] = book["daily"].loc[:end]
        b["index"] = b["daily"].index
        for key in ("open", "high", "low", "close", "n", "cta", "div", "forecast", "override_hold", "override_label", "momo_weight", "momo_source"):
            b[key] = book[key][:n]
        b["n_bars"] = n
        b["loc"] = {pd.Timestamp(ts): i for i, ts in enumerate(b["index"])}
        b["meta"] = dict(book["meta"])
        b["meta"]["日线结束"] = pd.Timestamp(b["index"][-1]).date().isoformat()
        b["meta"]["日线根数"] = n
        b["meta"]["缓存截到"] = end.date().isoformat()
        out[ticker] = b
        trimmed.append((ticker, book["meta"]["日线结束"], b["meta"]["日线结束"]))
    if trimmed:
        print("为与已交付样本对齐，截掉共同结束日之后的新缓存：", trimmed)
    return out


def _fail(msg: str) -> None:
    raise SystemExit("已交付文件发生漂移，已停止，没有覆盖任何已有输出目录。\n" + msg)


def verify_uncapped(books, common) -> dict:
    """在内存中重跑未加覆盖的组合两层，与 output_uncapped/ 及已交付数字核对。不写 output/。"""
    from engine import simulate
    from parameters import TICKERS
    from run import _end_equity_on, _start_equity_on

    print("复核未加上限的组合两层（只读内存，不写 output/）…")
    sims = {}
    for layer in (1, 2):
        sim = simulate(books, layer=layer, tickers=TICKERS)
        saved = pd.read_csv(
            OUTPUT_UNCAPPED_DIR / f"equity_portfolio_l{layer}.csv",
            parse_dates=["date"],
        ).set_index("date").sort_index()
        got = sim["equity"]["equity"].sort_index()
        got = got.loc[got.index <= SAMPLE_END]
        saved = saved.loc[saved.index <= SAMPLE_END]
        common_idx = saved.index.intersection(got.index)
        if len(common_idx) != len(saved.index) or len(common_idx) != len(got.index):
            _fail(f"第{layer}层权益日期长度不一致：保存 {len(saved)}，重跑 {len(got)}")
        a = saved.loc[common_idx, "equity"].to_numpy(dtype=float)
        b = got.loc[common_idx].to_numpy(dtype=float)
        if not np.allclose(a, b, rtol=0, atol=1e-6):
            i = int(np.argmax(np.abs(a - b)))
            _fail(
                f"第{layer}层权益与 output_uncapped 不一致："
                f"date={common_idx[i].date()} saved={a[i]} rerun={b[i]} maxabs={np.max(np.abs(a-b))}"
            )
        nav = nav_from_equity(sim["equity"]["equity"], common)
        ret = daily_returns_from_equity(sim["equity"]["equity"])
        perf = performance(nav, ret, _end_equity_on(sim["equity"], common))
        start_e = _start_equity_on(sim["equity"], common)
        base = BASELINE[layer]
        if pd.Timestamp(common).date().isoformat() != base["起始"]:
            _fail(f"共同起点变成 {common}，期望 {base['起始']}")
        checks = [
            ("年化收益", perf["年化收益"], base["年化收益"], 5e-5),
            ("夏普", perf["夏普"], base["夏普"], 5e-4),
            ("最大回撤", perf["最大回撤"], base["最大回撤"], 5e-5),
            ("期末净值", perf["期末净值"], base["期末净值"], 5e-4),
            ("共同起点权益", start_e, base["共同起点权益"], 1.5),
            ("期末权益", perf["期末权益"], base["期末权益"], 1.5),
        ]
        for name, got_v, exp, tol in checks:
            if not np.isfinite(got_v) or abs(got_v - exp) > tol:
                _fail(f"第{layer}层{name}偏离已交付数字：got={got_v} expected={exp} tol={tol}")
        sims[layer] = sim
        print(
            f"  第{layer}层与 output_uncapped 及已交付数字一致。"
            f"起点权益 {start_e:,.2f}，期末净值 {perf['期末净值']:.2f}。"
        )
    return sims


def perf_until(equity: pd.Series, start, end) -> dict:
    s = equity.sort_index()
    s = s.loc[(s.index >= pd.Timestamp(start)) & (s.index <= pd.Timestamp(end))]
    if s.empty:
        return performance(s, s)
    nav = s / float(s.iloc[0])
    ret = equity.sort_index().pct_change()
    return performance(nav, ret, float(s.iloc[-1]))


def position_stats(df: pd.DataFrame, cap: float = 1.0) -> dict:
    g = df["gross_to_equity"].dropna() if "gross_to_equity" in df.columns else df["notional_to_equity"].dropna()
    if "net_to_equity" in df.columns:
        n = df["net_to_equity"].dropna()
    else:
        n = pd.Series(dtype=float)
    out = {
        "天数": int(len(g)),
        "总名义/E_均值": float(g.mean()) if len(g) else np.nan,
        "总名义/E_中位数": float(g.median()) if len(g) else np.nan,
        "总名义/E_p90": float(g.quantile(0.9)) if len(g) else np.nan,
        "总名义/E_最大": float(g.max()) if len(g) else np.nan,
    }
    if len(n):
        outside = n.abs() > cap + 1e-9
        out.update(
            {
                "净名义/E_均值": float(n.mean()),
                "净名义/E_中位数": float(n.median()),
                "净名义/E_p90": float(n.abs().quantile(0.9)),
                "净名义/E_最大绝对值": float(n.abs().max()),
                "净名义/E_最大": float(n.max()),
                "净名义/E_最小": float(n.min()),
                "天数_|净|>1": int(outside.sum()),
                "占比_|净|>1": float(outside.mean()) if len(n) else np.nan,
            }
        )
    return out


def _perf_from_equity_file(path: Path, common, baseline: dict, label: str) -> None:
    eq = load_equity_csv(path)
    common_ts = pd.Timestamp(common)
    sub = eq.loc[eq.index >= common_ts, "equity"]
    nav = nav_from_equity(eq["equity"], common_ts)
    ret = daily_returns_from_equity(eq["equity"])
    perf = performance(nav, ret, float(sub.iloc[-1]))
    start_e = float(sub.iloc[0])
    if pd.Timestamp(common).date().isoformat() != baseline["起始"]:
        _fail(f"{label} 共同起点变成 {common}，期望 {baseline['起始']}")
    checks = [
        ("年化收益", perf["年化收益"], baseline["年化收益"], 5e-5),
        ("夏普", perf["夏普"], baseline["夏普"], 5e-4),
        ("最大回撤", perf["最大回撤"], baseline["最大回撤"], 5e-5),
        ("期末净值", perf["期末净值"], baseline["期末净值"], 5e-4),
        ("共同起点权益", start_e, baseline["共同起点权益"], 1.5),
        ("期末权益", perf["期末权益"], baseline["期末权益"], 1.5),
    ]
    for name, got_v, exp, tol in checks:
        if not np.isfinite(got_v) or abs(got_v - exp) > tol:
            _fail(f"{label} {name} 偏离：got={got_v} expected={exp} tol={tol}")


def verify_equity_files_match(path_a: Path, path_b: Path, label: str) -> None:
    a = load_equity_csv(path_a)["equity"].sort_index()
    b = load_equity_csv(path_b)["equity"].sort_index()
    a = a.loc[a.index <= SAMPLE_END]
    b = b.loc[b.index <= SAMPLE_END]
    idx = a.index.intersection(b.index)
    if len(idx) != len(a) or len(idx) != len(b):
        _fail(f"{label} 权益日期长度不一致")
    if not np.allclose(a.loc[idx].to_numpy(), b.loc[idx].to_numpy(), rtol=0, atol=1e-6):
        _fail(f"{label} 权益 CSV 不一致，maxabs={float(np.max(np.abs(a.loc[idx]-b.loc[idx])))}")


def verify_output_13() -> None:
    print("核对 output_13/（只读）…")
    out = Path(OUTPUT_13_DIR)
    common = pd.Timestamp(BASELINE_13_L2["起始"])
    _perf_from_equity_file(out / "equity_portfolio_l2.csv", common, BASELINE_13_L2, "output_13 L2")
    meta = out / "cache_meta.csv"
    if meta.is_file():
        df = pd.read_csv(meta)
        if len(df) != N_TICKERS_13:
            _fail(f"output_13 cache_meta 行数 {len(df)} != {N_TICKERS_13}")
    print("  output_13/ 与已交付第二层主样本数字一致。")


def verify_output_13_regime_corr02() -> None:
    print("核对 output_13_regime_corr02/（只读）…")
    out = Path(OUTPUT_13_REGIME_CORR02_DIR)
    base = Path(OUTPUT_13_DIR)
    common = pd.Timestamp(BASELINE_13_REGIME_CORR02_L2["起始"])
    if not (base / "equity_portfolio_l2.csv").is_file():
        _fail("缺少 output_13/ 基准目录")
    _perf_from_equity_file(
        out / "equity_portfolio_l2.csv",
        common,
        BASELINE_13_REGIME_CORR02_L2,
        "output_13_regime_corr02 L2",
    )
    man = out / "comparison_manifest.json"
    if man.is_file():
        data = json.loads(man.read_text(encoding="utf-8"))
        if data.get("universe") != "tickers_13":
            _fail(f"manifest universe={data.get('universe')}")
        if data.get("baseline_ref") and Path(data["baseline_ref"]).name != Path(base).name:
            print(f"  注意 baseline_ref={data.get('baseline_ref')}")
    else:
        print("  （尚无 comparison_manifest.json，跳过 manifest 检查）")
    print("  output_13_regime_corr02/ 核对通过。")


def _synthetic_ticker_book(
    closes: list[float],
    cta_dirs: list[int],
    *,
    highs: list[float] | None = None,
    lows: list[float] | None = None,
    n_value: float = 10.0,
    ticker: str = "SYN",
) -> dict:
    if len(closes) != len(cta_dirs):
        raise ValueError("closes 与 cta_dirs 长度须一致")
    idx = pd.bdate_range("2020-01-02", periods=len(closes))
    c = np.asarray(closes, dtype=float)
    h = np.asarray(highs, dtype=float) if highs is not None else c.copy()
    lo = np.asarray(lows, dtype=float) if lows is not None else c.copy()
    n = np.full(len(closes), float(n_value), dtype=float)
    cta = np.asarray(cta_dirs, dtype=float)
    div = np.zeros(len(closes), dtype=float)
    daily = pd.DataFrame({"Open": c, "High": h, "Low": lo, "Close": c}, index=idx)
    return {
        "ticker": ticker,
        "group": "合成",
        "daily": daily,
        "index": daily.index,
        "open": c.copy(),
        "high": h.copy(),
        "low": lo.copy(),
        "close": c.copy(),
        "n": n,
        "cta": cta,
        "div": div,
        "forecast": cta.copy(),
        "first_tradable_i": 0,
        "first_tradable": idx[0],
        "meta": {"合成": True},
        "preset": None,
        "saved_long_only": None,
        "forced_long_only": None,
        "n_bars": len(closes),
        "loc": {pd.Timestamp(ts): i for i, ts in enumerate(idx)},
    }


def test_chandelier_intrabar() -> None:
    """吊灯+日内刺破：close 未破 latest_fill 2N，但 low 刺破 chandelier 位应止损。"""
    from engine import simulate

    closes = [100.0, 115.0, 105.0]
    highs = [100.0, 120.0, 106.0]
    lows = [100.0, 114.0, 98.0]
    cta_dirs = [1, 1, 1]
    books = {
        "SYN": _synthetic_ticker_book(
            closes, cta_dirs, highs=highs, lows=lows, n_value=10.0,
        )
    }
    sim_old = simulate(
        books, layer=2, tickers=["SYN"], n_tickers=1, initial_equity=1_000_000.0,
        stop_mode="latest_fill", stop_trigger="close",
    )
    sim_ch = simulate(
        books, layer=2, tickers=["SYN"], n_tickers=1, initial_equity=1_000_000.0,
        stop_mode="chandelier", stop_trigger="intrabar", chandelier_lookback=22,
    )
    day2 = pd.Timestamp(books["SYN"]["index"][2])

    def stopped(sim):
        cl = sim["closed"]
        if cl.empty:
            return False
        cl = cl.copy()
        cl["date"] = pd.to_datetime(cl["date"])
        return bool(((cl["date"] == day2) & (cl["reason"] == "CTA止损")).any())

    if not stopped(sim_ch):
        _fail("吊灯 intrabar 应在第 3 根 CTA止损")
    if stopped(sim_old):
        _fail("latest_fill+收盘 不应在第 3 根止损")
    print("  吊灯 intrabar vs latest_fill+close（通过）")


def test_cta_stop_reentry() -> None:
    """合成路径：多 → CTA止损 → 次日同向信号；验证 block 开关。"""
    from engine import simulate

    # 0:开多@100；1:持有；2:收79触发2N止损；3:仍多，应否再开取决于开关
    closes = [100.0, 102.0, 79.0, 85.0]
    cta_dirs = [1, 1, 1, 1]
    books = {"SYN": _synthetic_ticker_book(closes, cta_dirs, n_value=10.0)}
    # stop: 100 - 2*10 = 80，收盘 79 触发
    sim_block = simulate(
        books,
        layer=2,
        tickers=["SYN"],
        n_tickers=1,
        initial_equity=1_000_000.0,
        cta_stop_block_same_dir=True,
    )
    sim_re = simulate(
        books,
        layer=2,
        tickers=["SYN"],
        n_tickers=1,
        initial_equity=1_000_000.0,
        cta_stop_block_same_dir=False,
    )
    dates = list(books["SYN"]["index"])
    stop_day = pd.Timestamp(dates[2])
    next_day = pd.Timestamp(dates[3])

    def opens_on(sim, day, reason="CTA开仓"):
        op = sim["opened"]
        if op.empty:
            return op
        op = op.copy()
        op["date"] = pd.to_datetime(op["date"])
        return op[(op["date"] == day) & (op["reason"] == reason)]

    def closed_stop(sim, day):
        cl = sim["closed"]
        if cl.empty:
            return cl
        cl = cl.copy()
        cl["date"] = pd.to_datetime(cl["date"])
        return cl[(cl["date"] == day) & (cl["reason"] == "CTA止损")]

    if opens_on(sim_block, stop_day).shape[0] != 0:
        _fail("止损当日不应再 CTA开仓")
    if opens_on(sim_re, stop_day).shape[0] != 0:
        _fail("reenter 模式止损当日也不应再开仓")
    if closed_stop(sim_block, stop_day).empty or closed_stop(sim_re, stop_day).empty:
        _fail("合成路径未触发 CTA止损")
    if not opens_on(sim_re, next_day).empty and opens_on(sim_block, next_day).empty:
        print("  CTA 止损后再进：block=True 次日未开，block=False 次日 CTA开仓（通过）")
        return
    _fail(
        f"次日同向行为不符合预期：block 开仓数={len(opens_on(sim_block, next_day))} "
        f"reenter 开仓数={len(opens_on(sim_re, next_day))}"
    )


def verify_suite(name: str) -> None:
    if name == "11_uncapped":
        from run import first_all_tradable
        from signals import load_universe

        books = clip_books(load_universe(), SAMPLE_END)
        common = first_all_tradable(books)
        verify_uncapped(books, common)
        return
    if name == "13":
        verify_output_13()
        return
    if name == "13_corr02":
        verify_output_13()
        verify_output_13_regime_corr02()
        return
    if name == "all":
        verify_output_13()
        verify_output_13_regime_corr02()
        return
    raise SystemExit(f"未知 suite：{name}。可选：13、13_corr02、all")


def main_cli(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="只读核对已交付输出")
    parser.add_argument(
        "command",
        nargs="?",
        default="verify",
        choices=["verify", "test-cta-reentry", "test-chandelier"],
        help="verify | test-cta-reentry | test-chandelier",
    )
    parser.add_argument("--suite", default="13_corr02", help="11_uncapped | 13 | 13_corr02 | all")
    args = parser.parse_args(argv)
    if args.command == "test-chandelier":
        test_chandelier_intrabar()
        return
    if args.command == "test-cta-reentry":
        test_cta_stop_reentry()
        return
    if args.command == "verify":
        verify_suite(args.suite)


if __name__ == "__main__":
    main_cli()
