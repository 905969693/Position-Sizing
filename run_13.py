"""13 标的未加路径（无净仓位处理、无等比缩小、无 regime）。

原 11 个之后追加 TLT、EWJ（均归股票，背离只做底；名单不含 ASHR）。袖子每日为 E/13，
即便 TLT/EWJ 还在热身或当日无 bar，份额也留在现金。共同起点由 13 本账本重算。
写到 output_13/。不覆盖已交付的 11 标的目录、也不覆盖 output_14/。不把 11 或 14 标的样本叠到图上。
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from parameters import (
    CHANDELIER_LOOKBACK,
    N_TICKERS_13,
    OUTPUT_13_CHANDELIER_DIR,
    OUTPUT_13_DIR,
    SAMPLE_END,
    TICKERS_13,
)
from run import first_all_tradable, main, write_csv
from sample_utils import clip_books
from signals import load_universe

EXPECTED_START = pd.Timestamp("2017-12-01")


def confirm_counts(books, start, end) -> pd.DataFrame:
    rows = []
    start = pd.Timestamp(start)
    end = pd.Timestamp(end)
    for t, book in books.items():
        idx = pd.DatetimeIndex(book["index"])
        div = pd.Series(book["div"], index=idx)
        in_s = (idx >= start) & (idx <= end)
        sub = div.loc[in_s]
        preset = book.get("preset") or {}
        rows.append(
            {
                "标的": t,
                "分组": book["group"],
                "保存的long_only": book["saved_long_only"],
                "覆盖后long_only": book["forced_long_only"],
                "preset_pivot_order": preset.get("pivot_order"),
                "preset_min_count": preset.get("min_count"),
                "preset_dedup_bars": preset.get("dedup_bars"),
                "preset_trend_on": None if not preset else (preset.get("mode") or ""),
                "preset_adx_th": preset.get("adx_th") if preset else None,
                "preset_ma_n": preset.get("ma_n"),
                "preset_mode": preset.get("mode"),
                "preset_summary": preset.get("summary"),
                "样本内底/多确认": int((sub == 1).sum()),
                "样本内顶/空确认": int((sub == -1).sum()),
                "全样本底/多确认": int((div == 1).sum()),
                "全样本顶/空确认": int((div == -1).sum()),
            }
        )
    return pd.DataFrame(rows)


def main_13(*, chandelier_stop: bool = False) -> dict:
    out = Path(OUTPUT_13_CHANDELIER_DIR if chandelier_stop else OUTPUT_13_DIR)
    stop_kw = (
        dict(stop_mode="chandelier", stop_trigger="intrabar", chandelier_lookback=CHANDELIER_LOOKBACK)
        if chandelier_stop
        else {}
    )
    if out.exists() and any(out.iterdir()):
        print(f"将写入 {out}（新目录，不是已交付的 11 或 14 标的结果）")
    print("加载 13 标的日线、预设、信号…")
    books = clip_books(load_universe(TICKERS_13), SAMPLE_END)
    if "ASHR" in TICKERS_13 or "ASHR" in books:
        raise SystemExit("13 标的名单或账本里出现了 ASHR，已停止。")
    common = first_all_tradable(books, TICKERS_13)
    print("各标的可交易起始：")
    for t in TICKERS_13:
        b = books[t]
        print(
            f"  {t}: first_tradable={pd.Timestamp(b['first_tradable']).date()} "
            f"i={b['first_tradable_i']} period={b['meta'].get('区间')} "
            f"file={b['meta'].get('缓存文件')} "
            f"{b['meta'].get('日线起始')}..{b['meta'].get('日线结束')}"
        )
    if pd.Timestamp(common) != EXPECTED_START:
        table = "\n".join(
            f"  {t}: {pd.Timestamp(books[t]['first_tradable']).date()}"
            for t in TICKERS_13
        )
        raise SystemExit(
            f"13 标的共同起点是 {pd.Timestamp(common).date()}，期望 {EXPECTED_START.date()}。已停止，未写 output_13/。\n"
            f"各标的 first_tradable：\n{table}"
        )
    print(f"共同起点 {pd.Timestamp(common).date()}，与期望一致。袖子 E/{N_TICKERS_13}。")
    confirms = confirm_counts(books, common, SAMPLE_END)
    out.mkdir(parents=True, exist_ok=True)
    write_csv(confirms, "presets_and_confirms.csv", out)
    print(confirms[["标的", "覆盖后long_only", "样本内底/多确认", "样本内顶/空确认"]].to_string(index=False))

    result = main(
        output_dir=out,
        net_scale=None,
        books=books,
        regime=None,
        tickers=TICKERS_13,
        n_tickers=N_TICKERS_13,
        **stop_kw,
    )
    if int(result["port_l1"]["n_tickers"]) != N_TICKERS_13 or int(result["port_l2"]["n_tickers"]) != N_TICKERS_13:
        raise SystemExit("simulate 未使用 n_tickers=13")
    return result


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="13 标的 L2 未加")
    parser.add_argument(
        "--chandelier-stop",
        action="store_true",
        help=f"吊灯止损+日内触发 → {OUTPUT_13_CHANDELIER_DIR.name}/",
    )
    args = parser.parse_args()
    main_13(chandelier_stop=args.chandelier_stop)
