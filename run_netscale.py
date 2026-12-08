"""等比缩小路径的入口。已交付结果在 output_netscale/，默认只核对、不覆盖。

「只拦新开与加仓」（原 net cap / output_netcap）已按 VY 2026-12-01 要求删除。
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from parameters import OUTPUT_NETSCALE_DIR, OUTPUT_UNCAPPED_DIR, SCALE_CAP
from run import first_all_tradable, main
from sample_utils import SAMPLE_END, clip_books, verify_uncapped
from signals import load_universe


def main_netscale():
    print("加载日线、预设、信号…")
    books = clip_books(load_universe(), end=SAMPLE_END)
    common = first_all_tradable(books)
    verify_uncapped(books, common)
    if OUTPUT_NETSCALE_DIR.is_dir() and (OUTPUT_NETSCALE_DIR / "equity_portfolio_l2.csv").is_file():
        print(
            f"等比缩小已交付在 {OUTPUT_NETSCALE_DIR}（SCALE_CAP={SCALE_CAP}）。"
            "本入口不再覆盖该目录。未加结果仍在 "
            f"{OUTPUT_UNCAPPED_DIR} 与 output/。"
        )
        return
    print("output_netscale/ 不存在完整结果，未自动重跑（避免覆盖已交付数字）。请显式指定新目录。")


if __name__ == "__main__":
    main_netscale()
