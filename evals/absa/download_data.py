#!/usr/bin/env python
"""下载 SemEval-2014 Task 4 Restaurant 训练集与 gold 测试集。

数据遵循 SemEval 的学术研究使用条款，请不要把原始 XML 提交到公开仓库。
"""

from __future__ import annotations

import argparse
import urllib.request
from pathlib import Path

URLS = {
    "restaurants_train.xml": (
        "https://raw.githubusercontent.com/YaxinCui/ABSADataset/main/"
        "SemEval2014Task4/train/restaurants_train.xml"
    ),
    "restaurants_test_gold.xml": (
        "https://huggingface.co/datasets/alexcadillon/SemEval2014Task4/resolve/main/"
        "ABSA_Gold_TestData/Restaurants_Test_Gold.xml"
    ),
}


def download(url: str, destination: Path, proxy: str | None = None) -> None:
    if proxy:
        handler = urllib.request.ProxyHandler({"http": proxy, "https": proxy})
        opener = urllib.request.build_opener(handler)
    else:
        opener = urllib.request.build_opener()
    request = urllib.request.Request(url, headers={"User-Agent": "absa-experiment/1.0"})
    with opener.open(request, timeout=60) as response:
        data = response.read()
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_bytes(data)


def main() -> None:
    parser = argparse.ArgumentParser(description="下载 SemEval-2014 Restaurant ABSA 数据")
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path(__file__).resolve().parent / "data" / "raw",
    )
    parser.add_argument(
        "--proxy",
        default=None,
        help="可选；仅当网络需要时显式填写本机代理，例如 http://127.0.0.1:7890（按你的代理端口修改）。默认不设置代理。",
    )
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    for filename, url in URLS.items():
        target = args.out_dir / filename
        if target.exists() and not args.force:
            print(f"skip {target} (exists)")
            continue
        print(f"download {url} -> {target}")
        download(url, target, args.proxy)
        print(f"done {target} ({target.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
