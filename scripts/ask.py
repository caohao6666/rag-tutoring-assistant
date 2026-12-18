"""命令行问答脚本（读取 .env，直接调用 RagService，不经过 Flask/API_TOKEN）。

用法：
    python scripts/ask.py "什么是 RAG？"
    python scripts/ask.py "什么是 RAG？" --collection my_docs --k 5

依赖 .env 中的模型配置；VECTOR_BACKEND 决定使用 local 还是 milvus 索引。
不启动 Web 服务时无需设置 API_TOKEN。
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.config import Settings
from app.local_index import create_index
from app.rag import RagService


def main() -> int:
    parser = argparse.ArgumentParser(
        description="向知识库提问（读取 .env / 环境变量，不经过 Web API）",
        epilog="示例：python scripts/ask.py \"什么是 RAG？\" --collection my_docs --k 5",
    )
    parser.add_argument("question", help="问题文本")
    parser.add_argument("--collection", default=None, help="集合名称（默认取 .env 中的 COLLECTION_NAME）")
    parser.add_argument("--k", type=int, default=None, help="检索片段数量")
    args = parser.parse_args()

    settings = Settings.from_env()
    rag = RagService(create_index(settings), settings)
    try:
        result = rag.answer(args.question, collection_name=args.collection, k=args.k)
    except Exception as exc:  # noqa: BLE001
        print(f"[失败] {exc}", file=sys.stderr)
        return 1

    print("=" * 60)
    print("回答：")
    print(result.answer)
    print("=" * 60)
    print(f"置信度：{result.confidence}")
    if result.sources:
        print("参考来源：")
        for i, src in enumerate(result.sources, start=1):
            loc = f"第 {src['page']} 页" if src.get("page") else f"片段 {src['chunk_index']}"
            print(f"  [{i}] {src['source']}（{loc}，score={src['score']}）")
            print(f"      {src['snippet'][:80]}...")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
