#!/usr/bin/env python
"""检索评测：比较不同切分参数下的 Hit@k、chunk 级 Recall@k 与 MRR，并做阈值扫描。

说明：
- Hit@k 是问题级指标：前 k 个结果中至少命中一个相关 chunk 即算命中；
- Recall@k 是标准 chunk 级指标：前 k 个结果命中的 gold chunk 数 / 该题全部
  gold chunk 数，再对题目取平均（支持一题多个相关块）；
- 输入只有 source+keyword，所以索引切分后所有包含该 keyword 的 chunk 都视为
  gold；这是弱标注的检索评测，不等同于人工判断的完整相关性标注。
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.config import Settings
from app.domain import Document
from app.local_index import LocalVectorIndex
from app.ingestion import RecursiveChunker
from evals.embedders import HashingEmbedder, OpenAIEmbedder
from evals.metrics import hit_at_k, recall_at_k, reciprocal_rank

EVAL_DIR = Path(__file__).resolve().parent
DATA_DIR = EVAL_DIR / "data"
# 保留旧 retrieval_eval.json 作为历史结果；新口径写入独立文件。
DEFAULT_OUTPUT = EVAL_DIR / "results" / "retrieval_eval_v2.json"
SCHEMA_VERSION = 2


def load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def build_documents(corpus: dict, chunk_size: int, chunk_overlap: int) -> list[Document]:
    splitter = RecursiveChunker(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    docs: list[Document] = []
    for source_doc in corpus["documents"]:
        source = source_doc["source"]
        for index, chunk in enumerate(splitter.chunk(source_doc["text"])):
            docs.append(
                Document(
                    page_content=chunk,
                    metadata={
                        "source": source,
                        "page": 1,
                        "chunk_index": index,
                        "doc_id": source,
                    },
                )
            )
    return docs


def evaluate_config(
    corpus: dict,
    questions: list[dict],
    embedder,
    chunk_size: int,
    chunk_overlap: int,
    max_k: int,
    threshold: float = 0.0,
) -> dict:
    with tempfile.TemporaryDirectory(prefix="rag_retrieval_eval_") as tmp:
        settings = Settings(
            vector_backend="local",
            local_store_dir=Path(tmp) / "store",
            collection_name=f"eval_{chunk_size}_{chunk_overlap}",
            similarity_metric="COSINE",
            embedding_dim=embedder.dim,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            top_k=min(5, max_k),
            score_threshold=threshold,
        )
        manager = LocalVectorIndex(settings)
        manager.embed_texts = embedder.embed
        docs = build_documents(corpus, chunk_size, chunk_overlap)
        gold_chunks: dict[str, set[tuple[str, int]]] = {}
        for question in questions:
            relevant = {
                (doc.metadata["source"], doc.metadata["chunk_index"])
                for doc in docs
                if doc.metadata["source"] == question["source"]
                and question["keyword"] in doc.page_content
            }
            if not relevant:
                raise ValueError(
                    f"评测题 {question['id']} 在切分后的文档中找不到包含关键词"
                    f" {question['keyword']!r} 的片段（{question['source']}）"
                )
            gold_chunks[question["id"]] = relevant
        manager.add_chunks(docs, settings.collection_name)

        hit1: list[float] = []
        hit3: list[float] = []
        hit5: list[float] = []
        recall1: list[float] = []
        recall3: list[float] = []
        recall5: list[float] = []
        rr10: list[float] = []
        covered = 0
        for question in questions:
            results = manager.search(
                question["query"], k=max_k, collection_name=settings.collection_name
            )
            results = [item for item in results if item["score"] >= threshold]
            if results:
                covered += 1
            gold = gold_chunks[question["id"]]
            flags = [
                (item["source"], int(item.get("chunk_index", 0))) in gold
                for item in results
            ]
            hit1.append(hit_at_k(flags, 1))
            hit3.append(hit_at_k(flags, 3))
            hit5.append(hit_at_k(flags, 5))
            recall1.append(recall_at_k(flags, 1, len(gold)))
            recall3.append(recall_at_k(flags, 3, len(gold)))
            recall5.append(recall_at_k(flags, 5, len(gold)))
            rr10.append(reciprocal_rank(flags))

    count = len(questions)
    return {
        "schema_version": SCHEMA_VERSION,
        "chunk_size": chunk_size,
        "chunk_overlap": chunk_overlap,
        "score_threshold": threshold,
        "num_chunks": len(docs),
        "num_questions": count,
        "num_gold_chunks": sum(len(gold) for gold in gold_chunks.values()),
        "num_multi_gold_questions": sum(1 for gold in gold_chunks.values() if len(gold) > 1),
        "hit@1": sum(hit1) / count,
        "hit@3": sum(hit3) / count,
        "hit@5": sum(hit5) / count,
        "recall@1": sum(recall1) / count,
        "recall@3": sum(recall3) / count,
        "recall@5": sum(recall5) / count,
        "mrr@10": sum(rr10) / count,
        "coverage": covered / count,
    }


def parse_int_list(raw: str) -> list[int]:
    values = [int(part.strip()) for part in raw.split(",") if part.strip()]
    if not values:
        raise ValueError("列表不能为空")
    return values


def main() -> None:
    parser = argparse.ArgumentParser(description="RAG 检索评测")
    parser.add_argument("--embedder", choices=["hash", "api"], default="hash")
    parser.add_argument("--dim", type=int, default=1024, help="哈希向量维度（hash 模式）")
    parser.add_argument("--chunk-sizes", default="200,350,500")
    parser.add_argument("--overlap", type=int, default=50)
    parser.add_argument("--max-k", type=int, default=10)
    parser.add_argument("--thresholds", default="0.0,0.1,0.2,0.3,0.35")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()

    corpus = load_json(DATA_DIR / "corpus.json")
    questions = load_json(DATA_DIR / "retrieval_eval.json")["questions"]
    chunk_sizes = parse_int_list(args.chunk_sizes)
    thresholds = [float(part.strip()) for part in args.thresholds.split(",") if part.strip()]

    if args.embedder == "api":
        embedder = OpenAIEmbedder(Settings.from_env())
    else:
        embedder = HashingEmbedder(dim=args.dim)

    configs = [
        evaluate_config(
            corpus, questions, embedder, size, args.overlap, args.max_k, threshold=0.0
        )
        for size in chunk_sizes
    ]

    sweep_base_size = 350 if 350 in chunk_sizes else chunk_sizes[0]
    sweep = [
        evaluate_config(
            corpus, questions, embedder, sweep_base_size, args.overlap, args.max_k, threshold=t
        )
        for t in thresholds
    ]

    result = {
        "schema_version": SCHEMA_VERSION,
        "embedder": args.embedder,
        "embedding_dim": embedder.dim,
        "max_k": args.max_k,
        "chunk_overlap": args.overlap,
        "metric_semantics": (
            "hit@k: 前k个结果至少命中一个gold chunk的题目比例；"
            "recall@k: 前k个结果命中的gold chunk数/该题全部gold chunk数，对题目取平均；"
            "gold chunk按source+keyword弱标注；hash为词面哈希基线，不代表生产embedding模型。"
        ),
        "chunk_configs": configs,
        "threshold_sweep": sweep,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"embedder={args.embedder} dim={embedder.dim} questions={len(questions)}")
    print(
        f"{'chunk':>5}{'overlap':>8}{'chunks':>8}"
        f"{'H@1':>8}{'H@3':>8}{'H@5':>8}"
        f"{'R@1':>8}{'R@3':>8}{'R@5':>8}{'MRR@10':>8}"
    )
    for row in configs:
        print(
            f"{row['chunk_size']:>5}{row['chunk_overlap']:>8}{row['num_chunks']:>8}"
            f"{row['hit@1']:>8.4f}{row['hit@3']:>8.4f}{row['hit@5']:>8.4f}"
            f"{row['recall@1']:>8.4f}{row['recall@3']:>8.4f}"
            f"{row['recall@5']:>8.4f}{row['mrr@10']:>8.4f}"
        )
    print(f"\n阈值扫描（chunk_size={sweep_base_size}, overlap={args.overlap}）")
    print(f"{'threshold':>10}{'hit@5':>10}{'coverage':>10}")
    for row in sweep:
        print(
            f"{row['score_threshold']:>10.2f}{row['hit@5']:>10.4f}{row['coverage']:>10.4f}"
        )
    print(f"\n结果已写入 {args.output}")


if __name__ == "__main__":
    main()
