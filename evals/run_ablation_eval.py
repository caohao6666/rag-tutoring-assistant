#!/usr/bin/env python
"""消融实验：追问改写对检索命中的影响，以及多轮策略/检索宽度/主题锚定。"""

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
from app.learning_state import LearningStateAnalyzer
from app.local_index import LocalVectorIndex
from app.sessions import SessionRepository
from app.ingestion import RecursiveChunker
from app.tutoring import TutoringService, rewrite_retrieval_query
from evals.embedders import HashingEmbedder

EVAL_DIR = Path(__file__).resolve().parent
DATA_DIR = EVAL_DIR / "data"
DEFAULT_OUTPUT = EVAL_DIR / "results" / "ablation_eval.json"
CHUNK_SIZE = 350
CHUNK_OVERLAP = 50


class StubRag:
    """固定返回一条命中的检索器，避免策略实验依赖外部服务。"""

    def __init__(self) -> None:
        self.calls: list[dict] = []
        self.hits = [
            {
                "text": "stub",
                "source": "stub.md",
                "doc_id": "stub",
                "page": 1,
                "chunk_index": 0,
                "score": 0.9,
            }
        ]

    def search(self, query, collection_name=None, k=None):
        self.calls.append({"query": query, "collection_name": collection_name, "k": k})
        return list(self.hits)[: k or len(self.hits)]

    def generate(self, question, hits, system_prompt):
        return "stub answer [1]"


SCENARIOS = [
    {
        "name": "A 连续困惑与主题锚定",
        "messages": ["RAG 的工作流程是什么？", "还是没懂", "我还是没听懂"],
        "expected_strategies": ["normal", "clarify", "step_by_step"],
        "expected_used_k": [5, 7, 7],
        "anchor": "RAG 的工作流程",
    },
    {
        "name": "B 挫败后继续困惑",
        "messages": ["什么是注意力机制？", "好难啊，我快崩溃了，学不会", "没看懂"],
        "expected_strategies": ["normal", "encourage", "step_by_step"],
        "expected_used_k": [5, 7, 7],
        "anchor": "注意力机制",
    },
    {
        "name": "C 好奇连续追问",
        "messages": [
            "余弦相似度与向量维度的关系是什么？",
            "能详细讲讲余弦相似度的原理吗",
            "再讲讲原理和推导",
        ],
        "expected_strategies": ["normal", "deepen", "deepen"],
        "expected_used_k": [5, 5, 5],
        "anchor": "余弦相似度",
    },
    {
        "name": "D 好奇后转为困惑",
        "messages": [
            "Milvus 的 HNSW 索引是什么？",
            "能详细讲讲 HNSW 索引的原理吗",
            "没懂",
        ],
        "expected_strategies": ["normal", "deepen", "clarify"],
        "expected_used_k": [5, 5, 7],
        "anchor": "HNSW",
    },
]


def load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def build_documents(corpus: dict) -> list[Document]:
    splitter = RecursiveChunker(chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP)
    docs: list[Document] = []
    for source_doc in corpus["documents"]:
        source = source_doc["source"]
        for index, chunk in enumerate(splitter.chunk(source_doc["text"])):
            docs.append(
                Document(
                    page_content=chunk,
                    metadata={"source": source, "page": 1, "chunk_index": index, "doc_id": source},
                )
            )
    return docs


def run_followup_eval(corpus: dict, items: list[dict]) -> dict:
    embedder = HashingEmbedder(dim=1024)
    details: list[dict] = []
    with tempfile.TemporaryDirectory(prefix="rag_ablation_eval_") as tmp:
        settings = Settings(
            vector_backend="local",
            local_store_dir=Path(tmp) / "store",
            collection_name="eval_ablation",
            similarity_metric="COSINE",
            embedding_dim=embedder.dim,
            chunk_size=CHUNK_SIZE,
            chunk_overlap=CHUNK_OVERLAP,
            top_k=5,
            score_threshold=0.0,
        )
        manager = LocalVectorIndex(settings)
        manager.embed_texts = embedder.embed
        docs = build_documents(corpus)
        manager.add_chunks(docs, settings.collection_name)

        def hit_at_5(query: str, item: dict) -> bool:
            results = manager.search(query, k=5, collection_name=settings.collection_name)
            return any(
                hit["source"] == item["source"] and item["keyword"] in hit["text"]
                for hit in results
            )

        for item in items:
            rewritten = rewrite_retrieval_query(
                item["followup"], [{"user": item["topic"], "state": {"label": "neutral"}}]
            )
            details.append(
                {
                    "topic": item["topic"],
                    "followup": item["followup"],
                    "rewritten_query": rewritten,
                    "raw_hit@5": hit_at_5(item["followup"], item),
                    "rewritten_hit@5": hit_at_5(rewritten, item),
                }
            )

    total = len(details)
    return {
        "num_items": total,
        "raw_hit@5": sum(int(row["raw_hit@5"]) for row in details) / total,
        "rewritten_hit@5": sum(int(row["rewritten_hit@5"]) for row in details) / total,
        "details": details,
    }


def run_strategy_scenarios() -> list[dict]:
    results: list[dict] = []
    for scenario in SCENARIOS:
        with tempfile.TemporaryDirectory(prefix="rag_strategy_eval_") as tmp:
            settings = Settings(
                session_dir=Path(tmp) / "sessions",
                learner_state_mode="rule",
                collection_name="test_col",
                top_k=5,
                confusion_k_boost=2,
                score_threshold=0.35,
            )
            retriever = StubRag()
            tutor = TutoringService(
                retriever, LearningStateAnalyzer(settings), SessionRepository(settings), settings
            )
            replies: list[dict] = []
            session_id = None
            for message in scenario["messages"]:
                reply = tutor.chat(message, session_id=session_id)
                session_id = reply["session_id"]
                replies.append(reply)

        actual_strategies = [reply["learner_state"]["strategy"] for reply in replies]
        actual_used_k = [reply["used_k"] for reply in replies]
        retrieval_queries = [reply["retrieval_query"] for reply in replies]
        anchor_checks = [
            scenario["anchor"] in retrieval_queries[i]
            for i in range(1, len(retrieval_queries))
        ]
        results.append(
            {
                "name": scenario["name"],
                "messages": scenario["messages"],
                "expected_strategies": scenario["expected_strategies"],
                "actual_strategies": actual_strategies,
                "strategy_matches": sum(
                    a == b for a, b in zip(actual_strategies, scenario["expected_strategies"])
                ),
                "expected_used_k": scenario["expected_used_k"],
                "actual_used_k": actual_used_k,
                "used_k_matches": sum(
                    a == b for a, b in zip(actual_used_k, scenario["expected_used_k"])
                ),
                "retrieval_queries": retrieval_queries,
                "anchor": scenario["anchor"],
                "anchor_checks": anchor_checks,
                "anchor_matches": sum(anchor_checks),
                "anchor_total": len(anchor_checks),
            }
        )
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="追问改写与策略消融实验")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()

    corpus = load_json(DATA_DIR / "corpus.json")
    followups = load_json(DATA_DIR / "followup_eval.json")["items"]
    followup_result = run_followup_eval(corpus, followups)
    scenarios = run_strategy_scenarios()

    strategy_total = sum(len(row["expected_strategies"]) for row in scenarios)
    used_k_total = sum(len(row["expected_used_k"]) for row in scenarios)
    anchor_total = sum(row["anchor_total"] for row in scenarios)
    result = {
        "embedder": "hash",
        "embedding_dim": 1024,
        "chunk_size": CHUNK_SIZE,
        "chunk_overlap": CHUNK_OVERLAP,
        "followup_rewrite": followup_result,
        "strategy_scenarios": scenarios,
        "summary": {
            "strategy_matches": sum(row["strategy_matches"] for row in scenarios),
            "strategy_total": strategy_total,
            "used_k_matches": sum(row["used_k_matches"] for row in scenarios),
            "used_k_total": used_k_total,
            "anchor_matches": sum(row["anchor_matches"] for row in scenarios),
            "anchor_total": anchor_total,
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")

    print(
        f"追问改写 hit@5: raw={followup_result['raw_hit@5']:.4f}, "
        f"rewritten={followup_result['rewritten_hit@5']:.4f}, "
        f"n={followup_result['num_items']}"
    )
    for detail in followup_result["details"]:
        print(
            f"  raw={int(detail['raw_hit@5'])} rewritten={int(detail['rewritten_hit@5'])} "
            f"{detail['followup']} <- {detail['rewritten_query']}"
        )
    print("\n多轮策略场景:")
    for row in scenarios:
        print(
            f"  {row['name']}: strategies={row['actual_strategies']} "
            f"(match {row['strategy_matches']}/{len(row['expected_strategies'])}), "
            f"k={row['actual_used_k']} (match {row['used_k_matches']}/"
            f"{len(row['expected_used_k'])}), anchor={row['anchor_checks']}"
        )
    summary = result["summary"]
    print(
        f"\n汇总: strategies {summary['strategy_matches']}/{summary['strategy_total']}, "
        f"used_k {summary['used_k_matches']}/{summary['used_k_total']}, "
        f"anchor {summary['anchor_matches']}/{summary['anchor_total']}"
    )
    print(f"结果已写入 {args.output}")


if __name__ == "__main__":
    main()
