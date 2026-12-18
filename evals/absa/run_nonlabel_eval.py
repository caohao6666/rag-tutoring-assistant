#!/usr/bin/env python
"""RAG-ABSA 非标签知识实验。

对照四种设置：
- no_rag: 不提供任何检索知识
- unlabeled_examples: 检索相似评论但不展示情感标签
- opinion_knowledge: 只展示从训练集统计的 aspect-观点词知识卡（非标签知识）
- opinion_knowledge_plus_unlabeled: 观点词知识卡 + 无标签参考评论

用法：
    python evals/absa/run_nonlabel_eval.py --limit 100 --seed 42
    python evals/absa/run_nonlabel_eval.py --limit 0
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.config import Settings
from evals.absa.data import LABELS, parse_semeval_xml
from evals.absa.nonlabel import OpinionKnowledgeBase, build_opinion_knowledge
from evals.absa.prompting import build_nonlabel_messages, parse_prediction
from evals.absa.retrieval import BM25Index, RetrievedExample, filter_knowledge
from evals.absa.run_absa_eval import (
    DEFAULT_TEST,
    DEFAULT_TRAIN,
    build_client,
    select_test,
)
from evals.metrics import classification_report

HERE = Path(__file__).resolve().parent
DEFAULT_OUTPUT = HERE / "results" / "absa_nonlabel.json"

VARIANTS = (
    "no_rag",
    "unlabeled_examples",
    "opinion_knowledge",
    "opinion_knowledge_plus_unlabeled",
)


def knowledge_for_variant(variant: str, kb: OpinionKnowledgeBase, aspect: str):
    if variant in {"opinion_knowledge", "opinion_knowledge_plus_unlabeled"}:
        return kb.lookup(aspect)
    return None, "none"


def references_for_variant(
    variant: str, filtered: list[RetrievedExample], max_references: int
) -> list[RetrievedExample]:
    if variant in {"unlabeled_examples", "opinion_knowledge_plus_unlabeled"}:
        return filtered[:max_references]
    return []


def evaluate_variant(
    variant: str,
    examples,
    filtered_results: list[list[RetrievedExample]],
    kb: OpinionKnowledgeBase,
    client=None,
    model: str = "",
    max_references: int = 3,
) -> dict:
    predictions: list[dict] = []
    started = time.time()

    for example, filtered in zip(examples, filtered_results):
        knowledge, knowledge_source = knowledge_for_variant(variant, kb, example.aspect)
        references = references_for_variant(variant, filtered, max_references)
        messages = build_nonlabel_messages(
            example.text,
            example.aspect,
            knowledge=knowledge,
            unlabeled_references=[item.example for item in references],
        )
        response = client.chat.completions.create(
            model=model,
            temperature=0,
            max_tokens=8,
            messages=messages,
        )
        prediction = parse_prediction(response.choices[0].message.content or "")
        predictions.append(
            {
                "example_id": example.example_id,
                "text": example.text,
                "aspect": example.aspect,
                "gold": example.label,
                "prediction": prediction,
                "knowledge_source": knowledge_source,
                "knowledge": knowledge,
                "reference_ids": [item.example.example_id for item in references],
            }
        )

    elapsed = round(time.time() - started, 2)
    y_true = [item["gold"] for item in predictions]
    y_pred = [item["prediction"] for item in predictions]
    report = classification_report(y_true, y_pred, list(LABELS))
    return {
        "variant": variant,
        "num_examples": len(examples),
        "invalid_predictions": sum(1 for label in y_pred if label not in LABELS),
        "elapsed_seconds": elapsed,
        "metrics": report,
        "predictions": predictions,
    }


def lexicon_stats(kb: OpinionKnowledgeBase, examples) -> dict:
    sources = [kb.lookup(example.aspect)[1] for example in examples]
    return {
        "num_entries": len(kb.entries),
        "num_aspects": len(kb.aspects),
        "avg_entries_per_aspect": round(
            len(kb.entries) / len(kb.aspects), 4
        )
        if kb.aspects
        else 0.0,
        "aspect_match_rate": round(
            sum(1 for source in sources if source == "aspect") / len(sources), 4
        )
        if sources
        else 0.0,
        "global_fallback_rate": round(
            sum(1 for source in sources if source == "global") / len(sources), 4
        )
        if sources
        else 0.0,
        "empty_knowledge_rate": round(
            sum(1 for source in sources if source == "empty") / len(sources), 4
        )
        if sources
        else 0.0,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="RAG-ABSA 非标签知识对照实验")
    parser.add_argument("--train-xml", type=Path, default=DEFAULT_TRAIN)
    parser.add_argument("--test-xml", type=Path, default=DEFAULT_TEST)
    parser.add_argument("--variants", default=",".join(VARIANTS))
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--filter-threshold", type=float, default=0.6)
    parser.add_argument("--max-references", type=int, default=3)
    parser.add_argument("--min-support", type=int, default=2)
    parser.add_argument("--window", type=int, default=6)
    parser.add_argument("--max-words-per-polarity", type=int, default=8)
    parser.add_argument("--model", default=None)
    parser.add_argument("--api-key", default=None)
    parser.add_argument("--base-url", default=None)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()

    variants = [item.strip() for item in args.variants.split(",") if item.strip()]
    unknown = [variant for variant in variants if variant not in VARIANTS]
    if unknown:
        parser.error(f"未知变体: {unknown}")

    train = parse_semeval_xml(args.train_xml)
    test_all = parse_semeval_xml(args.test_xml)
    if not train or not test_all:
        parser.error("训练集或测试集为空，请先运行 evals/absa/download_data.py")

    test = select_test(test_all, args.limit, args.seed)
    index = BM25Index(train)
    filtered_results: list[list[RetrievedExample]] = []
    for example in test:
        full = index.search(example.text, example.aspect, k=args.top_k)
        filtered_results.append(
            filter_knowledge(full, example.aspect, relative_threshold=args.filter_threshold)
        )

    kb = build_opinion_knowledge(
        train,
        min_support=args.min_support,
        window=args.window,
        max_words_per_polarity=args.max_words_per_polarity,
    )

    settings = Settings.from_env()
    model = args.model or settings.llm_model
    client, model = build_client(settings, model, args.api_key, args.base_url)

    output = {
        "config": {
            "test_size": len(test),
            "test_total": len(test_all),
            "limit": args.limit,
            "seed": args.seed,
            "top_k": args.top_k,
            "filter_threshold": args.filter_threshold,
            "max_references": args.max_references,
            "min_support": args.min_support,
            "window": args.window,
            "max_words_per_polarity": args.max_words_per_polarity,
            "model": model,
            "backend": settings.effective_llm_base_url,
        },
        "lexicon": lexicon_stats(kb, test),
        "variants": {},
    }

    for variant in variants:
        result = evaluate_variant(
            variant,
            test,
            filtered_results,
            kb,
            client=client,
            model=model,
            max_references=args.max_references,
        )
        output["variants"][variant] = result
        metrics = result["metrics"]
        print(
            f"{variant}: acc={metrics['accuracy']:.4f} "
            f"macro_f1={metrics['macro_f1']:.4f} "
            f"elapsed={result['elapsed_seconds']}s"
        )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"saved {args.output}")


if __name__ == "__main__":
    main()
