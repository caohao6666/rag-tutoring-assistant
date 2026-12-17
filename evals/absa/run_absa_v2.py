#!/usr/bin/env python
"""RAG-ABSA 第二轮探索实验：参考样例去标签、参考数量与严格方面过滤。

在原有 No-RAG / Full-RAG / Filtered-RAG 基础上增加：
- filtered_guard: 保留标签但加入更强的“忽略参考标签”提示
- filtered_unlabeled: 过滤后不展示参考样例标签
- filtered_top3_unlabeled: 只保留过滤后的前 3 条且不展示标签
- strict_aspect_unlabeled: 只保留 aspect 精确一致的样例且不展示标签

用法：
    python evals/absa/run_absa_v2.py --limit 100 --seed 42
    python evals/absa/run_absa_v2.py --limit 0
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
from evals.absa.data import LABELS, normalize_aspect, parse_semeval_xml
from evals.absa.prompting import build_messages, parse_prediction
from evals.absa.retrieval import BM25Index, RetrievedExample, filter_knowledge
from evals.absa.run_absa_eval import (
    DEFAULT_TEST,
    DEFAULT_TRAIN,
    build_client,
    retrieval_stats,
    select_test,
)
from evals.metrics import classification_report

HERE = Path(__file__).resolve().parent
DEFAULT_OUTPUT = HERE / "results" / "absa_eval_v2.json"

VARIANTS = (
    "no_rag",
    "filtered_rag",
    "filtered_guard",
    "filtered_unlabeled",
    "filtered_top3_unlabeled",
    "strict_aspect_unlabeled",
)

PROMPT_CONFIG = {
    "no_rag": {"include_labels": False, "guard": False},
    "filtered_rag": {"include_labels": True, "guard": False},
    "filtered_guard": {"include_labels": True, "guard": True},
    "filtered_unlabeled": {"include_labels": False, "guard": False},
    "filtered_top3_unlabeled": {"include_labels": False, "guard": False},
    "strict_aspect_unlabeled": {"include_labels": False, "guard": False},
}


def references_for_variant(
    variant: str,
    query_aspect: str,
    full: list[RetrievedExample],
    filtered: list[RetrievedExample],
) -> list[RetrievedExample]:
    if variant == "no_rag":
        return []
    if variant == "filtered_rag":
        return filtered
    if variant == "filtered_guard":
        return filtered
    if variant == "filtered_unlabeled":
        return filtered
    if variant == "filtered_top3_unlabeled":
        return filtered[:3]
    if variant == "strict_aspect_unlabeled":
        return [
            item
            for item in filtered
            if normalize_aspect(item.example.aspect) == normalize_aspect(query_aspect)
        ]
    raise ValueError(f"未知变体: {variant}")


def evaluate_variant(
    variant: str,
    examples,
    full_results: list[list[RetrievedExample]],
    filtered_results: list[list[RetrievedExample]],
    client=None,
    model: str = "",
) -> dict:
    prompt_cfg = PROMPT_CONFIG[variant]
    predictions: list[dict] = []
    started = time.time()

    for example, full, filtered in zip(examples, full_results, filtered_results):
        references = references_for_variant(variant, example.aspect, full, filtered)
        messages = build_messages(
            example.text,
            example.aspect,
            [item.example for item in references],
            include_labels=prompt_cfg["include_labels"],
            guard_references=prompt_cfg["guard"],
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
                "reference_ids": [item.example.example_id for item in references],
                "reference_labels": [item.example.label for item in references],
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


def main() -> None:
    parser = argparse.ArgumentParser(description="RAG-ABSA 第二轮变体对照")
    parser.add_argument("--train-xml", type=Path, default=DEFAULT_TRAIN)
    parser.add_argument("--test-xml", type=Path, default=DEFAULT_TEST)
    parser.add_argument("--variants", default=",".join(VARIANTS))
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--filter-threshold", type=float, default=0.6)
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
    full_results: list[list[RetrievedExample]] = []
    filtered_results: list[list[RetrievedExample]] = []
    for example in test:
        full = index.search(example.text, example.aspect, k=args.top_k)
        full_results.append(full)
        filtered_results.append(
            filter_knowledge(full, example.aspect, relative_threshold=args.filter_threshold)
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
            "model": model,
            "backend": settings.effective_llm_base_url,
        },
        "retrieval": retrieval_stats(test, full_results, filtered_results),
        "variants": {},
    }

    for variant in variants:
        result = evaluate_variant(
            variant,
            test,
            full_results,
            filtered_results,
            client=client,
            model=model,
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
