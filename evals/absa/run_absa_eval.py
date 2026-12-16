#!/usr/bin/env python
"""RAG-ABSA 评测：比较 No-RAG / Full-RAG / Filtered-RAG。

默认使用本地 .env 中的 OpenAI 兼容 LLM 配置（例如 Ollama 或 DashScope）。
先在小样本上跑通，再用 --limit 0 跑全量测试集。
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.config import Settings
from evals.absa.data import ABSAExample, LABELS, aspect_matches, parse_semeval_xml
from evals.absa.prompting import build_messages, parse_prediction
from evals.absa.retrieval import BM25Index, RetrievedExample, filter_knowledge
from evals.metrics import classification_report

HERE = Path(__file__).resolve().parent
DEFAULT_TRAIN = HERE / "data" / "raw" / "restaurants_train.xml"
DEFAULT_TEST = HERE / "data" / "raw" / "restaurants_test_gold.xml"
DEFAULT_OUTPUT = HERE / "results" / "absa_eval.json"
MODES = ("no_rag", "full_rag", "filtered_rag")


def select_test(examples: list[ABSAExample], limit: int, seed: int) -> list[ABSAExample]:
    if limit <= 0 or limit >= len(examples):
        return list(examples)
    indices = sorted(random.Random(seed).sample(range(len(examples)), limit))
    return [examples[i] for i in indices]


def retrieval_stats(
    examples: list[ABSAExample],
    full_results: list[list[RetrievedExample]],
    filtered_results: list[list[RetrievedExample]],
) -> dict:
    total_full = sum(len(items) for items in full_results)
    total_kept = sum(len(items) for items in filtered_results)
    full_aspect = sum(
        1
        for example, items in zip(examples, full_results)
        for item in items
        if aspect_matches(example.aspect, item.example.aspect)
    )
    kept_aspect = sum(
        1
        for example, items in zip(examples, filtered_results)
        for item in items
        if aspect_matches(example.aspect, item.example.aspect)
    )
    return {
        "avg_retrieved": total_full / len(examples) if examples else 0.0,
        "avg_kept": total_kept / len(examples) if examples else 0.0,
        "filter_keep_rate": total_kept / total_full if total_full else 0.0,
        "full_aspect_match_rate": full_aspect / total_full if total_full else 0.0,
        "filtered_aspect_match_rate": kept_aspect / total_kept if total_kept else 0.0,
        "empty_after_filter": sum(1 for items in filtered_results if not items),
    }


def evaluate_mode(
    mode: str,
    examples: list[ABSAExample],
    full_results: list[list[RetrievedExample]],
    filtered_results: list[list[RetrievedExample]],
    client=None,
    model: str = "",
    dry_run: bool = False,
) -> dict:
    predictions: list[dict] = []
    started = time.time()
    for example, full, filtered in zip(examples, full_results, filtered_results):
        if mode == "no_rag":
            references: list[ABSAExample] = []
        elif mode == "full_rag":
            references = [item.example for item in full]
        elif mode == "filtered_rag":
            references = [item.example for item in filtered]
        else:
            raise ValueError(f"未知模式: {mode}")

        messages = build_messages(example.text, example.aspect, references)
        if dry_run:
            prediction = "dry_run"
        else:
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
                "retrieved_count": len(full),
                "kept_count": len(references),
                "reference_ids": [item.example.example_id for item in (full if mode == "full_rag" else filtered if mode == "filtered_rag" else [])],
            }
        )

    elapsed = round(time.time() - started, 2)
    if dry_run:
        return {
            "mode": mode,
            "num_examples": len(examples),
            "elapsed_seconds": elapsed,
            "predictions": predictions,
        }

    y_true = [item["gold"] for item in predictions]
    y_pred = [item["prediction"] for item in predictions]
    report = classification_report(y_true, y_pred, list(LABELS))
    return {
        "mode": mode,
        "num_examples": len(examples),
        "invalid_predictions": sum(1 for label in y_pred if label not in LABELS),
        "elapsed_seconds": elapsed,
        "metrics": report,
        "predictions": predictions,
    }


def build_client(settings: Settings, model: str, api_key: str | None, base_url: str | None):
    from app.llm_client import create_openai_client

    effective_key = api_key or settings.effective_llm_api_key
    effective_url = base_url or settings.effective_llm_base_url
    if not effective_key:
        raise RuntimeError("未配置 LLM_API_KEY / DASHSCOPE_API_KEY")
    return create_openai_client(
        api_key=effective_key,
        base_url=effective_url,
        timeout=180,
    ), model


def main() -> None:
    parser = argparse.ArgumentParser(description="RAG-ABSA 对照实验")
    parser.add_argument("--train-xml", type=Path, default=DEFAULT_TRAIN)
    parser.add_argument("--test-xml", type=Path, default=DEFAULT_TEST)
    parser.add_argument("--modes", default="no_rag,full_rag,filtered_rag")
    parser.add_argument("--limit", type=int, default=0, help="测试样本数，0 表示全量")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--filter-threshold", type=float, default=0.6)
    parser.add_argument("--model", default=None)
    parser.add_argument("--api-key", default=None)
    parser.add_argument("--base-url", default=None)
    parser.add_argument("--dry-run", action="store_true", help="只构造检索与提示词，不调用模型")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()

    modes = [mode.strip() for mode in args.modes.split(",") if mode.strip()]
    unknown = [mode for mode in modes if mode not in MODES]
    if unknown:
        parser.error(f"未知模式: {unknown}")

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
    client = None
    if not args.dry_run:
        client, model = build_client(settings, model, args.api_key, args.base_url)

    output = {
        "config": {
            "train_xml": str(args.train_xml),
            "test_xml": str(args.test_xml),
            "train_size": len(train),
            "test_size": len(test),
            "test_total": len(test_all),
            "limit": args.limit,
            "seed": args.seed,
            "top_k": args.top_k,
            "filter_threshold": args.filter_threshold,
            "model": model,
            "backend": settings.effective_llm_base_url if hasattr(settings, "effective_llm_base_url") else "",
            "dry_run": args.dry_run,
        },
        "retrieval": retrieval_stats(test, full_results, filtered_results),
        "modes": {},
    }

    for mode in modes:
        output["modes"][mode] = evaluate_mode(
            mode,
            test,
            full_results,
            filtered_results,
            client=client,
            model=model,
            dry_run=args.dry_run,
        )
        metrics = output["modes"][mode].get("metrics")
        if metrics:
            print(
                f"{mode}: acc={metrics['accuracy']:.4f} "
                f"macro_f1={metrics['macro_f1']:.4f} "
                f"invalid={output['modes'][mode]['invalid_predictions']} "
                f"elapsed={output['modes'][mode]['elapsed_seconds']}s"
            )
        else:
            print(f"{mode}: dry-run {len(test)} examples in {output['modes'][mode]['elapsed_seconds']}s")

    print("retrieval:", json.dumps(output["retrieval"], ensure_ascii=False))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"saved {args.output}")


if __name__ == "__main__":
    main()
