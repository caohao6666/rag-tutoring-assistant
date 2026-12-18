#!/usr/bin/env python
"""ABSA 判别式基线：TF-IDF + 逻辑回归 / 线性 SVM。

在相同的 SemEval-2014 Restaurant 训练/测试划分上，与 LLM 的
No-RAG / RAG 结果做受控对比。用法：
    python evals/absa/run_baselines.py
    python evals/absa/run_baselines.py --baselines tfidf_lr,tfidf_lr_balanced
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Callable

ROOT = Path(__file__).resolve().parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.svm import LinearSVC

from evals.absa.data import ABSAExample, LABELS, parse_semeval_xml
from evals.absa.run_absa_eval import DEFAULT_TEST, DEFAULT_TRAIN, select_test
from evals.metrics import classification_report

HERE = Path(__file__).resolve().parent
DEFAULT_OUTPUT = HERE / "results" / "absa_baselines.json"

FEATURE_OPTIONS = {
    "tfidf_word": {
        "ngram_range": (1, 2),
        "min_df": 2,
        "sublinear_tf": True,
        "max_features": 30000,
    },
    "tfidf_char": {
        "analyzer": "char_wb",
        "ngram_range": (3, 5),
        "min_df": 3,
        "sublinear_tf": True,
        "max_features": 40000,
    },
}


def feature_text(example: ABSAExample) -> str:
    """把评论与方面词拼成分类器输入；方面词重复两次以降低被长文本淹没的概率。"""
    return f"{example.text} {example.aspect} {example.aspect}"


def _word_pipeline(classifier) -> Pipeline:
    return Pipeline(
        [
            ("tfidf", TfidfVectorizer(**FEATURE_OPTIONS["tfidf_word"])),
            ("clf", classifier),
        ]
    )


def _char_pipeline(classifier) -> Pipeline:
    return Pipeline(
        [
            ("tfidf", TfidfVectorizer(**FEATURE_OPTIONS["tfidf_char"])),
            ("clf", classifier),
        ]
    )


def _word_char_pipeline(classifier) -> Pipeline:
    return Pipeline(
        [
            (
                "features",
                FeatureUnion(
                    [
                        ("word", TfidfVectorizer(**FEATURE_OPTIONS["tfidf_word"])),
                        ("char", TfidfVectorizer(**FEATURE_OPTIONS["tfidf_char"])),
                    ]
                ),
            ),
            ("clf", classifier),
        ]
    )


BASELINE_FACTORIES: dict[str, Callable[[], Pipeline]] = {
    "tfidf_lr": lambda: _word_pipeline(
        LogisticRegression(max_iter=2000, C=2.0, random_state=42)
    ),
    "tfidf_lr_balanced": lambda: _word_pipeline(
        LogisticRegression(
            max_iter=2000,
            C=2.0,
            class_weight="balanced",
            random_state=42,
        )
    ),
    "tfidf_word_char_lr": lambda: _word_char_pipeline(
        LogisticRegression(max_iter=2000, C=2.0, random_state=42)
    ),
    "tfidf_word_char_lr_balanced": lambda: _word_char_pipeline(
        LogisticRegression(
            max_iter=2000,
            C=2.0,
            class_weight="balanced",
            random_state=42,
        )
    ),
    "tfidf_svm_balanced": lambda: _word_pipeline(
        LinearSVC(class_weight="balanced", C=0.5, random_state=42)
    ),
    "tfidf_char_balanced": lambda: _char_pipeline(
        LogisticRegression(
            max_iter=2000,
            C=4.0,
            class_weight="balanced",
            random_state=42,
        )
    ),
}


def build_baseline(name: str) -> Pipeline:
    try:
        factory = BASELINE_FACTORIES[name]
    except KeyError as exc:
        raise ValueError(f"未知基线: {name}") from exc
    return factory()


def evaluate_baseline(
    name: str,
    train: list[ABSAExample],
    test: list[ABSAExample],
) -> dict:
    model = build_baseline(name)
    started = time.time()
    model.fit([feature_text(item) for item in train], [item.label for item in train])
    elapsed = round(time.time() - started, 2)

    predicted = [str(item) for item in model.predict([feature_text(item) for item in test])]
    y_true = [item.label for item in test]
    predictions = [
        {
            "example_id": example.example_id,
            "text": example.text,
            "aspect": example.aspect,
            "gold": example.label,
            "prediction": prediction,
        }
        for example, prediction in zip(test, predicted)
    ]
    return {
        "name": name,
        "num_train": len(train),
        "num_test": len(test),
        "elapsed_seconds": elapsed,
        "metrics": classification_report(y_true, predicted, list(LABELS)),
        "predictions": predictions,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="ABSA 判别式基线评测")
    parser.add_argument("--train-xml", type=Path, default=DEFAULT_TRAIN)
    parser.add_argument("--test-xml", type=Path, default=DEFAULT_TEST)
    parser.add_argument(
        "--baselines",
        default="tfidf_lr,tfidf_lr_balanced,tfidf_word_char_lr,tfidf_word_char_lr_balanced,tfidf_svm_balanced,tfidf_char_balanced",
    )
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()

    names = [item.strip() for item in args.baselines.split(",") if item.strip()]
    unknown = [name for name in names if name not in BASELINE_FACTORIES]
    if unknown:
        parser.error(f"未知基线: {unknown}")

    train = parse_semeval_xml(args.train_xml)
    test_all = parse_semeval_xml(args.test_xml)
    if not train or not test_all:
        parser.error("训练集或测试集为空，请先运行 evals/absa/download_data.py")
    test = select_test(test_all, args.limit, args.seed)

    output = {
        "config": {
            "num_train": len(train),
            "num_test": len(test),
            "test_total": len(test_all),
            "limit": args.limit,
            "seed": args.seed,
            "features": FEATURE_OPTIONS,
        },
        "baselines": {},
    }
    for name in names:
        result = evaluate_baseline(name, train, test)
        output["baselines"][name] = result
        metrics = result["metrics"]
        print(
            f"{name}: accuracy={metrics['accuracy']:.4f} "
            f"macro_f1={metrics['macro_f1']:.4f} "
            f"elapsed={result['elapsed_seconds']}s"
        )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"saved {args.output}")


if __name__ == "__main__":
    main()
