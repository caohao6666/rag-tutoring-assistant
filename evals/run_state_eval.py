#!/usr/bin/env python
"""学习状态识别评测：在带标签语料上评估规则分析器的 Macro-F1 与混淆矩阵。"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.config import Settings
from app.learning_state import LearningStateAnalyzer
from evals.metrics import classification_report

EVAL_DIR = Path(__file__).resolve().parent
DATA_PATH = EVAL_DIR / "data" / "state_eval.jsonl"
DEFAULT_OUTPUT = EVAL_DIR / "results" / "state_eval.json"
LABELS = ["confused", "frustrated", "curious", "neutral"]


def load_dataset(path: Path) -> list[dict]:
    items: list[dict] = []
    for lineno, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        line = line.strip()
        if not line:
            continue
        try:
            item = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"{path}:{lineno} 不是合法 JSON: {exc}") from exc
        if item.get("label") not in LABELS:
            raise ValueError(f"{path}:{lineno} 标签非法: {item.get('label')!r}")
        if not item.get("text"):
            raise ValueError(f"{path}:{lineno} 文本为空")
        items.append(item)
    if not items:
        raise ValueError("评测集为空")
    return items


def evaluate(items: list[dict]) -> dict:
    analyzer = LearningStateAnalyzer(Settings(learner_state_mode="rule"))
    y_true = [item["label"] for item in items]
    y_pred: list[str] = []
    errors: list[dict] = []
    for item in items:
        predicted = analyzer.analyze(item["text"]).label
        y_pred.append(predicted)
        if predicted != item["label"]:
            errors.append(
                {"text": item["text"], "label": item["label"], "predicted": predicted}
            )
    report = classification_report(y_true, y_pred, LABELS)
    return {
        "mode": "rule",
        "num_samples": len(items),
        "labels": LABELS,
        **report,
        "errors": errors,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="学习状态识别规则评测")
    parser.add_argument("--data", type=Path, default=DATA_PATH)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()

    result = evaluate(load_dataset(args.data))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"样本数: {result['num_samples']}")
    print(f"Accuracy: {result['accuracy']:.4f}  Macro-F1: {result['macro_f1']:.4f}")
    print(f"{'label':<12}{'P':>8}{'R':>8}{'F1':>8}{'support':>9}")
    for label in LABELS:
        row = result["per_class"][label]
        print(
            f"{label:<12}{row['precision']:>8.4f}{row['recall']:>8.4f}"
            f"{row['f1']:>8.4f}{int(row['support']):>9}"
        )
    print("混淆矩阵（行=真实，列=预测）:", result["confusion_matrix_labels"])
    for label, row in zip(LABELS, result["confusion_matrix"]):
        print(f"  {label:<12}{row}")
    print(f"错误样本数: {len(result['errors'])}；结果已写入 {args.output}")


if __name__ == "__main__":
    main()
