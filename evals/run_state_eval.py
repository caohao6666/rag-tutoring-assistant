#!/usr/bin/env python
"""学习状态识别评测：在带标签语料上评估 rule / hybrid / llm 的 Macro-F1 与混淆矩阵。

注意：
- rule 为纯规则结果；hybrid/llm 的真实效果需要可用的 LLM API，不能用规则结果代替；
- 若 hybrid/llm 没有任何一条真正走 LLM 复核（未配置 key 或调用全部失败），输出会标记
  ``status="fallback_only"``，该结果只代表规则回退，不应被报告为模型评测。
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.config import Settings
from app.learning_state import LearningStateAnalyzer
from evals.metrics import classification_report

EVAL_DIR = Path(__file__).resolve().parent
DATA_PATH = EVAL_DIR / "data" / "state_eval.jsonl"
RESULTS_DIR = EVAL_DIR / "results"
# 旧结果 state_eval.json 保留作为历史；新口径默认写到独立文件。
DEFAULT_OUTPUTS = {
    "rule": RESULTS_DIR / "state_eval_rule.json",
    "hybrid": RESULTS_DIR / "state_eval_hybrid.json",
    "llm": RESULTS_DIR / "state_eval_llm.json",
}
MODES = ["rule", "hybrid", "llm"]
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


def evaluate(
    items: list[dict],
    mode: str = "rule",
    analyzer: LearningStateAnalyzer | None = None,
) -> dict:
    if mode not in MODES:
        raise ValueError(f"不支持的评测模式: {mode}")
    if analyzer is None:
        analyzer = LearningStateAnalyzer(Settings(learner_state_mode=mode))
    y_true = [item["label"] for item in items]
    y_pred: list[str] = []
    errors: list[dict] = []
    sources: Counter[str] = Counter()
    for item in items:
        state = analyzer.analyze(item["text"])
        predicted = state.label
        sources[state.source] += 1
        y_pred.append(predicted)
        if predicted != item["label"]:
            errors.append(
                {"text": item["text"], "label": item["label"], "predicted": predicted}
            )
    report = classification_report(y_true, y_pred, LABELS)
    result = {
        "mode": mode,
        "num_samples": len(items),
        "labels": LABELS,
        **report,
        "decision_source_counts": dict(sources),
        "llm_refined_count": sources.get("llm", 0),
        "rule_fallback_count": sources.get("rule", 0),
        "errors": errors,
    }
    if mode == "rule":
        result["status"] = "completed"
    elif sources.get("llm", 0) == 0:
        result["status"] = "fallback_only"
        result["note"] = (
            "没有观察到任何 LLM 复核：结果仅来自规则或规则回退，"
            "不能视为 hybrid/llm 模式的效果。"
        )
    else:
        result["status"] = "completed"
        if sources.get("rule", 0):
            result["note"] = "部分样本回退到规则；decision_source_counts 给出了实际决策来源。"
    return result


def resolve_outputs(
    mode: str, output: Path | None, results_dir: Path = RESULTS_DIR
) -> dict[str, Path]:
    modes = MODES if mode == "all" else [mode]
    if output is None:
        return {item: results_dir / DEFAULT_OUTPUTS[item].name for item in modes}
    if len(modes) == 1:
        return {modes[0]: output}
    return {
        item: output.with_name(f"{output.stem}_{item}{output.suffix}") for item in modes
    }


def print_report(result: dict, output_path: Path) -> None:
    print(f"模式: {result['mode']}  状态: {result['status']}")
    print(f"样本数: {result['num_samples']}")
    print(f"Accuracy: {result['accuracy']:.4f}  Macro-F1: {result['macro_f1']:.4f}")
    print(f"实际决策来源: {result['decision_source_counts']}")
    if result.get("note"):
        print(f"注意: {result['note']}")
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
    print(f"错误样本数: {len(result['errors'])}；结果已写入 {output_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="学习状态识别评测")
    parser.add_argument("--data", type=Path, default=DATA_PATH)
    parser.add_argument("--mode", choices=[*MODES, "all"], default="rule")
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="单模式输出文件；all 模式下作为前缀生成 _rule/_hybrid/_llm 文件",
    )
    args = parser.parse_args()

    items = load_dataset(args.data)
    for mode, output_path in resolve_outputs(args.mode, args.output).items():
        result = evaluate(items, mode)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(
            json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        print_report(result, output_path)


if __name__ == "__main__":
    main()
