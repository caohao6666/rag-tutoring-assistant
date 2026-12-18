"""纯 Python 实现的评测指标，避免为几个函数引入 sklearn 依赖。"""

from __future__ import annotations

from typing import Sequence


def hit_at_k(flags: Sequence[bool], k: int) -> float:
    """问题级命中：前 k 个结果中是否至少命中一个相关条目。

    这是二值的 question hit，不是 chunk 级 recall。需要衡量召回率时请使用
    :func:`recall_at_k` 并传入该题的 gold chunk 总数。
    """
    if k <= 0:
        return 0.0
    return 1.0 if any(flags[:k]) else 0.0


def question_hit_at_k(flags: Sequence[bool], k: int) -> float:
    """``hit_at_k`` 的显式别名，用于强调指标的问题级含义。"""
    return hit_at_k(flags, k)


def recall_at_k(flags: Sequence[bool], k: int, num_relevant: int) -> float:
    """标准 chunk 级 Recall@k（支持每题多个 gold chunk）。

    ``flags[i]`` 表示第 ``i+1`` 个检索结果是否命中任意一个 gold chunk；
    ``num_relevant`` 是该题在索引中的全部 gold chunk 数。分母取全集而不是
    ``sum(flags)``，因此当某题有多个相关块时，仅命中其中一部分不会得到 1.0。
    """
    if k <= 0 or num_relevant <= 0:
        return 0.0
    hits = sum(1 for flag in flags[:k] if flag)
    return min(1.0, hits / num_relevant)


def reciprocal_rank(flags: Sequence[bool]) -> float:
    """第一个相关条目的排名倒数；没有命中时为 0。"""
    for rank, flag in enumerate(flags, start=1):
        if flag:
            return 1.0 / rank
    return 0.0


def confusion_matrix(
    y_true: Sequence[str], y_pred: Sequence[str], labels: Sequence[str]
) -> list[list[int]]:
    if len(y_true) != len(y_pred):
        raise ValueError("y_true 与 y_pred 长度必须一致")
    index = {label: i for i, label in enumerate(labels)}
    matrix = [[0 for _ in labels] for _ in labels]
    for true_label, pred_label in zip(y_true, y_pred):
        if true_label in index and pred_label in index:
            matrix[index[true_label]][index[pred_label]] += 1
    return matrix


def per_class_metrics(
    y_true: Sequence[str], y_pred: Sequence[str], labels: Sequence[str]
) -> dict[str, dict[str, float]]:
    if len(y_true) != len(y_pred):
        raise ValueError("y_true 与 y_pred 长度必须一致")
    report: dict[str, dict[str, float]] = {}
    for label in labels:
        tp = sum(t == label and p == label for t, p in zip(y_true, y_pred))
        fp = sum(t != label and p == label for t, p in zip(y_true, y_pred))
        fn = sum(t == label and p != label for t, p in zip(y_true, y_pred))
        precision = tp / (tp + fp) if (tp + fp) else 0.0
        recall = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
        report[label] = {
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "support": float(tp + fn),
        }
    return report


def macro_f1(y_true: Sequence[str], y_pred: Sequence[str], labels: Sequence[str]) -> float:
    if not labels:
        return 0.0
    report = per_class_metrics(y_true, y_pred, labels)
    return sum(report[label]["f1"] for label in labels) / len(labels)


def classification_report(
    y_true: Sequence[str], y_pred: Sequence[str], labels: Sequence[str]
) -> dict:
    if len(y_true) != len(y_pred):
        raise ValueError("y_true 与 y_pred 长度必须一致")
    if not y_true:
        raise ValueError("评测集不能为空")
    accuracy = sum(t == p for t, p in zip(y_true, y_pred)) / len(y_true)
    return {
        "accuracy": accuracy,
        "macro_f1": macro_f1(y_true, y_pred, labels),
        "per_class": per_class_metrics(y_true, y_pred, labels),
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels),
        "confusion_matrix_labels": list(labels),
    }
