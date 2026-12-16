import math

import pytest

from evals.embedders import HashingEmbedder
from evals.metrics import confusion_matrix, macro_f1, reciprocal_rank, recall_at_k


def test_recall_and_mrr():
    flags = [False, True, False]
    assert recall_at_k(flags, 1) == 0.0
    assert recall_at_k(flags, 3) == 1.0
    assert reciprocal_rank(flags) == 0.5
    assert reciprocal_rank([False, False]) == 0.0


def test_confusion_matrix_and_macro_f1():
    y_true = ["a", "a", "b", "b"]
    y_pred = ["a", "b", "b", "b"]
    assert confusion_matrix(y_true, y_pred, ["a", "b"]) == [[1, 1], [0, 2]]
    expected = (2 / 3 + 0.8) / 2
    assert macro_f1(y_true, y_pred, ["a", "b"]) == pytest.approx(expected)


def test_confusion_matrix_rejects_length_mismatch():
    with pytest.raises(ValueError):
        confusion_matrix(["a"], [], ["a"])


def test_hashing_embedder_is_deterministic_and_normalized():
    embedder = HashingEmbedder(dim=256)
    first = embedder.embed(["RAG 是检索增强生成"])[0]
    second = embedder.embed(["RAG 是检索增强生成"])[0]
    same = embedder.embed(["检索增强生成 RAG"])[0]
    other = embedder.embed(["今天天气很好"])[0]

    assert len(first) == 256
    assert first == second
    assert math.isclose(sum(x * x for x in first), 1.0, rel_tol=1e-6)
    assert sum(a * b for a, b in zip(first, same)) > 0.75
    assert sum(a * b for a, b in zip(first, other)) < 0.6
