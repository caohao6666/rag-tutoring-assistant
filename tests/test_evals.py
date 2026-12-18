import math

import pytest

from evals.embedders import HashingEmbedder
from evals.metrics import confusion_matrix, macro_f1, reciprocal_rank, recall_at_k
from evals.run_assistant_comparison import (
    cited_sources,
    has_insufficient_notice,
    is_hard_refusal,
    normalize,
    score_answer,
)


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


def test_assistant_comparison_scoring_and_citations():
    item = {"facts": [["检索", "召回"], ["生成", "大模型"]], "min_match": 2}
    assert normalize("RAG 流程") == "rag流程"
    assert score_answer("先检索资料再生成回答", item) == (True, 2, 2)
    assert score_answer("先召回资料", item) == (False, 1, 2)

    sources = [{"source": "a.md"}, {"source": "b.md"}]
    assert cited_sources("依据 [2] 和 [3]，见 [1]。", sources) == ["a.md", "b.md"]
    assert cited_sources("没有引用", sources) == []


def test_assistant_comparison_refusal_flags():
    assert has_insufficient_notice("参考资料中未找到直接依据，以下为通用知识")
    assert is_hard_refusal("知识库中没有找到与这个问题足够相关的内容。", [])
    assert is_hard_refusal("回答", [])
    assert not is_hard_refusal("参考资料中未找到直接依据，以下为通用知识", [{"source": "a.md"}])
