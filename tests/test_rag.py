import pytest

from app.config import Settings
from app.rag import NO_RESULT_ANSWER, RagService, sanitize_answer_citations


class FakeDB:
    """不依赖 Milvus / DashScope 的假检索器，用于测试检索过滤与结果组装逻辑。"""

    def __init__(self, hits):
        self.hits = hits
        self.search_calls = []

    def search(self, query, k=None, collection_name=None):
        self.search_calls.append({"query": query, "k": k, "collection_name": collection_name})
        return list(self.hits)


class DummyRag(RagService):
    """把 LLM 调用替换为固定回答，避免测试联网。"""

    def __init__(self, db, settings):
        super().__init__(db, settings)
        self.llm_calls = []

    def _generate_answer(self, question, hits):
        self.llm_calls.append((question, hits))
        return "基于参考资料的答案 [1]"


def make_hit(score, idx=0):
    return {
        "text": "RAG 是检索增强生成（Retrieval-Augmented Generation）。",
        "source": "rag.pdf",
        "doc_id": "abc",
        "page": 3,
        "chunk_index": idx,
        "score": score,
    }


def test_cosine_filters_low_scores():
    db = FakeDB([make_hit(0.9, 0), make_hit(0.2, 1)])
    retriever = DummyRag(db, Settings(score_threshold=0.5))
    hits = retriever.search("什么是 RAG")
    assert [h["score"] for h in hits] == [0.9]
    assert db.search_calls[0]["k"] == Settings().top_k


def test_l2_keeps_small_distances():
    db = FakeDB([make_hit(0.3), make_hit(0.8)])
    retriever = DummyRag(db, Settings(score_threshold=0.5, similarity_metric="L2"))
    assert [h["score"] for h in retriever.search("q")] == [0.3]


def test_answer_without_hits_skips_llm():
    db = FakeDB([make_hit(0.1)])
    retriever = DummyRag(db, Settings(score_threshold=0.5))
    result = retriever.answer("q")
    assert result.answer == NO_RESULT_ANSWER
    assert result.confidence == 0.0
    assert result.sources == []
    assert retriever.llm_calls == []


def test_answer_builds_sources_and_confidence():
    db = FakeDB([make_hit(0.9, 0), make_hit(0.7, 1)])
    retriever = DummyRag(db, Settings(score_threshold=0.5))
    result = retriever.answer("什么是 RAG", k=2)

    assert "[1]" in result.answer
    assert len(result.sources) == 2
    assert result.sources[0]["source"] == "rag.pdf"
    assert result.sources[0]["page"] == 3
    assert result.sources[0]["snippet"].startswith("RAG")
    assert result.scores == [0.9, 0.7]
    assert result.confidence == 0.8
    assert db.search_calls[0]["k"] == 2
    assert len(retriever.llm_calls) == 1
    assert result.to_dict()["answer"] == result.answer


def test_empty_query_raises():
    retriever = DummyRag(FakeDB([]), Settings())
    with pytest.raises(ValueError):
        retriever.search("   ")


def test_citation_sanitizer_removes_invalid_numbers_and_reference_list():
    raw = "阈值是 0.35 [1]，检索宽度变为 7 [2][3]。\n\n[1] 引用来源：[1]\n[2] 引用来源：[1]"
    cleaned = sanitize_answer_citations(raw, source_count=1)

    assert "[1]" in cleaned
    assert "[2]" not in cleaned
    assert "[3]" not in cleaned
    assert "引用来源" not in cleaned
    assert cleaned.endswith("。")


def test_citation_sanitizer_keeps_multiple_valid_sources():
    cleaned = sanitize_answer_citations("第一点 [1]，第二点 [2]，不存在 [3]。", source_count=2)
    assert cleaned == "第一点 [1]，第二点 [2]，不存在。"


def test_build_result_applies_citation_sanitizer():
    result = RagService.build_result("答案 [1][5]\n\n[1] 引用来源：[1]", [make_hit(0.9)])
    assert "[1]" in result.answer
    assert "[5]" not in result.answer
    assert "引用来源" not in result.answer
