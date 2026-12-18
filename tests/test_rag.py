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


def test_citation_sanitizer_removes_markdown_reference_blocks():
    raw = "正文结论 [1]。\n\n## 参考资料\n- [1] rag.pdf\n- [2] milvus.md"
    assert sanitize_answer_citations(raw, source_count=1) == "正文结论 [1]。"

    raw = "正文结论 [1]。\n\n参考来源：\n1. rag.pdf\n2. milvus.md"
    assert sanitize_answer_citations(raw, source_count=1) == "正文结论 [1]。"

    # 正文中间的“来源”小标题不能误删其后的正常内容
    raw = "来源：实验记录\n正文内容 [1]。"
    assert sanitize_answer_citations(raw, source_count=1) == raw


def test_confidence_is_converted_for_each_similarity_metric():
    cosine = RagService.build_result(
        "答案 [1]", [make_hit(0.8), make_hit(0.4, 1)], metric="COSINE"
    )
    assert cosine.confidence == pytest.approx(0.6)
    # 原始余弦分数仍保留在 scores，便于排查与前端展示
    assert cosine.scores == [0.8, 0.4]

    l2 = RagService.build_result("答案 [1]", [make_hit(0.2), make_hit(0.8, 1)], metric="L2")
    assert l2.confidence == pytest.approx(
        (RagService.score_to_confidence(0.2, "L2") + RagService.score_to_confidence(0.8, "L2")) / 2,
        abs=1e-4,
    )
    assert RagService.score_to_confidence(0.0, "L2") == 1.0
    assert RagService.score_to_confidence(100.0, "L2") < 0.01

    assert RagService.score_to_confidence(0.0, "IP") == 0.5
    assert RagService.score_to_confidence(20.0, "IP") > 0.99
    ip = RagService.build_result("答案 [1]", [make_hit(2.0)], metric="IP")
    assert ip.confidence > 0.9
    assert 0.0 <= ip.confidence <= 1.0
    # 所有度量下的 confidence 都应在 [0, 1]
    for metric in ("COSINE", "IP", "L2"):
        for raw_score in (-5.0, 0.0, 0.35, 2.0, 100.0):
            value = RagService.score_to_confidence(raw_score, metric)
            assert 0.0 <= value <= 1.0


def test_build_result_keeps_table_location_fields():
    hit = make_hit(0.9)
    hit.update({"page": 0, "sheet": "实验数据", "row": "7"})
    result = RagService.build_result("答案 [1]", [hit])
    assert result.sources[0]["sheet"] == "实验数据"
    assert result.sources[0]["row"] == "7"
    context = DummyRag(FakeDB([]), Settings())._build_context([hit])
    assert "工作表 实验数据" in context
    assert "第 7 行" in context


def test_generate_passes_dialogue_history_to_llm_and_roles_are_ordered():
    db = FakeDB([make_hit(0.9)])
    rag = DummyRag(db, Settings(score_threshold=0.5, llm_model="fake-model"))
    sent = []

    class Completions:
        def create(self, **kwargs):
            sent.append(kwargs)
            return type(
                "Resp",
                (),
                {
                    "choices": [
                        type(
                            "Choice",
                            (),
                            {"message": type("Msg", (), {"content": "继续回答 [1]"})()},
                        )()
                    ]
                },
            )()

    rag._llm_client = type(
        "Client", (), {"chat": type("Chat", (), {"completions": Completions()})()}
    )()

    # 第一轮无历史：system + user
    rag.generate("什么是 RAG？", [make_hit(0.9)], "你是助教")
    first_messages = sent[-1]["messages"]
    assert [m["role"] for m in first_messages] == ["system", "user"]
    assert "【问题】\n什么是 RAG？" in first_messages[-1]["content"]
    assert "只回答最后一个" not in first_messages[-1]["content"]

    # 追问带历史：system、历史说明、user/assistant 历史、最后当前问题
    history = [
        {"role": "user", "content": "什么是 RAG？"},
        {"role": "assistant", "content": "RAG 是检索增强生成 [1]"},
    ]
    rag.generate("还是没懂", [make_hit(0.9)], "你是助教", history=history)
    messages = sent[-1]["messages"]
    assert messages[0]["role"] == "system"
    assert "【历史对话】" in messages[1]["content"]
    assert messages[2:4] == history
    assert messages[-1]["role"] == "user"
    assert "【参考资料】" in messages[-1]["content"]
    assert "【问题】\n还是没懂" in messages[-1]["content"]
    assert "只回答最后一个【问题】" in messages[-1]["content"]
