import os
from concurrent.futures import ThreadPoolExecutor

import pytest

from app.config import Settings
from app.learning_state import LearningStateAnalyzer
from app.sessions import SessionRepository
from app.tutoring import (
    NO_HIT_TUTOR_ANSWER,
    TutoringService,
    build_dialogue_messages,
    rewrite_retrieval_query,
)


class FakeRag:
    def __init__(self, hits):
        self.hits = hits
        self.search_calls = []
        self.questions = []
        self.system_prompts = []
        self.histories = []
        self.answer = "别急，我们分步来看 [1]"

    def search(self, query, collection_name=None, k=None):
        self.search_calls.append({"query": query, "collection_name": collection_name, "k": k})
        return list(self.hits)[: k or len(self.hits)]

    def generate(self, question, hits, system_prompt, history=None):
        self.questions.append(question)
        self.system_prompts.append(system_prompt)
        self.histories.append(history)
        return self.answer


def hit(text="RAG 是检索增强生成。", score=0.8, idx=0):
    return {
        "text": text,
        "source": "rag.pdf",
        "doc_id": "doc1",
        "page": 2,
        "chunk_index": idx,
        "score": score,
    }


def make_tutor(tmp_path, hits):
    settings = Settings(
        session_dir=tmp_path / "sessions",
        learner_state_mode="rule",
        collection_name="test_col",
        top_k=5,
        confusion_k_boost=2,
        score_threshold=0.35,
    )
    retriever = FakeRag(hits)
    tutor = TutoringService(retriever, LearningStateAnalyzer(settings), SessionRepository(settings), settings)
    return tutor, retriever, settings


def test_chat_returns_state_sources_and_persists_turn(tmp_path):
    tutor, retriever, _ = make_tutor(tmp_path, [hit()])
    reply = tutor.chat("什么是 RAG？")

    assert reply["session_id"]
    assert reply["answer"].startswith("别急")
    assert reply["sources"][0]["source"] == "rag.pdf"
    assert reply["confidence"] == 0.8
    assert reply["learner_state"]["label"] == "neutral"
    assert reply["used_k"] == 5
    assert reply["retrieval_query"] == "什么是 RAG？"
    assert reply["turn_index"] == 1

    session = tutor.sessions.get(reply["session_id"])
    assert len(session["turns"]) == 1
    assert session["turns"][0]["user"] == "什么是 RAG？"
    assert session["turns"][0]["strategy"] == "normal"
    assert session["turns"][0]["state"]["label"] == "neutral"


def test_confused_turn_boosts_retrieval_width(tmp_path):
    tutor, retriever, settings = make_tutor(tmp_path, [hit()])
    reply = tutor.chat("我没听懂注意力机制")

    assert reply["learner_state"]["label"] == "confused"
    assert reply["used_k"] == settings.top_k + settings.confusion_k_boost
    assert retriever.search_calls[-1]["k"] == settings.top_k + settings.confusion_k_boost


def test_followup_query_rewritten_with_previous_question(tmp_path):
    tutor, retriever, _ = make_tutor(tmp_path, [hit()])
    first = tutor.chat("什么是注意力机制？")
    reply = tutor.chat("还是没懂", session_id=first["session_id"])

    assert retriever.search_calls[0]["query"] == "什么是注意力机制？"
    assert "什么是注意力机制" in reply["retrieval_query"]
    assert "还是没懂" in reply["retrieval_query"]
    assert retriever.search_calls[-1]["query"] == reply["retrieval_query"]
    assert retriever.questions[-1] == "还是没懂"  # 发给大模型的仍是学生原话


def test_second_confusion_uses_step_by_step_prompt(tmp_path):
    tutor, retriever, _ = make_tutor(tmp_path, [hit()])
    first = tutor.chat("我没听懂注意力机制")
    second = tutor.chat("还是没听懂", session_id=first["session_id"])

    assert second["learner_state"]["repeat_confusion"] == 2
    assert second["learner_state"]["strategy"] == "step_by_step"
    assert "小步骤" in retriever.system_prompts[-1]
    assert "分步拆解" in retriever.system_prompts[-1]
    assert "小步骤" not in retriever.system_prompts[0]


def test_frustrated_turn_uses_encourage_prompt(tmp_path):
    tutor, retriever, _ = make_tutor(tmp_path, [hit()])
    reply = tutor.chat("好难啊，我快崩溃了，学不会")

    assert reply["learner_state"]["strategy"] == "encourage"
    assert "鼓励" in retriever.system_prompts[-1]


def test_no_hits_returns_fallback_without_calling_llm(tmp_path):
    tutor, retriever, _ = make_tutor(tmp_path, [])
    reply = tutor.chat("知识库里没有的内容")

    assert reply["answer"] == NO_HIT_TUTOR_ANSWER
    assert reply["confidence"] == 0.0
    assert reply["sources"] == []
    assert retriever.questions == []
    # 仍然记录该轮，便于后续判断是否连续困惑
    assert len(tutor.history(reply["session_id"])["turns"]) == 1


def test_reset_clears_session(tmp_path):
    tutor, _, _ = make_tutor(tmp_path, [hit()])
    reply = tutor.chat("什么是 RAG？")
    sid = reply["session_id"]

    assert len(tutor.history(sid)["turns"]) == 1
    assert tutor.reset(sid)["reset"] is True
    assert tutor.history(sid)["turns"] == []


def test_invalid_session_id_rejected(tmp_path):
    tutor, _, _ = make_tutor(tmp_path, [hit()])
    try:
        tutor.chat("什么是 RAG？", session_id="../evil")
    except ValueError:
        pass
    else:
        raise AssertionError("非法 session_id 应被拒绝")


def test_empty_message_rejected(tmp_path):
    tutor, _, _ = make_tutor(tmp_path, [hit()])
    try:
        tutor.chat("   ")
    except ValueError:
        pass
    else:
        raise AssertionError("空消息应被拒绝")


def test_rewrite_retrieval_query():
    history = [{"user": "什么是注意力机制？"}]
    assert rewrite_retrieval_query("还是没懂", history) == "什么是注意力机制？ 还是没懂"

    long_question = "请解释多头自注意力的计算过程以及缩放点积的位置和作用"
    assert rewrite_retrieval_query(long_question, history) == long_question

    assert rewrite_retrieval_query("什么是 RAG？", []) == "什么是 RAG？"


def test_followup_anchors_on_original_topic_not_last_confused_message():
    """连续困惑时，检索查询应锚定原始主题，而不是上一条困惑消息（防止主题漂移）。"""
    history = [
        {"user": "RAG 的工作流程是什么？", "state": {"label": "neutral"}},
        {"user": "还是没看懂，文档加载和向量化具体是做什么的？", "state": {"label": "confused"}},
    ]
    query = rewrite_retrieval_query("我还是没听懂，能再讲一遍吗？", history)
    assert query == "RAG 的工作流程是什么？ 我还是没听懂，能再讲一遍吗？"
    assert "文档加载" not in query


def test_anchor_moves_to_new_substantive_question():
    history = [
        {"user": "RAG 的工作流程是什么？", "state": {"label": "neutral"}},
        {"user": "什么是余弦相似度？", "state": {"label": "neutral"}},
        {"user": "没看懂", "state": {"label": "confused"}},
    ]
    query = rewrite_retrieval_query("还是没懂", history)
    assert query.startswith("什么是余弦相似度？")
    assert "RAG 的工作流程" not in query


def test_anchor_falls_back_to_first_user_message_when_all_confused():
    history = [{"user": "我没听懂注意力机制", "state": {"label": "confused"}}]
    query = rewrite_retrieval_query("还是没听懂", history)
    assert query == "我没听懂注意力机制 还是没听懂"

    history.append({"user": "能再讲一遍吗", "state": {"label": "confused"}})
    query = rewrite_retrieval_query("能再讲一遍吗", history)
    assert query == "我没听懂注意力机制 能再讲一遍吗"


def test_three_confused_turns_keep_original_anchor(tmp_path):
    """多轮编排下的回归测试：连续三轮困惑，第三次检索仍锚定最初问题。"""
    tutor, retriever, _ = make_tutor(tmp_path, [hit()])
    first = tutor.chat("我没听懂注意力机制")
    second = tutor.chat("还是没听懂", session_id=first["session_id"])
    third = tutor.chat("我还是没听懂，能再讲一遍吗？", session_id=first["session_id"])

    assert third["learner_state"]["strategy"] == "step_by_step"
    assert third["retrieval_query"] == "我没听懂注意力机制 我还是没听懂，能再讲一遍吗？"
    assert retriever.search_calls[-1]["query"] == "我没听懂注意力机制 我还是没听懂，能再讲一遍吗？"
    # 锚点是原始问题，而不是第二轮那条“还是没听懂”
    assert not retriever.search_calls[-1]["query"].startswith("还是没听懂")


def test_tutoring_answer_removes_citations_outside_retrieved_sources(tmp_path):
    tutor, retriever, _ = make_tutor(tmp_path, [hit()])
    retriever.answer = "先看这里 [1]，另外参考 [2]。\n\n[1] 引用来源：[1]\n[2] 引用来源：[1]"
    reply = tutor.chat("什么是 RAG？")

    assert "[1]" in reply["answer"]
    assert "[2]" not in reply["answer"]
    assert "引用来源" not in reply["answer"]


def test_new_self_contained_question_is_not_polluted_by_history(tmp_path):
    tutor, retriever, _ = make_tutor(tmp_path, [hit()])
    first = tutor.chat("什么是注意力机制？")
    reply = tutor.chat("余弦相似度是什么意思？", session_id=first["session_id"])

    assert reply["retrieval_query"] == "余弦相似度是什么意思？"
    assert retriever.search_calls[-1]["query"] == "余弦相似度是什么意思？"
    assert "注意力" not in reply["retrieval_query"]


def test_followup_generation_includes_recent_dialogue_history(tmp_path):
    tutor, retriever, _ = make_tutor(tmp_path, [hit()])
    first = tutor.chat("什么是注意力机制？")
    second = tutor.chat("还是没懂", session_id=first["session_id"])

    history = retriever.histories[-1]
    assert history is not None
    assert [m["role"] for m in history] == ["user", "assistant"]
    assert history[0]["content"] == "什么是注意力机制？"
    assert history[1]["content"] == first["answer"]
    # 发给模型的当前问题仍是学生原话，历史只作上下文
    assert retriever.questions[-1] == "还是没懂"
    assert second["answer"].startswith("别急")


def test_dialogue_history_window_and_anchor_and_char_budget():
    history = [
        {"user": f"第{i}轮问题", "answer": f"第{i}轮回答"} for i in range(1, 7)
    ]
    messages = build_dialogue_messages(history, max_turns=3, max_chars=2400)
    assert [m["content"] for m in messages if m["role"] == "user"] == [
        "第4轮问题",
        "第5轮问题",
        "第6轮问题",
    ]
    # 锚点不在最近窗口时额外保留锚点轮
    with_anchor = build_dialogue_messages(
        history, max_turns=2, max_chars=2400, anchor="第1轮问题"
    )
    user_contents = [m["content"] for m in with_anchor if m["role"] == "user"]
    assert user_contents[0] == "第1轮问题"
    assert user_contents[-1] == "第6轮问题"

    long_history = [
        {
            "user": "很长的问题" * 100,
            "answer": "很长的回答" * 500,
        }
        for _ in range(4)
    ]
    bounded = build_dialogue_messages(long_history, max_turns=4, max_chars=500)
    assert bounded
    assert sum(len(m["content"]) for m in bounded) <= 500
    assert bounded[-1]["role"] == "assistant"
    assert all(len(m["content"]) <= 600 for m in bounded)


def test_concurrent_chat_does_not_lose_turns(tmp_path):
    tutor, _, _ = make_tutor(tmp_path, [hit()])
    first = tutor.chat("什么是 RAG？")
    sid = first["session_id"]
    questions = [f"第{i}个追问是什么？" for i in range(2, 10)]

    with ThreadPoolExecutor(max_workers=6) as pool:
        replies = list(pool.map(lambda q: tutor.chat(q, session_id=sid), questions))

    session = tutor.history(sid)
    assert len(session["turns"]) == 1 + len(questions)
    stored_users = [t["user"] for t in session["turns"]]
    assert set(questions) <= set(stored_users)
    assert sorted(r["turn_index"] for r in replies) == list(range(2, 10))
    assert set(stored_users) == {"什么是 RAG？", *questions}


def test_session_atomic_save_keeps_old_file_and_cleans_temp(tmp_path, monkeypatch):
    settings = Settings(session_dir=tmp_path / "sessions", learner_state_mode="rule")
    repo = SessionRepository(settings)
    session = repo.get_or_create()
    repo.save(session)
    sid = session["session_id"]

    latest = repo.get(sid)
    latest["turns"].append({"user": "这条不应写入磁盘", "answer": "x"})

    def fail_replace(src, dst):
        raise OSError("simulated replace failure")

    monkeypatch.setattr(os, "replace", fail_replace)
    with pytest.raises(OSError):
        repo.save(latest)

    assert repo.get(sid)["turns"] == []
    assert [p for p in (tmp_path / "sessions").iterdir() if p.name.endswith(".tmp")] == []
