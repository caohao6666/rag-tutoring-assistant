from types import SimpleNamespace

from app.config import Settings
from app.learning_state import LearningStateAnalyzer


def analyzer(mode="rule"):
    return LearningStateAnalyzer(Settings(learner_state_mode=mode))


def turn(label):
    return {"user": "上一条", "answer": "上一条回答", "state": {"label": label}}


def test_neutral_question():
    state = analyzer().analyze("什么是 RAG？")
    assert state.label == "neutral"
    assert state.label_zh == "中性"
    assert state.strategy == "normal"
    assert state.confusion_score == 0.0


def test_single_confusion_gets_clarify_strategy():
    state = analyzer().analyze("我没听懂")
    assert state.label == "confused"
    assert state.confusion_score >= 0.4
    assert state.strategy == "clarify"
    assert "没听懂" in state.signals
    assert state.repeat_confusion == 1
    assert state.source == "rule"


def test_frustration_gets_encourage_strategy():
    state = analyzer().analyze("好难啊，我快崩溃了，学不会")
    assert state.label == "frustrated"
    assert state.frustration_score >= 0.4
    assert state.strategy == "encourage"


def test_curiosity_gets_deepen_strategy():
    state = analyzer().analyze("我想深入了解注意力机制的推导过程和原理")
    assert state.label == "curious"
    assert state.curiosity_score >= 0.35
    assert state.strategy == "deepen"


def test_repeated_confusion_switches_to_step_by_step():
    state = analyzer().analyze("还是没听懂", history=[turn("confused")])
    assert state.label == "confused"
    assert state.repeat_confusion == 2
    assert state.strategy == "step_by_step"


def test_neutral_turn_breaks_confusion_streak():
    state = analyzer().analyze("还是没听懂", history=[turn("confused"), turn("neutral")])
    assert state.repeat_confusion == 1
    assert state.strategy == "clarify"


def test_strong_confusion_also_gets_step_by_step():
    state = analyzer().analyze("完全不懂，看不明白，彻底糊涂了")
    assert state.confusion_score >= 0.75
    assert state.strategy == "step_by_step"


def test_longest_cue_not_double_counted():
    # “看不懂”里包含“不懂”，按最长匹配只算一次
    state = analyzer().analyze("看不懂")
    assert state.signals.count("看不懂") == 1
    assert state.signals.count("不懂") == 0


def test_hybrid_falls_back_to_rule_when_llm_unavailable():
    # hybrid 下模糊消息会尝试大模型复核；没有可用 Key 时回落规则结果
    state = analyzer("hybrid").analyze("还是有点乱")
    assert state.source == "rule"
    assert state.label == "neutral"
    assert state.confusion_score >= 0.2


def test_hybrid_uses_llm_refinement_for_ambiguous_message():
    a = analyzer("hybrid")
    content = (
        '{"label":"confused","confusion_score":0.55,"frustration_score":0.1,'
        '"curiosity_score":0.0,"reason":"学生说他没跟上"}'
    )
    fake_completions = SimpleNamespace(
        create=lambda **kwargs: SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content=content))]
        )
    )
    a._llm_client = SimpleNamespace(chat=SimpleNamespace(completions=fake_completions))

    state = a.analyze("还是有点乱")
    assert state.source == "llm"
    assert state.label == "confused"
    assert state.confusion_score == 0.55
    assert state.strategy == "clarify"
    assert state.reason == "学生说他没跟上"


def test_llm_garbage_output_falls_back_to_rule():
    a = analyzer("llm")
    fake_completions = SimpleNamespace(
        create=lambda **kwargs: SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content="我觉得是困惑"))]
        )
    )
    a._llm_client = SimpleNamespace(chat=SimpleNamespace(completions=fake_completions))

    state = a.analyze("我没听懂")
    assert state.source == "rule"
    assert state.label == "confused"
