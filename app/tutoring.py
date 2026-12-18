"""学习困惑感知答疑服务：把多轮会话、困惑识别、检索改写与教学策略串起来。"""

from __future__ import annotations

import re
import time
from dataclasses import asdict

from .config import Settings
from .learning_state import LearnerState, LearningStateAnalyzer
from .domain import AnswerResult
from .sessions import SessionRepository
from .rag import RagService

TUTOR_SYSTEM_PROMPT = """你是一名耐心的课程答疑助教。
请优先依据【参考资料】回答学生问题，并用 [编号] 标注引用来源（例如 [1]）。
只能引用【参考资料】中实际存在的编号，不得引用不存在的编号，也不得编造来源。
引用只以正文中的行内 [编号] 形式出现，不要在答案末尾另列“引用来源”“参考资料”或“参考文献”列表。
如果参考资料不足以回答，请明确说明“参考资料中未找到直接依据”，再视情况给出通用知识补充并标明这是推测。
回答使用中文，准确、友好，不要编造资料中不存在的内容。"""

STRATEGY_INSTRUCTIONS = {
    "normal": "学生状态正常，请直接、准确、简洁地回答问题。",
    "clarify": "学生可能没有完全理解。请先用一句话安抚并承认这个知识点容易混淆，再用更通俗的语言重新解释，给出一个具体例子，少用术语，最后用一句话总结要点。",
    "step_by_step": "学生已经连续表示困惑。请不要重复之前的解释方式：把问题拆成 2~4 个小步骤，每步一两句话并配一个类比或小例子；开头先简短安抚；最后提出 1 个简单的小问题帮助学生检查是否理解。",
    "encourage": "学生表现出挫败或焦虑。请先用一句话给予鼓励并让这种感受正常化，再降低难度、分步骤给出最核心的解释和一个最简例子，篇幅不要太长，最后提出一个可以立即尝试的小问题。",
    "deepen": "学生表现出进一步探索的兴趣。请在基于参考资料回答之后，补充背后的原理、适用条件或与相近概念的区别，并明确区分哪些来自参考资料、哪些是合理延伸。",
}

NO_HIT_TUTOR_ANSWER = (
    "知识库里暂时没有找到和这个问题直接相关的内容。你可以换个说法再问一次，"
    "或者确认一下相关课件 / 讲义是否已经上传到左侧知识库。"
)

_REFERENTIAL_CUES = (
    "这个", "那个", "这里", "这步", "它", "上一步", "刚才", "还是", "那",
    "没懂", "不懂", "没听懂", "没看懂", "再讲", "什么意思",
)
_ANAPHORA_CUES = (
    "这个", "那个", "这里", "这步", "这一步", "它", "上一步", "刚才", "上面", "前面", "你说的",
)
_FOLLOWUP_CUES = (
    "没懂", "不懂", "没听懂", "没看懂", "不明白", "没明白", "啥意思", "什么意思",
    "再讲", "重新讲", "换个说法", "举个例子", "详细一点", "展开讲讲", "再说一遍", "不太懂",
)
# 自带完整主题的短问句，如“什么是 RAG？”“Milvus 是什么？”“X 和 Y 有什么区别？”
_SELF_CONTAINED_PATTERNS = (
    re.compile(r"^(?:请问|请|简单|简单说)?(?:什么是|啥是|何为|解释一下|介绍一下|讲讲|说说|怎么理解)(.+)$"),
    re.compile(
        r"^(?:请问|请)?(.+?)(?:是什么|是啥|是什么意思|是啥意思|有何区别|有什么区别|区别是什么|"
        r"怎么用|如何使用|有哪些|包括哪些|的原理是什么|如何工作|怎么工作)$"
    ),
)


def _looks_self_contained(message: str) -> bool:
    """判断短消息是否已经自带明确主题（而非依赖上文的省略式追问）。

    这是保守的启发式：拿不准时回退到沿用锚点，不依赖额外模型调用。
    """
    text = message.strip().strip("？?。.!！")
    if not text:
        return False
    if any(cue in text for cue in _ANAPHORA_CUES):
        return False
    for pattern in _SELF_CONTAINED_PATTERNS:
        match = pattern.match(text)
        if not match:
            continue
        subject = match.group(1).strip()
        # 去掉“的/呢/吗”等尾巴后至少保留 2 个字符的主题；排除“什么意思”这种元话语
        if len(subject) >= 2 and subject not in {"什么", "啥", "怎么", "为什么", "这个", "那个"}:
            return True
    return False


def _anchor_topic(history: list[dict]) -> str | None:
    """确定当前对话的锚点主题。

    优先取最近一条「非困惑/挫败」的学生消息（中性提问或好奇追问），这样连续说“没懂”
    不会把检索主题带偏到上一条困惑消息；如果整个会话都在表达困惑，则回退到会话第一条
    学生消息，保证锚点始终是原始问题而不是“能再讲一遍吗”这类元话语。
    """
    first_user: str | None = None
    for turn in history:
        user = (turn.get("user") or "").strip()
        if user:
            first_user = user
            break

    for turn in reversed(history):
        user = (turn.get("user") or "").strip()
        if not user:
            continue
        state = turn.get("state") or {}
        label = state.get("label")
        # 兼容没有记录 state 的旧会话：当作普通提问参与锚定
        if label in {None, "neutral", "curious"}:
            return user
    return first_user


def rewrite_retrieval_query(message: str, history: list[dict]) -> str:
    """把省略式追问补全成可检索的查询。

    只有真正的指代/续问才拼当前对话的锚点主题；自带主题的短问句（如“什么是 RAG？”）
    不应被旧主题污染。判断使用保守启发式：显式指代词或纯续问词优先，
    其次是自带主题的问句模式，拿不准时保持旧行为沿用锚点。
    """
    message = message.strip()
    if not history:
        return message
    if any(cue in message for cue in _ANAPHORA_CUES):
        needs_context = True
    elif _looks_self_contained(message):
        return message
    else:
        needs_context = len(message) <= 14 or any(cue in message for cue in _REFERENTIAL_CUES + _FOLLOWUP_CUES)
    if not needs_context:
        return message

    anchor = _anchor_topic(history)
    if not anchor or anchor == message or message in anchor:
        return anchor or message
    return f"{anchor} {message}"


def _clip(text: str, limit: int) -> str:
    text = (text or "").strip()
    if limit <= 0 or len(text) <= limit:
        return text
    return text[: max(0, limit - 1)] + "…"


def build_dialogue_messages(
    history: list[dict],
    max_turns: int = 3,
    max_chars: int = 2400,
    anchor: str | None = None,
) -> list[dict]:
    """把最近若干轮历史整理成 LLM messages（只用于理解上下文，不参与检索）。

    - 只保留最近 max_turns 轮，并尽量包含锚点问题（如果它不在最近窗口里）。
    - 对单条内容做截断，并保证历史部分总字符数不超过 max_chars；
      超出时从最旧的轮次开始丢弃，最后再截断最新一轮内容。
    """
    if not history or max_turns <= 0 or max_chars <= 0:
        return []
    turns = [t for t in history if (t.get("user") or "").strip()]
    if not turns:
        return []
    selected = turns[-max_turns:]
    if anchor and not any((t.get("user") or "").strip() == anchor for t in selected):
        for turn in reversed(turns):
            if (turn.get("user") or "").strip() == anchor:
                selected = [turn, *selected]
                break

    def pair_for(turn: dict) -> list[dict]:
        user = _clip(turn.get("user") or "", 300)
        answer = _clip(turn.get("answer") or "", 600)
        pair: list[dict] = []
        if user:
            pair.append({"role": "user", "content": user})
        if answer:
            pair.append({"role": "assistant", "content": answer})
        return pair

    pairs = [pair for turn in selected for pair in pair_for(turn)]
    total = sum(len(m["content"]) for m in pairs)
    # 丢弃最旧的完整轮次（尽量保持 user/assistant 成对）
    while total > max_chars and len(pairs) > 2:
        removed = pairs[:2]
        pairs = pairs[2:]
        total -= sum(len(m["content"]) for m in removed)
    if total > max_chars:
        # 只有最后一轮仍超预算：先压缩 assistant，再压缩 user，始终至少保留 user 内容
        for index in range(len(pairs) - 1, -1, -1):
            if total <= max_chars:
                break
            overflow = total - max_chars
            msg = pairs[index]
            keep = max(0, len(msg["content"]) - overflow)
            if msg["role"] == "user" and index == len(pairs) - 1 and keep < 1:
                keep = 1
            msg["content"] = _clip(msg["content"], keep) if keep < len(msg["content"]) else msg["content"]
            total = sum(len(m["content"]) for m in pairs)
    return pairs


def build_tutor_prompt(state: LearnerState) -> str:
    instruction = STRATEGY_INSTRUCTIONS.get(state.strategy, STRATEGY_INSTRUCTIONS["normal"])
    return (
        f"{TUTOR_SYSTEM_PROMPT}\n\n"
        "【学生学习状态】\n"
        f"当前状态：{state.label_zh}（困惑度 {state.confusion_score:.2f}，"
        f"挫败度 {state.frustration_score:.2f}，好奇度 {state.curiosity_score:.2f}）\n"
        f"教学策略：{state.strategy_zh}\n"
        f"{instruction}"
    )


class TutoringService:
    def __init__(
        self,
        rag: RagService,
        analyzer: LearningStateAnalyzer,
        sessions: SessionRepository,
        settings: Settings,
    ) -> None:
        self.rag = rag
        self.analyzer = analyzer
        self.sessions = sessions
        self.settings = settings

    def chat(
        self,
        message: str,
        session_id: str | None = None,
        collection_name: str | None = None,
        k: int | None = None,
    ) -> dict:
        message = (message or "").strip()
        if not message:
            raise ValueError("消息不能为空")

        # 同一会话的“读取历史 -> 生成 -> 追加本轮”作为一个串行事务，
        # 避免并发请求各自基于旧快照写回、互相覆盖对话轮次。
        with self.sessions.transaction(session_id) as session:
            history = session["turns"]

            # 1) 识别学习状态 + 选择教学策略
            state = self.analyzer.analyze(message, history)

            # 2) 追问改写检索查询；困惑/挫败时多召回几个片段
            retrieval_query = rewrite_retrieval_query(message, history)
            base_k = int(k or self.settings.top_k)
            if state.label in {"confused", "frustrated"}:
                base_k += max(0, self.settings.confusion_k_boost)
            used_k = min(base_k, 20)

            # 3) 检索 + 按策略生成回答
            hits = self.rag.search(
                retrieval_query,
                collection_name=collection_name,
                k=used_k,
            )
            if not hits:
                result = AnswerResult(answer=NO_HIT_TUTOR_ANSWER, sources=[], scores=[], confidence=0.0)
            else:
                system_prompt = build_tutor_prompt(state)
                dialogue_history = build_dialogue_messages(
                    history,
                    max_turns=self.settings.dialogue_history_turns,
                    max_chars=self.settings.dialogue_history_max_chars,
                    anchor=_anchor_topic(history),
                )
                answer = self.rag.generate(
                    message,
                    hits,
                    system_prompt,
                    history=dialogue_history,
                )
                result = RagService.build_result(
                    answer,
                    hits,
                    metric=self.settings.similarity_metric,
                )

            # 4) 记录本轮对话（含状态与策略，供后续轮次判断“连续困惑”及评测使用）
            turn = {
                "user": message,
                "answer": result.answer,
                "state": asdict(state),
                "strategy": state.strategy,
                "retrieval_query": retrieval_query,
                "sources": result.sources,
                "confidence": result.confidence,
                "timestamp": time.time(),
            }
            self.sessions.append_turn(session, turn, assume_locked=True)
            turn_index = len(session["turns"])
            session_result = session["session_id"]

        return {
            "session_id": session_result,
            **result.to_dict(),
            "learner_state": asdict(state),
            "retrieval_query": retrieval_query,
            "used_k": used_k,
            "turn_index": turn_index,
        }

    def history(self, session_id: str) -> dict:
        session = self.sessions.get(session_id)
        if session is None:
            return {"session_id": session_id, "turns": []}
        return {"session_id": session["session_id"], "turns": session["turns"]}

    def reset(self, session_id: str) -> dict:
        return self.sessions.reset(session_id)
