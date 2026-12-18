"""学习困惑感知模块：识别学生的困惑 / 挫败 / 好奇状态，并给出对应的教学策略。

提供两种判定方式：
- rule：基于中文关键词线索的规则打分（快、可解释、可单测）
- llm ：调用大模型输出结构化 JSON 判定（能理解隐含情绪，但更慢、有成本）
- hybrid：先跑规则；规则分数落在模糊区间时再让大模型复核，否则直接用规则结果
"""

from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass, field

from openai import OpenAI

from .config import Settings
from .llm_client import create_openai_client

logger = logging.getLogger(__name__)

LABELS_ZH = {
    "confused": "困惑",
    "frustrated": "挫败",
    "curious": "好奇",
    "neutral": "中性",
}

STRATEGIES_ZH = {
    "normal": "常规解答",
    "clarify": "换种说法重讲 + 举例说明",
    "step_by_step": "分步拆解 + 类比 + 检查理解",
    "encourage": "情绪安抚 + 降低难度重讲",
    "deepen": "原理展开 + 延伸拓展",
}

# ---- 规则线索词表 ----
_CONFUSION_STRONG = (
    "没懂", "不懂", "不明白", "不理解", "没听懂", "没看懂", "看不懂", "听不懂",
    "搞不懂", "看不明白", "还是不会", "完全不会", "一头雾水", "懵", "糊涂",
)
_CONFUSION_MODERATE = (
    "没明白", "不太懂", "有点乱", "好乱", "绕", "啥意思", "什么意思",
    "还是有点", "重新讲", "再讲一遍", "再说一遍", "再说一次", "还是",
)
_FRUSTRATION_STRONG = (
    "好难", "太难", "崩溃", "烦死", "好烦", "焦虑", "学不会", "不想学",
    "放弃", "急死", "麻了", "受不了", "头大", "心态崩了",
)
_FRUSTRATION_MODERATE = ("烦", "唉", "哎", "好崩溃", "无语")
_CURIOSITY = (
    "深入", "推导", "原理", "展开", "详细", "本质", "区别", "联系",
    "举个例子", "举例", "拓展", "延伸", "再讲讲",
)
_CURIOSITY_WEAK = ("为什么", "怎么")

_LLM_STATE_PROMPT = """你是学习情绪与困惑识别模块。请判断学生在当前这句话中表现出的学习状态，只输出一个 JSON 对象，不要输出任何其它文字。
标签定义：
- confused：没理解、概念混淆、需要重新解释
- frustrated：挫败、焦虑、厌烦、想放弃
- curious：有探索兴趣，想深入了解原理或延伸
- neutral：普通提问
JSON 格式（三个分数取 0~1）：
{"label":"confused|frustrated|curious|neutral","confusion_score":0.0,"frustration_score":0.0,"curiosity_score":0.0,"reason":"不超过20个字的依据"}"""


@dataclass
class LearnerState:
    label: str = "neutral"
    label_zh: str = "中性"
    confusion_score: float = 0.0
    frustration_score: float = 0.0
    curiosity_score: float = 0.0
    signals: list[str] = field(default_factory=list)
    strategy: str = "normal"
    strategy_zh: str = "常规解答"
    repeat_confusion: int = 0
    source: str = "rule"
    reason: str = ""


def _match_cues(text: str, cues: tuple[str, ...]) -> list[str]:
    """按线索从长到短匹配并移除已命中片段，避免“看不懂”同时命中“不懂”造成重复计分。"""
    remaining = text
    hits: list[str] = []
    for cue in sorted(cues, key=len, reverse=True):
        if cue in remaining:
            hits.append(cue)
            remaining = remaining.replace(cue, " ")
    return hits


class LearningStateAnalyzer:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self._llm_client: OpenAI | None = None

    # ---------- 对外入口 ----------
    def analyze(
        self,
        message: str,
        history: list[dict] | None = None,
        turns_window: int | None = None,
    ) -> LearnerState:
        history = history or []
        message = (message or "").strip()
        if not message:
            raise ValueError("消息不能为空")

        state = self._rule_analyze(message)
        window = turns_window or self.settings.state_history_turns
        state.repeat_confusion = self._count_repeat(state, history[-window:])

        mode = self.settings.learner_state_mode
        uncertainty = state.confusion_score + state.frustration_score
        if mode == "llm" or (mode == "hybrid" and 0.15 <= uncertainty <= 0.6):
            refined = self._llm_analyze(message, history[-4:])
            if refined is not None:
                refined.repeat_confusion = state.repeat_confusion
                if not refined.signals:
                    refined.signals = state.signals
                refined.source = "llm"
                state = refined

        state.strategy, state.strategy_zh = self._decide_strategy(state)
        return state

    # ---------- 规则分析 ----------
    @staticmethod
    def _rule_analyze(message: str) -> LearnerState:
        strong = _match_cues(message, _CONFUSION_STRONG)
        moderate = _match_cues(message, _CONFUSION_MODERATE)
        confusion = 0.0
        if strong:
            confusion += 0.45 + 0.15 * (len(strong) - 1)
        confusion += 0.2 * len(moderate)
        confusion = round(min(1.0, confusion), 4)

        frust_strong = _match_cues(message, _FRUSTRATION_STRONG)
        frust_moderate = _match_cues(message, _FRUSTRATION_MODERATE)
        frustration = 0.0
        if frust_strong:
            frustration += 0.4 + 0.15 * (len(frust_strong) - 1)
        frustration += 0.1 * len(frust_moderate)
        frustration = round(min(1.0, frustration), 4)

        curious_hits = _match_cues(message, _CURIOSITY)
        curious_weak = _match_cues(message, _CURIOSITY_WEAK)
        curiosity = round(min(1.0, 0.2 * len(curious_hits) + 0.1 * len(curious_weak)), 4)

        if frustration >= 0.4:
            label = "frustrated"
        elif confusion >= 0.4:
            label = "confused"
        elif curiosity >= 0.35:
            label = "curious"
        else:
            label = "neutral"

        signals = strong + moderate + frust_strong + frust_moderate + curious_hits + curious_weak
        return LearnerState(
            label=label,
            label_zh=LABELS_ZH[label],
            confusion_score=confusion,
            frustration_score=frustration,
            curiosity_score=curiosity,
            signals=signals,
            source="rule",
            reason="命中线索：" + "、".join(signals[:5]) if signals else "",
        )

    @staticmethod
    def _count_repeat(state: LearnerState, recent_history: list[dict]) -> int:
        """统计截至当前这一轮的“连续困惑/挫败”轮数。"""
        if state.label not in {"confused", "frustrated"}:
            return 0
        count = 1
        for turn in reversed(recent_history):
            previous = (turn.get("state") or {}).get("label")
            if previous in {"confused", "frustrated"}:
                count += 1
            else:
                break
        return count

    @staticmethod
    def _decide_strategy(state: LearnerState) -> tuple[str, str]:
        if state.label == "frustrated":
            strategy = "encourage"
        elif state.label == "confused":
            strategy = "step_by_step" if (state.repeat_confusion >= 2 or state.confusion_score >= 0.75) else "clarify"
        elif state.label == "curious":
            strategy = "deepen"
        else:
            strategy = "normal"
        return strategy, STRATEGIES_ZH[strategy]

    # ---------- 大模型分析 ----------
    @property
    def llm_client(self) -> OpenAI:
        if self._llm_client is None:
            if not self.settings.effective_llm_api_key:
                raise RuntimeError("未配置 LLM_API_KEY（或 DASHSCOPE_API_KEY），请检查 .env 文件")
            self._llm_client = create_openai_client(
                api_key=self.settings.effective_llm_api_key,
                base_url=self.settings.effective_llm_base_url,
                timeout=self.settings.state_llm_timeout_seconds,
                max_retries=self.settings.state_llm_max_retries,
            )
        return self._llm_client

    def _llm_analyze(self, message: str, recent_history: list[dict]) -> LearnerState | None:
        """调用大模型复核，失败或输出不合法时返回 None（由调用方回落规则结果）。"""
        history_text = []
        for turn in recent_history[-3:]:
            user_text = str(turn.get("user", ""))[:80]
            answer_text = str(turn.get("answer", ""))[:100]
            history_text.append(f"学生：{user_text}\n助手：{answer_text}")
        prompt = ""
        if history_text:
            prompt += "最近对话：\n" + "\n---\n".join(history_text) + "\n\n"
        prompt += f"当前学生消息：{message}"

        try:
            response = self.llm_client.chat.completions.create(
                model=self.settings.llm_model,
                temperature=0.0,
                messages=[
                    {"role": "system", "content": _LLM_STATE_PROMPT},
                    {"role": "user", "content": prompt},
                ],
            )
            content = response.choices[0].message.content or ""
        except Exception as exc:  # noqa: BLE001 - 复核失败不应阻断答疑
            logger.warning("大模型困惑识别失败，回落规则结果: %s", exc)
            return None

        data = self._parse_json(content)
        if not isinstance(data, dict):
            return None
        label = str(data.get("label", "")).strip().lower()
        if label not in LABELS_ZH:
            return None
        try:
            confusion = min(1.0, max(0.0, float(data.get("confusion_score", 0.0))))
            frustration = min(1.0, max(0.0, float(data.get("frustration_score", 0.0))))
            curiosity = min(1.0, max(0.0, float(data.get("curiosity_score", 0.0))))
        except (TypeError, ValueError):
            return None
        return LearnerState(
            label=label,
            label_zh=LABELS_ZH[label],
            confusion_score=round(confusion, 4),
            frustration_score=round(frustration, 4),
            curiosity_score=round(curiosity, 4),
            signals=[],
            source="llm",
            reason=str(data.get("reason", ""))[:40],
        )

    @staticmethod
    def _parse_json(content: str):
        match = re.search(r"\{.*?\}", content, flags=re.S)
        if not match:
            return None
        try:
            return json.loads(match.group(0))
        except json.JSONDecodeError:
            return None
