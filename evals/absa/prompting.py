"""ABSA 提示词构造与输出解析。"""

from __future__ import annotations

import re

from .data import ABSAExample, LABELS

SYSTEM_PROMPT = """You are a strict aspect-based sentiment analysis classifier.
Classify the sentiment of the target review towards the specified aspect.
Choose exactly one label from: positive, negative, neutral, conflict.
Reference examples may be provided; use them only as guidance and do not copy their labels blindly.
Output only one lowercase label, with no explanation or punctuation."""

_LABEL_RE = re.compile(r"\b(positive|negative|neutral|conflict)\b", re.IGNORECASE)


def build_messages(
    text: str,
    aspect: str,
    references: list[ABSAExample] | None = None,
) -> list[dict[str, str]]:
    """构造 chat messages；references 为空时即 No-RAG 设置。"""
    lines = [f"Target review: {text}", f"Target aspect: {aspect}"]
    if references:
        lines.append("")
        lines.append("Reference examples:")
        for index, example in enumerate(references, start=1):
            lines.append(
                f"[{index}] Review: {example.text}\n"
                f"Aspect: {example.aspect}\n"
                f"Sentiment: {example.label}"
            )
    lines.append("")
    lines.append("Target sentiment:")
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": "\n".join(lines)},
    ]


def parse_prediction(raw: str) -> str:
    """从模型输出中解析情感标签；无法解析时返回 invalid。"""
    match = _LABEL_RE.search(raw or "")
    return match.group(1).lower() if match else "invalid"


def format_reference(example: ABSAExample) -> str:
    return f"{example.text} || {example.aspect} || {example.label}"


def valid_labels() -> tuple[str, ...]:
    return LABELS
