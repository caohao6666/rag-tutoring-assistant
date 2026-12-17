"""ABSA 提示词构造与输出解析。"""

from __future__ import annotations

import re

from .data import ABSAExample, LABELS

SYSTEM_PROMPT = """You are a strict aspect-based sentiment analysis classifier.
Classify the sentiment of the target review towards the specified aspect.
Choose exactly one label from: positive, negative, neutral, conflict.
Reference examples may be provided; use them only as guidance and do not copy their labels blindly.
Output only one lowercase label, with no explanation or punctuation."""

SYSTEM_PROMPT_UNLABELED = """You are a strict aspect-based sentiment analysis classifier.
Classify the sentiment of the target review towards the specified aspect.
Choose exactly one label from: positive, negative, neutral, conflict.
Unlabeled reference examples may be provided as context; they do not contain sentiment answers.
Decide the target sentiment from the target review itself.
Output only one lowercase label, with no explanation or punctuation."""

_GUARD_NOTE = (
    "Retrieved reference examples come from other reviews. Their aspect and "
    "context may differ from the target; their sentiment labels may also be "
    "wrong for the target review. Predict the target sentiment based ONLY on "
    "the target review text and aspect, and ignore any reference labels that "
    "conflict with it."
)

_LABEL_RE = re.compile(r"\b(positive|negative|neutral|conflict)\b", re.IGNORECASE)


def build_messages(
    text: str,
    aspect: str,
    references: list[ABSAExample] | None = None,
    include_labels: bool = True,
    guard_references: bool = False,
) -> list[dict[str, str]]:
    """构造 chat messages；references 为空时即 No-RAG 设置。"""
    system_prompt = SYSTEM_PROMPT if include_labels else SYSTEM_PROMPT_UNLABELED
    if guard_references:
        system_prompt = f"{system_prompt}\n{_GUARD_NOTE}"

    lines = [f"Target review: {text}", f"Target aspect: {aspect}"]
    if references:
        lines.append("")
        lines.append("Reference examples:" if include_labels else "Reference examples (unlabeled):")
        for index, example in enumerate(references, start=1):
            if include_labels:
                lines.append(
                    f"[{index}] Review: {example.text}\n"
                    f"Aspect: {example.aspect}\n"
                    f"Sentiment: {example.label}"
                )
            else:
                lines.append(
                    f"[{index}] Review: {example.text}\n"
                    f"Aspect: {example.aspect}"
                )
    lines.append("")
    lines.append("Target sentiment:")
    return [
        {"role": "system", "content": system_prompt},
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
