"""SemEval-2014 Task 4 ABSA 数据读取。

支持读取训练集与 gold 测试集 XML，并把每个 aspectTerm 展开成一条独立样本：
(sentence text, aspect term, polarity)。
"""

from __future__ import annotations

import re
import xml.etree.ElementTree as ET
from dataclasses import asdict, dataclass
from pathlib import Path

LABELS = ("positive", "negative", "neutral", "conflict")


@dataclass(frozen=True)
class ABSAExample:
    example_id: str
    sentence_id: str
    text: str
    aspect: str
    label: str

    def to_dict(self) -> dict[str, str]:
        return asdict(self)


def parse_semeval_xml(path: str | Path) -> list[ABSAExample]:
    """解析 SemEval-2014 Task 4 XML，跳过缺少极性标注的 aspectTerm。"""
    tree = ET.parse(Path(path))
    examples: list[ABSAExample] = []
    for sentence in tree.getroot().findall("sentence"):
        sentence_id = sentence.get("id") or ""
        text_node = sentence.find("text")
        text = "".join(text_node.itertext()).strip() if text_node is not None else ""
        if not text:
            continue

        for index, term in enumerate(sentence.findall("./aspectTerms/aspectTerm")):
            aspect = (term.get("term") or "").strip()
            label = (term.get("polarity") or "").strip().lower()
            if not aspect or label not in LABELS:
                continue
            examples.append(
                ABSAExample(
                    example_id=f"{sentence_id}#{index}",
                    sentence_id=sentence_id,
                    text=text,
                    aspect=aspect,
                    label=label,
                )
            )
    return examples


def normalize_aspect(aspect: str) -> str:
    """把 aspect 归一化成用于匹配的字符串（小写、压缩空白、去边缘标点）。"""
    cleaned = re.sub(r"[^0-9a-zA-Z]+", " ", (aspect or "").lower()).strip()
    return re.sub(r"\s+", " ", cleaned)


def aspect_matches(query_aspect: str, candidate_aspect: str) -> bool:
    """两个 aspect 是否精确一致，或其中一个是另一个的完整词序列。"""
    query = normalize_aspect(query_aspect)
    candidate = normalize_aspect(candidate_aspect)
    if not query or not candidate:
        return False
    if query == candidate:
        return True
    return f" {query} " in f" {candidate} " or f" {candidate} " in f" {query} "
