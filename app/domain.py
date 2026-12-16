"""领域数据模型。"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field


@dataclass
class Document:
    page_content: str
    metadata: dict = field(default_factory=dict)


@dataclass
class AnswerResult:
    answer: str
    sources: list[dict] = field(default_factory=list)
    scores: list[float] = field(default_factory=list)
    confidence: float = 0.0

    def to_dict(self) -> dict:
        return asdict(self)
