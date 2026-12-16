"""ABSA 知识检索与过滤（纯 Python BM25，离线可复现）。"""

from __future__ import annotations

import math
import re
from collections import Counter, defaultdict
from dataclasses import dataclass

from .data import ABSAExample, aspect_matches

_TOKEN_RE = re.compile(r"[a-z0-9]+")


def tokenize(text: str) -> list[str]:
    return _TOKEN_RE.findall((text or "").lower())


@dataclass(frozen=True)
class RetrievedExample:
    example: ABSAExample
    score: float


class BM25Index:
    """以 (review + aspect) 为文档的轻量 BM25 检索器。"""

    def __init__(self, examples: list[ABSAExample], k1: float = 1.5, b: float = 0.75) -> None:
        self.examples = list(examples)
        self.k1 = k1
        self.b = b
        self._postings: dict[str, list[tuple[int, int]]] = defaultdict(list)
        self._doc_lengths: list[int] = []

        for doc_id, example in enumerate(self.examples):
            tokens = tokenize(f"{example.text} {example.aspect}")
            self._doc_lengths.append(len(tokens))
            for token, freq in Counter(tokens).items():
                self._postings[token].append((doc_id, freq))

        self._num_docs = len(self.examples)
        self._avgdl = (
            sum(self._doc_lengths) / self._num_docs if self._num_docs else 0.0
        )
        self._idf = {
            token: math.log(
                1.0
                + (self._num_docs - len(posting) + 0.5)
                / (len(posting) + 0.5)
            )
            for token, posting in self._postings.items()
        }

    def search(self, query_text: str, query_aspect: str, k: int = 5) -> list[RetrievedExample]:
        """检索与 (query_text, query_aspect) 最相似的训练样本。"""
        if k <= 0 or not self.examples:
            return []

        # aspect 重复一次，提高方面词匹配在检索中的权重
        query_tokens = tokenize(query_text) + tokenize(query_aspect) * 2
        if not query_tokens:
            return []

        scores: dict[int, float] = defaultdict(float)
        for token in query_tokens:
            postings = self._postings.get(token)
            if not postings:
                continue
            idf = self._idf[token]
            for doc_id, freq in postings:
                dl = self._doc_lengths[doc_id]
                denom = freq + self.k1 * (1.0 - self.b + self.b * dl / (self._avgdl or 1.0))
                scores[doc_id] += idf * (freq * (self.k1 + 1.0)) / denom

        ranked = sorted(scores.items(), key=lambda item: (-item[1], item[0]))
        return [
            RetrievedExample(example=self.examples[doc_id], score=round(score, 4))
            for doc_id, score in ranked[:k]
        ]


def filter_knowledge(
    candidates: list[RetrievedExample],
    query_aspect: str,
    relative_threshold: float = 0.6,
) -> list[RetrievedExample]:
    """过滤检索到的参考样本，减少与目标 aspect 无关或低相关的噪声。

    过滤规则分两步：
    1. 相对分数过滤：低于最高分 * relative_threshold 的候选被丢弃；
    2. aspect 一致性优先：如果剩余候选中存在与目标 aspect 匹配的样本，
       只保留这些样本；没有匹配时保留相对分数过滤后的结果作为兜底。
    """
    if not candidates:
        return []

    top_score = max(candidate.score for candidate in candidates)
    if top_score <= 0:
        return []

    kept = [
        candidate
        for candidate in candidates
        if candidate.score >= top_score * relative_threshold
    ]
    if not kept:
        kept = [candidates[0]]

    aspect_consistent = [
        candidate
        for candidate in kept
        if aspect_matches(query_aspect, candidate.example.aspect)
    ]
    return aspect_consistent or kept
