"""非标签知识构造：把训练集文本统计成 aspect 级观点词知识卡。

这里的“非标签知识”有两层含义：
1. 推理阶段不向模型展示带情感标签的完整参考评论；
2. 知识卡本身也不使用训练集的情感标签构造，只统计训练文本中
   aspect 邻域内出现的观点词，并用公开观点词典（Bing Liu Opinion Lexicon）
   判断词级极性。
"""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from .data import ABSAExample, aspect_matches, normalize_aspect
from .retrieval import tokenize

HERE = Path(__file__).resolve().parent
DEFAULT_LEXICON_DIR = HERE / "data" / "opinion_lexicon"

_STOPWORDS = frozenset(
    """
    a about above after again against all also am an and any are aren't as at be because
    been before being below between both but by can cannot could couldn't did didn't do
    does doesn't doing don't down during each even ever few for from further get got had
    hadn't has hasn't have haven't having he her here hers herself him himself his how i if
    in into is isn't it its itself just like lot lots make made many me more most much
    mustn't my myself never no nor not of off on once one only or other ought our ours
    ourselves out over own place places quite really restaurant restaurants same shan't she
    should shouldn't so some such than that the their theirs them themselves then there
    these they this those through time times to too try tried two under until up very visit
    visited was wasn't we well went were weren't what when where which while who whom why
    will with won't would wouldn't you your yours yourself yourselves food service staff
    menu price prices meal dinner lunch experience ambiance ambience
    """.split()
)


@dataclass(frozen=True)
class OpinionEntry:
    aspect: str
    word: str
    polarity: str  # positive / negative
    support: int
    confidence: float


@dataclass(frozen=True)
class OpinionKnowledgeBase:
    entries: tuple[OpinionEntry, ...]
    global_entries: tuple[OpinionEntry, ...]
    aspects: tuple[str, ...]

    def lookup(
        self, aspect: str, max_words_per_polarity: int = 6
    ) -> tuple[dict[str, list[str]], str]:
        """查询 aspect 的观点词线索，返回 ({positive: [...], negative: [...]}, source)。"""
        matched = [
            entry
            for aspect_key, items in self._by_aspect().items()
            if aspect_matches(aspect, aspect_key)
            for entry in items
        ]
        source = "aspect"
        if not matched:
            matched = list(self.global_entries)
            source = "global"

        result: dict[str, list[str]] = {"positive": [], "negative": []}
        for entry in sorted(
            matched, key=lambda item: (-item.support, -item.confidence, item.word)
        ):
            bucket = result.setdefault(entry.polarity, [])
            if entry.word not in bucket and len(bucket) < max_words_per_polarity:
                bucket.append(entry.word)

        if not any(result.values()):
            source = "empty"
        return result, source

    def _by_aspect(self) -> dict[str, list[OpinionEntry]]:
        grouped: dict[str, list[OpinionEntry]] = defaultdict(list)
        for entry in self.entries:
            grouped[normalize_aspect(entry.aspect)].append(entry)
        return grouped


@lru_cache(maxsize=4)
def load_opinion_lexicon(lexicon_dir: str | None = None) -> dict[str, str]:
    """读取 Bing Liu Opinion Lexicon，返回 word -> positive/negative。"""
    base = Path(lexicon_dir) if lexicon_dir else DEFAULT_LEXICON_DIR
    result: dict[str, str] = {}
    for filename, polarity in (
        ("positive-words.txt", "positive"),
        ("negative-words.txt", "negative"),
    ):
        path = base / filename
        if not path.exists():
            continue
        for line in path.read_text(encoding="latin-1").splitlines():
            word = line.strip().lower()
            if not word or word.startswith(";"):
                continue
            result.setdefault(word, polarity)
    return result


def _candidate_words(
    text_tokens: list[str], aspect_tokens: list[str], window: int
) -> list[str]:
    """取 aspect 出现位置左右 window 个 token 内的候选词（不含 aspect 本身）。"""
    if not aspect_tokens or not text_tokens:
        return []

    center_start = -1
    center_end = -1
    n = len(aspect_tokens)
    for index in range(len(text_tokens) - n + 1):
        if text_tokens[index : index + n] == aspect_tokens:
            center_start, center_end = index, index + n
            break
    if center_start < 0:
        # 允许 aspect 是句子中的子串时退化为按首个 aspect token 定位
        for index, token in enumerate(text_tokens):
            if token in aspect_tokens:
                center_start, center_end = index, index + 1
                break
    if center_start < 0:
        return []

    start = max(0, center_start - window)
    end = min(len(text_tokens), center_end + window)
    candidates = text_tokens[start:center_start] + text_tokens[center_end:end]
    aspect_set = set(aspect_tokens)
    return [
        word
        for word in candidates
        if len(word) >= 3 and word.isalpha() and word not in _STOPWORDS and word not in aspect_set
    ]


def build_opinion_knowledge(
    examples: list[ABSAExample],
    *,
    lexicon_dir: str | None = None,
    min_support: int = 2,
    window: int = 6,
    max_words_per_polarity: int = 8,
) -> OpinionKnowledgeBase:
    """从训练文本统计 aspect 邻域观点词，用公开词典确定词级极性（不使用样本标签）。"""
    lexicon = load_opinion_lexicon(lexicon_dir)
    if not lexicon:
        raise RuntimeError(
            "未找到观点词典，请确认 evals/absa/data/opinion_lexicon/ 下存在 "
            "positive-words.txt 与 negative-words.txt"
        )

    statistics: dict[tuple[str, str], int] = Counter()
    display_aspect: dict[str, str] = {}

    for example in examples:
        aspect_key = normalize_aspect(example.aspect)
        if not aspect_key:
            continue
        display_aspect.setdefault(aspect_key, example.aspect)
        candidates = _candidate_words(
            tokenize(example.text), tokenize(example.aspect), window
        )
        for word in set(candidates):
            if word in lexicon:
                statistics[(aspect_key, word)] += 1

    entries: list[OpinionEntry] = []
    global_stats: Counter[tuple[str, str]] = Counter()
    for (aspect_key, word), support in statistics.items():
        if support < min_support:
            continue
        polarity = lexicon[word]
        entries.append(
            OpinionEntry(
                aspect=display_aspect[aspect_key],
                word=word,
                polarity=polarity,
                support=support,
                confidence=1.0,
            )
        )
        global_stats[(word, polarity)] += support

    # 按 aspect + 极性截断，避免单个方面词知识卡过长
    by_aspect: dict[str, dict[str, list[OpinionEntry]]] = defaultdict(
        lambda: {"positive": [], "negative": []}
    )
    for entry in entries:
        by_aspect[normalize_aspect(entry.aspect)][entry.polarity].append(entry)
    kept: list[OpinionEntry] = []
    for buckets in by_aspect.values():
        for polarity_items in buckets.values():
            polarity_items.sort(
                key=lambda item: (-item.support, item.word)
            )
            kept.extend(polarity_items[:max_words_per_polarity])
    kept.sort(
        key=lambda item: (normalize_aspect(item.aspect), item.polarity, -item.support, item.word)
    )

    global_entries: list[OpinionEntry] = []
    for (word, polarity), support in global_stats.items():
        if support < min_support:
            continue
        global_entries.append(
            OpinionEntry(
                aspect="*",
                word=word,
                polarity=polarity,
                support=support,
                confidence=1.0,
            )
        )
    global_entries.sort(key=lambda item: (-item.support, item.word))

    return OpinionKnowledgeBase(
        entries=tuple(kept),
        global_entries=tuple(global_entries),
        aspects=tuple(sorted(display_aspect.values())),
    )
