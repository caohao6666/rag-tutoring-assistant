"""RAG 服务：检索、阈值过滤、上下文拼接与回答生成。"""

from __future__ import annotations

import math
import re

from openai import OpenAI

from .config import Settings
from .domain import AnswerResult
from .llm_client import create_openai_client
from .vector_index import MilvusVectorIndex

RAG_SYSTEM_PROMPT = """你是一个严谨的知识库问答助手。
请严格依据【参考资料】回答用户问题，并在相应句子后用 [编号] 标注引用来源（例如 [1]）。
只能引用【参考资料】中实际存在的编号，不得引用不存在的编号，也不得编造来源。
引用只以正文中的行内 [编号] 形式出现，不要在答案末尾另列“引用来源”“参考资料”或“参考文献”列表。
如果参考资料不足以回答问题，请先明确说明“参考资料中未找到直接依据”，再视情况给出通用知识补充，并标明这是推测。
回答要简洁、准确，使用中文。"""

NO_RESULT_ANSWER = "知识库中没有找到与这个问题足够相关的内容。可以尝试换一种问法，或先上传相关文档。"

_CITATION_RE = re.compile(r"\[(\d+)\]")
_REFERENCE_LINE_RE = re.compile(
    r"^(?:[-*•]\s*)?(?:\*\*)?\[(\d+)\](?:\*\*)?\s*"
    r"(?:引用来源|参考来源|参考资料|参考文献|来源|出处)\s*[:：]"
)
_REFERENCE_SECTION_RE = re.compile(
    r"^(?:[-*•]\s*)?(?:\*\*)?"
    r"(?:引用来源|参考来源|参考资料|参考文献|来源|出处)(?:\*\*)?\s*[:：]"
)
# 兼容 "## 参考资料"、"**参考来源：**" 这类独立标题行（标题后可以不跟冒号）
_REFERENCE_HEADING_RE = re.compile(
    r"^(?:#{1,6}\s*)?(?:[-*•]\s*)?(?:\*\*)?"
    r"(?:引用来源|参考来源|参考资料|参考文献|来源|出处)"
    r"(?:\*\*)?\s*[:：]?\s*$"
)
_REFERENCE_ENTRY_RE = re.compile(
    r"^\s*(?:(?:[-*•])\s+|(?:\[\d+\])\s*|\d+[.)、]\s+)\S"
)


def _strip_trailing_reference_block(lines: list[str]) -> list[str]:
    """移除答案末尾的引用来源区块（标题 + 连续列表），不影响正文列表。"""
    # 旧格式：一行 "[1] 引用来源：..." / "引用来源：..." 直接删尾部行
    while lines and (
        _REFERENCE_LINE_RE.match(lines[-1].strip())
        or _REFERENCE_SECTION_RE.match(lines[-1].strip())
    ):
        lines.pop()
        while lines and not lines[-1].strip():
            lines.pop()

    # 新格式：末尾标题后跟 Markdown 列表 / 编号列表 / 缩进续行
    end = len(lines)
    while end > 0 and not lines[end - 1].strip():
        end -= 1
    h = end
    while h > 0:
        raw = lines[h - 1]
        stripped = raw.strip()
        if not stripped:
            h -= 1
            continue
        if _REFERENCE_HEADING_RE.match(stripped):
            # 标题以下仅允许参考资料条目或空行，否则不把它当尾部区块
            tail = lines[h:end]
            if all(
                (not ln.strip())
                or _REFERENCE_ENTRY_RE.match(ln)
                or _REFERENCE_LINE_RE.match(ln.strip())
                or (ln[:1].isspace() and bool(ln.strip()))
                for ln in tail
            ):
                return lines[: h - 1]
            break
        if _REFERENCE_ENTRY_RE.match(raw) or (raw[:1].isspace() and raw.strip()):
            h -= 1
            continue
        break
    return lines


def sanitize_answer_citations(answer: str, source_count: int) -> str:
    """清理模型输出中的非法引用编号与尾部重复的来源列表。

    模型偶尔会引用不存在的片段编号，或在正文后追加“引用来源：[1]”列表。
    这里只保留 1..source_count 范围内的行内引用；超过 2 位无法对应到
    实际片段时移除，避免前端展示与实际来源不一致。
    """
    lines = (answer or "").splitlines()
    while lines and not lines[-1].strip():
        lines.pop()
    # 只移除答案末尾的引用来源区块，避免误删正文中间的正常内容
    lines = _strip_trailing_reference_block(lines)
    while lines and not lines[-1].strip():
        lines.pop()

    cleaned = "\n".join(lines)

    def _replace_citation(match: re.Match[str]) -> str:
        number = int(match.group(1))
        return match.group(0) if 1 <= number <= source_count else ""

    cleaned = _CITATION_RE.sub(_replace_citation, cleaned)
    cleaned = re.sub(r"[ \t]+([，。！？；：、,.!?;:])", r"\1", cleaned)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    return cleaned.strip()


class RagService:
    """封装检索、阈值过滤与问答生成逻辑。"""

    def __init__(self, index: MilvusVectorIndex, settings: Settings) -> None:
        self.index = index
        self.settings = settings
        self._llm_client: OpenAI | None = None

    @property
    def llm_client(self) -> OpenAI:
        if self._llm_client is None:
            if not self.settings.effective_llm_api_key:
                raise RuntimeError("未配置 LLM_API_KEY（或 DASHSCOPE_API_KEY），请检查 .env 文件")
            self._llm_client = create_openai_client(
                api_key=self.settings.effective_llm_api_key,
                base_url=self.settings.effective_llm_base_url,
                timeout=self.settings.llm_timeout_seconds,
                max_retries=self.settings.llm_max_retries,
            )
        return self._llm_client

    def search(
        self,
        query: str,
        collection_name: str | None = None,
        k: int | None = None,
    ) -> list[dict]:
        """向量检索并过滤低相关度片段。

        注意：阈值方向取决于相似度度量。本项目默认使用 COSINE（分数越大越相似），
        因此保留 score >= score_threshold 的结果；若改用 L2 距离需要反转比较方向。
        """
        query = (query or "").strip()
        if not query:
            raise ValueError("查询内容不能为空")

        hits = self.index.search(
            query=query,
            k=k or self.settings.top_k,
            collection_name=collection_name,
        )
        if self.settings.similarity_metric == "L2":
            return [h for h in hits if h["score"] <= self.settings.score_threshold]
        return [h for h in hits if h["score"] >= self.settings.score_threshold]

    def answer(
        self,
        question: str,
        collection_name: str | None = None,
        k: int | None = None,
    ) -> AnswerResult:
        """完整 RAG 问答流程。"""
        hits = self.search(question, collection_name=collection_name, k=k)
        if not hits:
            return AnswerResult(answer=NO_RESULT_ANSWER, sources=[], scores=[], confidence=0.0)

        answer = self._generate_answer(question, hits)
        return self.build_result(answer, hits, metric=self.settings.similarity_metric)

    def generate(
        self,
        question: str,
        hits: list[dict],
        system_prompt: str,
        history: list[dict] | None = None,
    ) -> str:
        """使用自定义 system prompt 基于给定片段生成回答（供困惑感知导师模块复用）。"""
        if history:
            return self._call_llm(question, hits, system_prompt, history=history)
        return self._call_llm(question, hits, system_prompt)

    @staticmethod
    def score_to_confidence(score: float, metric: str = "COSINE") -> float:
        """把不同度量的原始分数换算到 [0,1] 的启发式置信分（不是校准概率）。

        - COSINE：余弦相似度截断到 [0,1]
        - IP：无上界的点积经 tanh 平滑映射到 [0,1]
        - L2：欧氏距离经 exp(-distance) 映射，距离越小越大
        """
        score = float(score)
        metric = (metric or "COSINE").upper()
        if metric == "L2":
            value = math.exp(-max(0.0, score))
        elif metric == "IP":
            value = 0.5 * (math.tanh(score) + 1.0)
        else:
            value = score
        return min(1.0, max(0.0, value))

    @staticmethod
    def build_result(
        answer: str,
        hits: list[dict],
        metric: str = "COSINE",
    ) -> AnswerResult:
        answer = sanitize_answer_citations(answer, len(hits))
        scores = [round(float(h["score"]), 4) for h in hits]
        confidence = round(
            sum(RagService.score_to_confidence(score, metric) for score in scores) / len(scores),
            4,
        )
        sources = [
            {
                "source": h["source"],
                "page": h.get("page", 0),
                "chunk_index": h.get("chunk_index", 0),
                "sheet": h.get("sheet", ""),
                "row": h.get("row", ""),
                "score": round(float(h["score"]), 4),
                "snippet": h["text"][:200],
            }
            for h in hits
        ]
        return AnswerResult(answer=answer, sources=sources, scores=scores, confidence=confidence)

    def _build_context(self, hits: list[dict]) -> str:
        blocks: list[str] = []
        for i, h in enumerate(hits, start=1):
            location_parts: list[str] = []
            if h.get("page"):
                location_parts.append(f"第 {h['page']} 页")
            if h.get("sheet"):
                location_parts.append(f"工作表 {h['sheet']}")
            if h.get("row") not in (None, ""):
                location_parts.append(f"第 {h['row']} 行")
            location = " / ".join(location_parts) or f"片段 {h.get('chunk_index', 0)}"
            blocks.append(f"[{i}] 来源: {h['source']}（{location}）\n{h['text']}")
        return "\n\n".join(blocks)

    def _generate_answer(self, question: str, hits: list[dict]) -> str:
        return self._call_llm(question, hits, RAG_SYSTEM_PROMPT)

    def _call_llm(
        self,
        question: str,
        hits: list[dict],
        system_prompt: str,
        history: list[dict] | None = None,
    ) -> str:
        messages: list[dict] = [{"role": "system", "content": system_prompt}]
        if history:
            messages.append(
                {
                    "role": "system",
                    "content": "【历史对话】以下是同一会话中最近的师生对话，仅用于理解当前追问和保持讲解连贯。回答仍必须以本轮【参考资料】为准，不得把历史回答当作新的资料依据。",
                }
            )
            messages.extend(history)
        final_prompt = f"【参考资料】\n{self._build_context(hits)}\n\n【问题】\n{question}"
        if history:
            # 明确的当前问题放在最后，避免模型把历史里的旧问题当成当前任务
            final_prompt += "\n\n请只回答最后一个【问题】。"
        messages.append({"role": "user", "content": final_prompt})
        response = self.llm_client.chat.completions.create(
            model=self.settings.llm_model,
            temperature=self.settings.llm_temperature,
            messages=messages,
        )
        return response.choices[0].message.content or ""
