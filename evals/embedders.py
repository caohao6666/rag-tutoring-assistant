"""评测用向量化器。

- HashingEmbedder：完全离线的字符 n-gram 哈希向量，保证评测可复现、无需 API Key。
- OpenAIEmbedder：复用应用配置调用真实 embedding 接口，用于对比线上效果。
"""

from __future__ import annotations

import math
import re
import zlib
from typing import Iterable, List

from app.config import Settings

_CLEAN_RE = re.compile(r"[^0-9a-zA-Z\u4e00-\u9fff]+")


class HashingEmbedder:
    """字符 1~3-gram 频率哈希向量，L2 归一化。"""

    def __init__(self, dim: int = 1024) -> None:
        if dim <= 0:
            raise ValueError("dim 必须大于 0")
        self.dim = dim

    @staticmethod
    def _clean(text: str) -> str:
        return _CLEAN_RE.sub("", text or "").lower()

    def embed(self, texts: Iterable[str]) -> List[List[float]]:
        vectors: List[List[float]] = []
        for text in texts:
            cleaned = self._clean(text)
            counts: dict[int, int] = {}
            for n in (1, 2, 3):
                for i in range(0, len(cleaned) - n + 1):
                    gram = cleaned[i : i + n]
                    index = zlib.crc32(gram.encode("utf-8")) % self.dim
                    counts[index] = counts.get(index, 0) + 1

            vector = [0.0] * self.dim
            for index, count in counts.items():
                vector[index] = 1.0 + math.log(count)
            norm = math.sqrt(sum(v * v for v in vector))
            if norm > 0:
                vector = [v / norm for v in vector]
            vectors.append(vector)
        return vectors


class OpenAIEmbedder:
    """通过 OpenAI 兼容接口调用真实 embedding 模型。"""

    def __init__(self, settings: Settings) -> None:
        if not settings.effective_embedding_api_key:
            raise ValueError("使用 --embedder api 需要配置 EMBEDDING_API_KEY 或 DASHSCOPE_API_KEY")
        from app.llm_client import create_openai_client

        self._client = create_openai_client(
            api_key=settings.effective_embedding_api_key,
            base_url=settings.effective_embedding_base_url,
        )
        self.model = settings.embedding_model
        self.dim = settings.embedding_dim
        self.batch_size = max(1, settings.embedding_batch_size)

    def embed(self, texts: Iterable[str]) -> List[List[float]]:
        items = list(texts)
        result: List[List[float]] = []
        for start in range(0, len(items), self.batch_size):
            batch = items[start : start + self.batch_size]
            if not batch:
                continue
            response = self._client.embeddings.create(model=self.model, input=batch)
            data = sorted(response.data, key=lambda item: item.index)
            if len(data) != len(batch):
                raise RuntimeError(f"embedding 返回数量不一致: {len(data)} != {len(batch)}")
            for item in data:
                vector = [float(x) for x in item.embedding]
                if len(vector) != self.dim:
                    raise ValueError(f"embedding 维度不一致: {len(vector)} != {self.dim}")
                result.append(vector)
        return result
