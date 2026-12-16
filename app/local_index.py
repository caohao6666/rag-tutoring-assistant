"""本地向量索引：不需要 Docker / Milvus，向量数据保存在 data/local_store/*.json。

继承 MilvusVectorIndex 并覆盖存储相关方法，暴露相同接口。适合在没装 Docker 的电脑上
先把整条 RAG 链路跑通；装好 Docker 后把 .env 里的 VECTOR_BACKEND 改回 milvus 即可切换。
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .config import Settings
from .domain import Document
from .vector_index import CollectionNotFoundError, MilvusVectorIndex


class LocalVectorIndex(MilvusVectorIndex):
    def __init__(self, settings: Settings) -> None:
        super().__init__(settings)
        self.store_dir = Path(settings.local_store_dir)
        self.store_dir.mkdir(parents=True, exist_ok=True)

    # ---------- 文件读写 ----------
    def _path(self, name: str) -> Path:
        return self.store_dir / f"{name}.json"

    def _load(self, name: str) -> dict:
        path = self._path(name)
        if not path.exists():
            raise CollectionNotFoundError(f"集合不存在: {name}，请先上传文档")
        with path.open("r", encoding="utf-8") as f:
            return json.load(f)

    def _save(self, name: str, data: dict) -> None:
        path = self._path(name)
        tmp = path.with_suffix(".json.tmp")
        with tmp.open("w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False)
        tmp.replace(path)

    # ---------- 覆盖父类中依赖 Milvus 的操作 ----------
    def ensure(self, collection_name: str | None = None, create: bool = True) -> str:
        name = self._validate_name(collection_name or self.settings.collection_name)
        if not self._path(name).exists():
            if not create:
                raise CollectionNotFoundError(f"集合不存在: {name}，请先上传文档")
            self._save(name, {"next_id": 1, "records": []})
        return name

    def describe(self, collection_name: str | None = None) -> dict:
        name = self._validate_name(collection_name or self.settings.collection_name)
        records = self._load(name)["records"]
        return {
            "collection": name,
            "row_count": len(records),
            "sources": sorted({r["source"] for r in records if r.get("source")}),
            "similarity_metric": self.settings.similarity_metric,
            "embedding_model": self.settings.embedding_model,
            "embedding_dim": self.settings.embedding_dim,
            "chunk_size": self.settings.chunk_size,
            "chunk_overlap": self.settings.chunk_overlap,
            "backend": "local",
        }

    def clear(self, collection_name: str | None = None) -> dict:
        name = self._validate_name(collection_name or self.settings.collection_name)
        self._load(name)  # 集合不存在时抛出 CollectionNotFoundError
        self._save(name, {"next_id": 1, "records": []})
        return {"collection": name, "cleared": True}

    def add_chunks(self, chunks: list[Document], collection_name: str | None = None) -> int:
        name = self.ensure(collection_name)
        if not chunks:
            return 0
        data = self._load(name)
        vectors = self.embed_texts([d.page_content for d in chunks])
        for doc, vec in zip(chunks, vectors):
            data["records"].append(
                {
                    "id": data["next_id"],
                    "doc_id": str(doc.metadata.get("doc_id", "")),
                    "source": str(doc.metadata.get("source", "")),
                    "page": int(doc.metadata.get("page", 0) or 0),
                    "chunk_index": int(doc.metadata.get("chunk_index", 0) or 0),
                    "text": doc.page_content[:8000],
                    "embedding": [float(x) for x in vec],
                }
            )
            data["next_id"] += 1
        self._save(name, data)
        return len(chunks)

    def has_source(self, source: str, collection_name: str | None = None) -> bool:
        name = self._validate_name(collection_name or self.settings.collection_name)
        if not self._path(name).exists():
            return False
        return any(r.get("source") == source for r in self._load(name)["records"])

    def delete_source(self, source: str, collection_name: str | None = None) -> None:
        name = self._validate_name(collection_name or self.settings.collection_name)
        data = self._load(name)
        data["records"] = [r for r in data["records"] if r.get("source") != source]
        self._save(name, data)

    def search(self, query: str, k: int | None = None, collection_name: str | None = None) -> list[dict]:
        name = self._validate_name(collection_name or self.settings.collection_name)
        records = self._load(name)["records"]
        if not records:
            return []

        query_vec = np.asarray(self.embed_texts([query])[0], dtype=np.float32)
        matrix = np.asarray([r["embedding"] for r in records], dtype=np.float32)
        metric = self.settings.similarity_metric
        if metric == "L2":
            scores = np.linalg.norm(matrix - query_vec, axis=1)  # 越小越相似
            order = np.argsort(scores)
        else:
            q = query_vec / (np.linalg.norm(query_vec) + 1e-12)
            m = matrix / (np.linalg.norm(matrix, axis=1, keepdims=True) + 1e-12)
            scores = m @ q  # COSINE / IP 越大越相似
            order = np.argsort(-scores)

        limit = int(k or self.settings.top_k)
        results: list[dict] = []
        for idx in order[:limit]:
            r = records[int(idx)]
            results.append(
                {
                    "text": r.get("text", ""),
                    "source": r.get("source", ""),
                    "doc_id": r.get("doc_id", ""),
                    "page": int(r.get("page", 0) or 0),
                    "chunk_index": int(r.get("chunk_index", 0) or 0),
                    "score": float(scores[int(idx)]),
                }
            )
        return results


def create_index(settings: Settings) -> MilvusVectorIndex:
    """按 VECTOR_BACKEND 配置创建对应的向量索引。"""
    if settings.vector_backend == "local":
        return LocalVectorIndex(settings)
    return MilvusVectorIndex(settings)
