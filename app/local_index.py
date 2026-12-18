"""本地向量索引：不需要 Docker / Milvus，向量数据保存在 data/local_store/*.json。

继承 MilvusVectorIndex 并覆盖存储相关方法，暴露相同接口。适合在没装 Docker 的电脑上
先把整条 RAG 链路跑通；装好 Docker 后把 .env 里的 VECTOR_BACKEND 改回 milvus 即可切换。

并发模型：每个集合使用「进程内线程锁 + filelock 跨进程文件锁」串行化所有读改写；
写入使用同目录唯一临时文件 + os.replace 原子替换。锁文件 .<collection>.lock 会保留在
目录中（这是 filelock 的锁载体，不是数据临时文件）；同一台机器多进程/多线程可共享。
"""

from __future__ import annotations

import json
import os
import tempfile
import threading
from contextlib import contextmanager
from pathlib import Path

import numpy as np
from filelock import FileLock

from .config import Settings
from .domain import Document
from .vector_index import CollectionNotFoundError, MilvusVectorIndex


class LocalVectorIndex(MilvusVectorIndex):
    def __init__(self, settings: Settings) -> None:
        super().__init__(settings)
        self.store_dir = Path(settings.local_store_dir)
        self.store_dir.mkdir(parents=True, exist_ok=True)
        self._locks: dict[str, threading.RLock] = {}
        self._locks_guard = threading.Lock()

    # ---------- 锁与文件读写 ----------
    def _path(self, name: str) -> Path:
        return self.store_dir / f"{name}.json"

    def _thread_lock(self, name: str) -> threading.RLock:
        with self._locks_guard:
            return self._locks.setdefault(name, threading.RLock())

    @contextmanager
    def _locked(self, name: str):
        """同一集合的线程锁 + 文件锁。内部不要再嵌套调用会再次加锁的方法。"""
        name = self._validate_name(name)
        with self._thread_lock(name):
            with FileLock(str(self.store_dir / f".{name}.lock"), timeout=120):
                yield

    def _load_unlocked(self, name: str) -> dict:
        path = self._path(name)
        if not path.exists():
            raise CollectionNotFoundError(f"集合不存在: {name}，请先上传文档")
        with path.open("r", encoding="utf-8") as f:
            return json.load(f)

    def _save_unlocked(self, name: str, data: dict) -> None:
        """唯一临时文件写入 + fsync + 原子替换，失败时清理临时文件。"""
        path = self._path(name)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path: str | None = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="w",
                encoding="utf-8",
                dir=path.parent,
                prefix=f".{name}.",
                suffix=".tmp",
                delete=False,
            ) as f:
                tmp_path = f.name
                json.dump(data, f, ensure_ascii=False)
                f.flush()
                os.fsync(f.fileno())
            os.replace(tmp_path, path)
            tmp_path = None
        finally:
            if tmp_path:
                try:
                    os.unlink(tmp_path)
                except OSError:
                    pass

    def _ensure_unlocked(self, name: str) -> None:
        if not self._path(name).exists():
            self._save_unlocked(name, {"next_id": 1, "records": []})

    # ---------- 覆盖父类中依赖 Milvus 的操作 ----------
    def ensure(self, collection_name: str | None = None, create: bool = True) -> str:
        name = self._validate_name(collection_name or self.settings.collection_name)
        with self._locked(name):
            if not self._path(name).exists():
                if not create:
                    raise CollectionNotFoundError(f"集合不存在: {name}，请先上传文档")
                self._save_unlocked(name, {"next_id": 1, "records": []})
        return name

    @staticmethod
    def _describe_records(name: str, records: list[dict], settings: Settings) -> dict:
        return {
            "collection": name,
            "row_count": len(records),
            "sources": sorted({r["source"] for r in records if r.get("source")}),
            "similarity_metric": settings.similarity_metric,
            "embedding_model": settings.embedding_model,
            "embedding_dim": settings.embedding_dim,
            "chunk_size": settings.chunk_size,
            "chunk_overlap": settings.chunk_overlap,
            "backend": "local",
        }

    def describe(self, collection_name: str | None = None) -> dict:
        name = self._validate_name(collection_name or self.settings.collection_name)
        with self._locked(name):
            records = self._load_unlocked(name)["records"]
        return self._describe_records(name, records, self.settings)

    def clear(self, collection_name: str | None = None) -> dict:
        name = self._validate_name(collection_name or self.settings.collection_name)
        with self._locked(name):
            self._load_unlocked(name)  # 集合不存在时抛出 CollectionNotFoundError
            self._save_unlocked(name, {"next_id": 1, "records": []})
        return {"collection": name, "cleared": True}

    @staticmethod
    def _make_record(record_id: int, doc: Document, vec) -> dict:
        metadata = doc.metadata
        return {
            "id": record_id,
            "doc_id": str(metadata.get("doc_id", "")),
            "source": str(metadata.get("source", "")),
            "page": int(metadata.get("page", 0) or 0),
            "chunk_index": int(metadata.get("chunk_index", 0) or 0),
            "sheet": str(metadata.get("sheet", "")),
            "row": str(metadata.get("row", "")),
            "text": doc.page_content[:8000],
            "embedding": [float(x) for x in vec],
        }

    def add_chunks(
        self,
        chunks: list[Document],
        collection_name: str | None = None,
        vectors: list[list[float]] | None = None,
    ) -> int:
        name = self._validate_name(collection_name or self.settings.collection_name)
        with self._locked(name):
            self._ensure_unlocked(name)
            if not chunks:
                return 0
            data = self._load_unlocked(name)
            if vectors is None:
                vectors = self.embed_texts([d.page_content for d in chunks])
            if len(vectors) != len(chunks):
                raise ValueError("Embedding 返回数量与待写入片段数量不一致")
            for doc, vec in zip(chunks, vectors):
                data["records"].append(self._make_record(data["next_id"], doc, vec))
                data["next_id"] += 1
            self._save_unlocked(name, data)
            return len(chunks)

    def has_source(self, source: str, collection_name: str | None = None) -> bool:
        name = self._validate_name(collection_name or self.settings.collection_name)
        with self._locked(name):
            if not self._path(name).exists():
                return False
            return any(r.get("source") == source for r in self._load_unlocked(name)["records"])

    def delete_source(self, source: str, collection_name: str | None = None) -> None:
        name = self._validate_name(collection_name or self.settings.collection_name)
        with self._locked(name):
            data = self._load_unlocked(name)
            data["records"] = [r for r in data["records"] if r.get("source") != source]
            self._save_unlocked(name, data)

    def ingest_file(
        self,
        file_path: str | Path,
        collection_name: str | None = None,
        replace: bool = False,
        source_name: str | None = None,
    ) -> dict:
        """本地后端的原子覆盖更新：解析/切分/向量化全部成功后一次性替换版本。"""
        path = Path(file_path)
        if not path.exists():
            raise FileNotFoundError(f"文件不存在: {path}")
        name = self._validate_name(collection_name or self.settings.collection_name)
        source = source_name or path.name

        with self._locked(name):
            data = (
                self._load_unlocked(name)
                if self._path(name).exists()
                else {"next_id": 1, "records": []}
            )
            existed = any(r.get("source") == source for r in data["records"])
            if existed and not replace:
                return {
                    "success": True,
                    "skipped": True,
                    "reason": "同名文档已存在（传入 replace=True 可覆盖更新）",
                    "source": source,
                    "chunks": 0,
                    "collection": name,
                }

            # 旧数据此时尚未被修改；任何解析/切分/embedding 异常都会直接向上抛出。
            file_hash, chunks = self._prepare_chunks(path, source)
            vectors = self.embed_texts([d.page_content for d in chunks])
            if len(vectors) != len(chunks):
                raise ValueError("Embedding 返回数量与待写入片段数量不一致")
            if any(not vec for vec in vectors):
                raise ValueError("Embedding 返回了空向量")

            kept = [r for r in data["records"] if r.get("source") != source]
            next_id = int(data.get("next_id", 1) or 1)
            new_records: list[dict] = []
            for doc, vec in zip(chunks, vectors):
                new_records.append(self._make_record(next_id, doc, vec))
                next_id += 1
            new_data = {"next_id": next_id, "records": kept + new_records}
            self._save_unlocked(name, new_data)
            info = self._describe_records(name, new_data["records"], self.settings)

        return {
            "success": True,
            "skipped": False,
            "source": source,
            "file_hash": file_hash,
            "chunks": len(chunks),
            "collection": name,
            "row_count": info["row_count"],
        }

    def search(self, query: str, k: int | None = None, collection_name: str | None = None) -> list[dict]:
        name = self._validate_name(collection_name or self.settings.collection_name)
        with self._locked(name):
            records = list(self._load_unlocked(name)["records"])
        if not records:
            return []

        query_vec = np.asarray(self.embed_texts([query])[0], dtype=np.float32)
        matrix = np.asarray([r["embedding"] for r in records], dtype=np.float32)
        metric = self.settings.similarity_metric
        if metric == "L2":
            # 欧氏距离：越小越相似
            scores = np.linalg.norm(matrix - query_vec, axis=1)
            order = np.argsort(scores)
        elif metric == "IP":
            # 内积：保留原始尺度，不做归一化
            scores = matrix @ query_vec
            order = np.argsort(-scores)
        else:
            # COSINE：只对余弦做归一化
            q = query_vec / (np.linalg.norm(query_vec) + 1e-12)
            m = matrix / (np.linalg.norm(matrix, axis=1, keepdims=True) + 1e-12)
            scores = m @ q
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
                    "sheet": r.get("sheet", ""),
                    "row": r.get("row", ""),
                    "score": float(scores[int(idx)]),
                }
            )
        return results


def create_index(settings: Settings) -> MilvusVectorIndex:
    """按 VECTOR_BACKEND 配置创建对应的向量索引。"""
    if settings.vector_backend == "local":
        return LocalVectorIndex(settings)
    return MilvusVectorIndex(settings)
