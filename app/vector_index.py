"""向量索引：负责文档解析、切分、向量化与 Milvus 存储，对外提供检索接口。"""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

from openai import OpenAI
from pymilvus import DataType, MilvusClient

from .config import Settings
from .domain import Document
from .ingestion import DocumentParser, RecursiveChunker
from .llm_client import create_openai_client

_COLLECTION_NAME_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]{0,254}$")
_TEXT_MAX_LENGTH = 8000
_INSERT_BATCH = 64
_QUERY_LIMIT = 1000


class CollectionNotFoundError(Exception):
    """指定的 Milvus 集合不存在。"""


class MilvusVectorIndex:
    """封装 Milvus 连接、集合管理、文档入库与向量检索。"""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.parser = DocumentParser()
        self.chunker = RecursiveChunker(
            chunk_size=settings.chunk_size,
            chunk_overlap=settings.chunk_overlap,
        )
        self._client: MilvusClient | None = None
        self._embed_client: OpenAI | None = None

    # ---------- 延迟初始化连接 ----------
    @property
    def client(self) -> MilvusClient:
        if self._client is None:
            self._client = MilvusClient(uri=self.settings.milvus_uri, timeout=10)
        return self._client

    @property
    def embed_client(self) -> OpenAI:
        if self._embed_client is None:
            if not self.settings.effective_embedding_api_key:
                raise RuntimeError("未配置 EMBEDDING_API_KEY（或 DASHSCOPE_API_KEY），请检查 .env 文件")
            self._embed_client = create_openai_client(
                api_key=self.settings.effective_embedding_api_key,
                base_url=self.settings.effective_embedding_base_url,
            )
        return self._embed_client

    # ---------- 集合管理 ----------
    @staticmethod
    def _validate_name(name: str) -> str:
        if not name or not _COLLECTION_NAME_RE.match(name):
            raise ValueError(f"非法的集合名称 {name!r}：需以字母或下划线开头，只包含字母、数字、下划线，长度不超过 255")
        return name

    def ensure(self, collection_name: str | None = None, create: bool = True) -> str:
        name = self._validate_name(collection_name or self.settings.collection_name)
        if self.client.has_collection(name):
            self.client.load_collection(name)
            return name
        if not create:
            raise CollectionNotFoundError(f"集合不存在: {name}，请先上传文档")

        schema = self.client.create_schema(auto_id=True, enable_dynamic_field=False)
        schema.add_field("id", DataType.INT64, is_primary=True, auto_id=True)
        schema.add_field("doc_id", DataType.VARCHAR, max_length=64)
        schema.add_field("source", DataType.VARCHAR, max_length=512)
        schema.add_field("page", DataType.INT64)
        schema.add_field("chunk_index", DataType.INT64)
        schema.add_field("text", DataType.VARCHAR, max_length=8192)
        schema.add_field("embedding", DataType.FLOAT_VECTOR, dim=self.settings.embedding_dim)

        index_params = self.client.prepare_index_params()
        index_params.add_index(
            field_name="embedding",
            index_type="HNSW",
            metric_type=self.settings.similarity_metric,
            params={"M": 16, "efConstruction": 200},
        )
        self.client.create_collection(collection_name=name, schema=schema, index_params=index_params)
        self.client.load_collection(name)
        return name

    def describe(self, collection_name: str | None = None) -> dict:
        name = self._validate_name(collection_name or self.settings.collection_name)
        if not self.client.has_collection(name):
            raise CollectionNotFoundError(f"集合不存在: {name}")
        stats = self.client.get_collection_stats(name)
        row_count = int(stats.get("row_count", 0))
        sources: list[str] = []
        if row_count > 0:
            self.client.load_collection(name)
            rows = self.client.query(
                collection_name=name,
                filter="chunk_index >= 0",
                output_fields=["source"],
                limit=_QUERY_LIMIT,
            )
            sources = sorted({r["source"] for r in rows if r.get("source")})
        return {
            "collection": name,
            "row_count": row_count,
            "sources": sources,
            "similarity_metric": self.settings.similarity_metric,
            "embedding_model": self.settings.embedding_model,
            "embedding_dim": self.settings.embedding_dim,
            "chunk_size": self.settings.chunk_size,
            "chunk_overlap": self.settings.chunk_overlap,
        }

    def clear(self, collection_name: str | None = None) -> dict:
        name = self._validate_name(collection_name or self.settings.collection_name)
        if not self.client.has_collection(name):
            raise CollectionNotFoundError(f"集合不存在: {name}")
        self.client.load_collection(name)
        self.client.delete(collection_name=name, filter="chunk_index >= 0")
        return {"collection": name, "cleared": True}

    # ---------- 文档入库 ----------
    def ingest_file(
        self,
        file_path: str | Path,
        collection_name: str | None = None,
        replace: bool = False,
    ) -> dict:
        """处理单个文件：加载 -> 切分 -> 向量化 -> 写入 Milvus。"""
        path = Path(file_path)
        if not path.exists():
            raise FileNotFoundError(f"文件不存在: {path}")

        col = self.ensure(collection_name)
        source = path.name
        existed = self.has_source(source, col)
        if existed and not replace:
            return {
                "success": True,
                "skipped": True,
                "reason": "同名文档已存在（传入 replace=True 可覆盖更新）",
                "source": source,
                "chunks": 0,
                "collection": col,
            }
        if existed:
            self.delete_source(source, col)

        parsed_docs = self.parser.parse(path)
        if not parsed_docs:
            raise ValueError(
                f"文档中没有可提取的文本: {path.name}"
                "（可能是扫描版 PDF 需要先做 OCR，或 PDF 字体编码异常；可尝试升级 pypdf）"
            )

        file_hash = self._file_hash(path)
        chunks: list[Document] = []
        chunk_index = 0
        for doc in parsed_docs:
            for piece in self.chunker.chunk(doc.page_content):
                chunks.append(
                    Document(
                        page_content=piece,
                        metadata={
                            "source": source,
                            "doc_id": file_hash,
                            "page": int(doc.metadata.get("page", 0) or 0),
                            "chunk_index": chunk_index,
                        },
                    )
                )
                chunk_index += 1
        if not chunks:
            raise ValueError(f"文档切分后为空: {path.name}")

        self.add_chunks(chunks, col)
        info = self.describe(col)
        return {
            "success": True,
            "skipped": False,
            "source": source,
            "file_hash": file_hash,
            "chunks": len(chunks),
            "collection": col,
            "row_count": info["row_count"],
        }

    def add_chunks(self, chunks: list[Document], collection_name: str | None = None) -> int:
        name = self.ensure(collection_name)
        if not chunks:
            return 0

        vectors = self.embed_texts([d.page_content for d in chunks])
        rows = [
            {
                "doc_id": str(d.metadata.get("doc_id", "")),
                "source": str(d.metadata.get("source", ""))[:_TEXT_MAX_LENGTH],
                "page": int(d.metadata.get("page", 0) or 0),
                "chunk_index": int(d.metadata.get("chunk_index", 0) or 0),
                "text": d.page_content[:_TEXT_MAX_LENGTH],
                "embedding": vec,
            }
            for d, vec in zip(chunks, vectors)
        ]
        for i in range(0, len(rows), _INSERT_BATCH):
            self.client.insert(collection_name=name, data=rows[i : i + _INSERT_BATCH])
        return len(rows)

    def has_source(self, source: str, collection_name: str | None = None) -> bool:
        name = self._validate_name(collection_name or self.settings.collection_name)
        if not self.client.has_collection(name):
            return False
        self.client.load_collection(name)
        rows = self.client.query(
            collection_name=name,
            filter=f"source == {json.dumps(source, ensure_ascii=False)}",
            output_fields=["doc_id"],
            limit=1,
        )
        return len(rows) > 0

    def delete_source(self, source: str, collection_name: str | None = None) -> None:
        name = self._validate_name(collection_name or self.settings.collection_name)
        self.client.load_collection(name)
        self.client.delete(
            collection_name=name,
            filter=f"source == {json.dumps(source, ensure_ascii=False)}",
        )

    # ---------- 向量检索 ----------
    def search(self, query: str, k: int | None = None, collection_name: str | None = None) -> list[dict]:
        name = self._validate_name(collection_name or self.settings.collection_name)
        if not self.client.has_collection(name):
            raise CollectionNotFoundError(f"集合不存在: {name}，请先上传文档")
        self.client.load_collection(name)

        query_vector = self.embed_texts([query])[0]
        results = self.client.search(
            collection_name=name,
            data=[query_vector],
            limit=int(k or self.settings.top_k),
            output_fields=["text", "source", "doc_id", "page", "chunk_index"],
            search_params={
                "metric_type": self.settings.similarity_metric,
                "params": {"ef": 64},
            },
        )
        hits: list[dict] = []
        for hit in results[0] if results else []:
            entity = hit.get("entity", {}) if isinstance(hit, dict) else {}
            hits.append(
                {
                    "text": entity.get("text", ""),
                    "source": entity.get("source", ""),
                    "doc_id": entity.get("doc_id", ""),
                    "page": int(entity.get("page", 0) or 0),
                    "chunk_index": int(entity.get("chunk_index", 0) or 0),
                    "score": float(hit.get("distance", 0.0) if isinstance(hit, dict) else 0.0),
                }
            )
        return hits

    # ---------- 内部工具 ----------
    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        vectors: list[list[float]] = []
        batch_size = max(1, self.settings.embedding_batch_size)
        for i in range(0, len(texts), batch_size):
            batch = [t[:2000] for t in texts[i : i + batch_size]]
            response = self.embed_client.embeddings.create(
                model=self.settings.embedding_model,
                input=batch,
            )
            ordered = sorted(response.data, key=lambda item: item.index)
            vectors.extend([list(item.embedding) for item in ordered])

        dim = len(vectors[0])
        if dim != self.settings.embedding_dim:
            raise ValueError(
                f"Embedding 维度不匹配：模型 {self.settings.embedding_model} 返回 {dim} 维，"
                f"但 EMBEDDING_DIM 配置为 {self.settings.embedding_dim}，请修改 .env 后重启"
            )
        return vectors

    @staticmethod
    def _file_hash(path: Path) -> str:
        digest = hashlib.sha256()
        with path.open("rb") as f:
            for block in iter(lambda: f.read(1 << 20), b""):
                digest.update(block)
        return digest.hexdigest()[:32]
