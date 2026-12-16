"""应用配置：统一从环境变量 / .env 读取。"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / ".env", encoding="utf-8")


def _env_bool(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


@dataclass
class Settings:
    # ---- 向量库后端：local（本地 JSON 文件，无需 Docker）/ milvus ----
    vector_backend: str = "local"
    local_store_dir: Path = BASE_DIR / "data" / "local_store"

    # ---- Milvus ----
    milvus_host: str = "localhost"
    milvus_port: int = 19530
    collection_name: str = "knowledge_base"
    similarity_metric: str = "COSINE"

    # ---- DashScope（OpenAI 兼容模式）----
    dashscope_api_key: str = ""
    dashscope_base_url: str = "https://dashscope.aliyuncs.com/compatible-mode/v1"
    # 可选：对话模型与向量模型用不同服务商时分别配置；留空则回落到 DASHSCOPE_* 配置
    llm_api_key: str = ""
    llm_base_url: str = ""
    embedding_api_key: str = ""
    embedding_base_url: str = ""
    embedding_model: str = "text-embedding-v1"
    embedding_dim: int = 1536
    embedding_batch_size: int = 10
    llm_model: str = "qwen-plus"
    llm_temperature: float = 0.3

    # ---- 切分与检索 ----
    chunk_size: int = 500
    chunk_overlap: int = 50
    top_k: int = 5
    score_threshold: float = 0.35

    # ---- 学习困惑感知 ----
    learner_state_mode: str = "hybrid"  # rule=纯规则 / llm=纯大模型 / hybrid=规则为主、模糊时用大模型复核
    state_history_turns: int = 6
    confusion_k_boost: int = 2
    session_max_turns: int = 20
    session_dir: Path = BASE_DIR / "data" / "sessions"

    # ---- Web 服务 ----
    host: str = "0.0.0.0"
    port: int = 5000
    debug: bool = False
    upload_dir: Path = BASE_DIR / "data" / "uploads"
    max_content_length_mb: int = 50

    @property
    def milvus_uri(self) -> str:
        return f"http://{self.milvus_host}:{self.milvus_port}"

    @property
    def effective_llm_api_key(self) -> str:
        return self.llm_api_key or self.dashscope_api_key

    @property
    def effective_llm_base_url(self) -> str:
        return self.llm_base_url or self.dashscope_base_url

    @property
    def effective_embedding_api_key(self) -> str:
        return self.embedding_api_key or self.dashscope_api_key

    @property
    def effective_embedding_base_url(self) -> str:
        return self.embedding_base_url or self.dashscope_base_url

    @classmethod
    def from_env(cls) -> "Settings":
        s = cls()
        s.vector_backend = os.getenv("VECTOR_BACKEND", s.vector_backend).strip().lower()
        local_dir = os.getenv("LOCAL_STORE_DIR")
        if local_dir:
            s.local_store_dir = Path(local_dir)
        s.milvus_host = os.getenv("MILVUS_HOST", s.milvus_host)
        s.milvus_port = int(os.getenv("MILVUS_PORT", s.milvus_port))
        s.collection_name = os.getenv("COLLECTION_NAME", s.collection_name)
        s.similarity_metric = os.getenv("SIMILARITY_METRIC", s.similarity_metric).upper()

        s.dashscope_api_key = os.getenv("DASHSCOPE_API_KEY", s.dashscope_api_key)
        s.dashscope_base_url = os.getenv("DASHSCOPE_BASE_URL", s.dashscope_base_url)
        s.llm_api_key = os.getenv("LLM_API_KEY", s.llm_api_key)
        s.llm_base_url = os.getenv("LLM_BASE_URL", s.llm_base_url)
        s.embedding_api_key = os.getenv("EMBEDDING_API_KEY", s.embedding_api_key)
        s.embedding_base_url = os.getenv("EMBEDDING_BASE_URL", s.embedding_base_url)
        s.embedding_model = os.getenv("EMBEDDING_MODEL", s.embedding_model)
        s.embedding_dim = int(os.getenv("EMBEDDING_DIM", s.embedding_dim))
        s.embedding_batch_size = int(os.getenv("EMBEDDING_BATCH_SIZE", s.embedding_batch_size))
        s.llm_model = os.getenv("LLM_MODEL", s.llm_model)
        s.llm_temperature = float(os.getenv("LLM_TEMPERATURE", s.llm_temperature))

        s.chunk_size = int(os.getenv("CHUNK_SIZE", s.chunk_size))
        s.chunk_overlap = int(os.getenv("CHUNK_OVERLAP", s.chunk_overlap))
        s.top_k = int(os.getenv("TOP_K", s.top_k))
        s.score_threshold = float(os.getenv("SCORE_THRESHOLD", s.score_threshold))

        s.learner_state_mode = os.getenv("LEARNER_STATE_MODE", s.learner_state_mode).strip().lower()
        s.state_history_turns = int(os.getenv("STATE_HISTORY_TURNS", s.state_history_turns))
        s.confusion_k_boost = int(os.getenv("CONFUSION_K_BOOST", s.confusion_k_boost))
        s.session_max_turns = int(os.getenv("SESSION_MAX_TURNS", s.session_max_turns))
        session_dir = os.getenv("SESSION_DIR")
        if session_dir:
            s.session_dir = Path(session_dir)

        s.host = os.getenv("HOST", s.host)
        s.port = int(os.getenv("PORT", s.port))
        s.debug = _env_bool("DEBUG", s.debug)
        upload = os.getenv("UPLOAD_DIR")
        if upload:
            s.upload_dir = Path(upload)
        s.max_content_length_mb = int(os.getenv("MAX_CONTENT_LENGTH_MB", s.max_content_length_mb))

        if s.vector_backend not in {"local", "milvus"}:
            raise ValueError(f"不支持的 VECTOR_BACKEND: {s.vector_backend}，可选 local / milvus")
        if s.learner_state_mode not in {"rule", "llm", "hybrid"}:
            raise ValueError(
                f"不支持的 LEARNER_STATE_MODE: {s.learner_state_mode}，可选 rule / llm / hybrid"
            )
        if s.similarity_metric not in {"COSINE", "IP", "L2"}:
            raise ValueError(f"不支持的 SIMILARITY_METRIC: {s.similarity_metric}，可选 COSINE / IP / L2")
        return s
