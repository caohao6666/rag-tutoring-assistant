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
    embedding_timeout_seconds: float = 60.0
    embedding_max_retries: int = 1
    llm_model: str = "qwen-plus"
    llm_temperature: float = 0.3
    llm_timeout_seconds: float = 120.0
    llm_max_retries: int = 1

    # ---- 切分与检索 ----
    chunk_size: int = 500
    chunk_overlap: int = 50
    top_k: int = 5
    score_threshold: float = 0.35

    # ---- 学习困惑感知 ----
    learner_state_mode: str = "hybrid"  # rule=纯规则 / llm=纯大模型 / hybrid=规则为主、模糊时用大模型复核
    state_history_turns: int = 6
    confusion_k_boost: int = 2
    # ---- 生成时带入模型的历史对话预算（不是检索查询）----
    dialogue_history_turns: int = 3
    dialogue_history_max_chars: int = 2400
    state_llm_timeout_seconds: float = 15.0
    state_llm_max_retries: int = 0
    session_max_turns: int = 20
    session_dir: Path = BASE_DIR / "data" / "sessions"

    # ---- Web 服务 ----
    host: str = "127.0.0.1"
    port: int = 5000
    debug: bool = False
    upload_dir: Path = BASE_DIR / "data" / "uploads"
    # 允许 /documents/import 读取的服务器目录；多个目录用系统路径分隔符分隔，留空=仅 upload_dir
    import_allowed_dirs: str = ""
    max_content_length_mb: int = 50
    # 逗号分隔的跨域来源白名单；留空表示只允许同源访问（不下发 CORS 头）
    cors_allowed_origins: str = ""
    # 可选 API 访问令牌；设置后 /api/* 请求都要携带 X-API-Token
    # 或 Authorization: Bearer <token>。非回环监听时必须设置。
    api_token: str = ""
    # 解压后的文档大小 / 行数保护（防止压缩包炸弹）
    max_upload_bytes: int = 0  # 0 表示沿用 MAX_CONTENT_LENGTH_MB 的上传限制
    max_extracted_chars: int = 2_000_000
    max_extracted_rows: int = 50_000
    max_extracted_pages: int = 500
    max_extracted_bytes: int = 20_000_000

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

    @property
    def cors_origins(self) -> list[str]:
        return [item.strip() for item in self.cors_allowed_origins.split(",") if item.strip()]

    @property
    def is_loopback_host(self) -> bool:
        return self.host.strip().lower() in {"127.0.0.1", "localhost", "::1"}

    @property
    def import_roots(self) -> list[Path]:
        """服务器上允许被 import 接口读取的根目录（已 resolve）。"""
        raw = self.import_allowed_dirs.strip()
        roots = [p.strip() for p in raw.split(os.pathsep) if p.strip()] if raw else []
        if not roots:
            roots = [str(self.upload_dir)]
        return [Path(p).expanduser().resolve() for p in roots]

    def validate_security(self) -> None:
        """拒绝不安全的组合：通配 CORS，以及无令牌的非回环监听。"""
        if "*" in self.cors_origins:
            raise ValueError("CORS_ALLOWED_ORIGINS 不能包含 *，请显式列出允许的来源")
        if not self.is_loopback_host and not self.api_token:
            raise ValueError(
                "HOST 不是回环地址时必须设置 API_TOKEN，"
                "或者把 HOST 改为 127.0.0.1"
            )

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
        s.embedding_timeout_seconds = float(
            os.getenv("EMBEDDING_TIMEOUT_SECONDS", s.embedding_timeout_seconds)
        )
        s.embedding_max_retries = int(
            os.getenv("EMBEDDING_MAX_RETRIES", s.embedding_max_retries)
        )
        s.llm_model = os.getenv("LLM_MODEL", s.llm_model)
        s.llm_temperature = float(os.getenv("LLM_TEMPERATURE", s.llm_temperature))
        s.llm_timeout_seconds = float(os.getenv("LLM_TIMEOUT_SECONDS", s.llm_timeout_seconds))
        s.llm_max_retries = int(os.getenv("LLM_MAX_RETRIES", s.llm_max_retries))

        s.chunk_size = int(os.getenv("CHUNK_SIZE", s.chunk_size))
        s.chunk_overlap = int(os.getenv("CHUNK_OVERLAP", s.chunk_overlap))
        s.top_k = int(os.getenv("TOP_K", s.top_k))
        s.score_threshold = float(os.getenv("SCORE_THRESHOLD", s.score_threshold))

        s.learner_state_mode = os.getenv("LEARNER_STATE_MODE", s.learner_state_mode).strip().lower()
        s.state_history_turns = int(os.getenv("STATE_HISTORY_TURNS", s.state_history_turns))
        s.confusion_k_boost = int(os.getenv("CONFUSION_K_BOOST", s.confusion_k_boost))
        s.dialogue_history_turns = int(os.getenv("DIALOGUE_HISTORY_TURNS", s.dialogue_history_turns))
        s.dialogue_history_max_chars = int(
            os.getenv("DIALOGUE_HISTORY_MAX_CHARS", s.dialogue_history_max_chars)
        )
        s.state_llm_timeout_seconds = float(
            os.getenv("STATE_LLM_TIMEOUT_SECONDS", s.state_llm_timeout_seconds)
        )
        s.state_llm_max_retries = int(
            os.getenv("STATE_LLM_MAX_RETRIES", s.state_llm_max_retries)
        )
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
        s.import_allowed_dirs = os.getenv("IMPORT_ALLOWED_DIRS", s.import_allowed_dirs)
        s.max_content_length_mb = int(os.getenv("MAX_CONTENT_LENGTH_MB", s.max_content_length_mb))
        s.cors_allowed_origins = os.getenv("CORS_ALLOWED_ORIGINS", s.cors_allowed_origins)
        s.api_token = os.getenv("API_TOKEN", s.api_token).strip()
        s.max_upload_bytes = int(os.getenv("MAX_UPLOAD_BYTES", s.max_upload_bytes))
        s.max_extracted_chars = int(os.getenv("MAX_EXTRACTED_CHARS", s.max_extracted_chars))
        s.max_extracted_rows = int(os.getenv("MAX_EXTRACTED_ROWS", s.max_extracted_rows))
        s.max_extracted_pages = int(os.getenv("MAX_EXTRACTED_PAGES", s.max_extracted_pages))
        s.max_extracted_bytes = int(os.getenv("MAX_EXTRACTED_BYTES", s.max_extracted_bytes))

        if s.vector_backend not in {"local", "milvus"}:
            raise ValueError(f"不支持的 VECTOR_BACKEND: {s.vector_backend}，可选 local / milvus")
        if s.learner_state_mode not in {"rule", "llm", "hybrid"}:
            raise ValueError(
                f"不支持的 LEARNER_STATE_MODE: {s.learner_state_mode}，可选 rule / llm / hybrid"
            )
        if s.similarity_metric not in {"COSINE", "IP", "L2"}:
            raise ValueError(f"不支持的 SIMILARITY_METRIC: {s.similarity_metric}，可选 COSINE / IP / L2")
        if s.llm_max_retries < 0 or s.state_llm_max_retries < 0 or s.embedding_max_retries < 0:
            raise ValueError("LLM_MAX_RETRIES / STATE_LLM_MAX_RETRIES / EMBEDDING_MAX_RETRIES 不能为负数")
        if s.llm_timeout_seconds <= 0 or s.state_llm_timeout_seconds <= 0 or s.embedding_timeout_seconds <= 0:
            raise ValueError("LLM / STATE_LLM / EMBEDDING 的超时时间必须大于 0")
        if (
            s.max_extracted_chars <= 0
            or s.max_extracted_rows <= 0
            or s.max_extracted_pages <= 0
            or s.max_extracted_bytes <= 0
        ):
            raise ValueError("MAX_EXTRACTED_* 限制必须大于 0")
        if s.max_upload_bytes < 0:
            raise ValueError("MAX_UPLOAD_BYTES 不能为负数")
        s.validate_security()
        return s
