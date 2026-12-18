"""接口层共享依赖与错误响应工具。"""

from __future__ import annotations

from functools import wraps
from pathlib import Path

from flask import current_app, jsonify

from ..config import Settings
from ..local_index import create_index
from ..rag import RagService
from ..vector_index import CollectionNotFoundError, MilvusVectorIndex

_INVALID_FILENAME_CHARS = '<>:"|?*'


def get_settings() -> Settings:
    return current_app.config["SETTINGS"]


def get_index() -> MilvusVectorIndex:
    index = current_app.extensions.get("vector_index")
    if index is None:
        index = create_index(get_settings())
        current_app.extensions["vector_index"] = index
    return index


def get_rag() -> RagService:
    rag = current_app.extensions.get("rag_service")
    if rag is None:
        rag = RagService(get_index(), get_settings())
        current_app.extensions["rag_service"] = rag
    return rag


def parse_k(value) -> int | None:
    if value in (None, ""):
        return None
    k = int(value)
    if not 1 <= k <= 50:
        raise ValueError("k 取值范围为 1~50")
    return k


def parse_bool(value, *, default: bool) -> bool:
    """解析 JSON/form 布尔值；拒绝含糊的真值字符串（如 "false" 被 bool() 当成 True）。"""
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    if isinstance(value, int) and value in (0, 1):
        return bool(value)
    if isinstance(value, str):
        normalized = value.strip().lower()
        if normalized in {"true", "1", "yes", "on"}:
            return True
        if normalized in {"false", "0", "no", "off"}:
            return False
    raise ValueError(f"无效的布尔值 {value!r}，请使用 true/false、1/0 或 yes/no")


def safe_filename(filename: str) -> str:
    """只保留文件名本身（防路径穿越），并保留中文等非 ASCII 字符。"""
    name = Path(str(filename).replace("\\", "/")).name.strip()
    for ch in _INVALID_FILENAME_CHARS:
        name = name.replace(ch, "_")
    if not name or name in {".", ".."}:
        raise ValueError("文件名不合法")
    return name


def error_response(message: str, status: int = 400, code: str = "bad_request"):
    return jsonify({"error": {"code": code, "message": message}}), status


def handle_errors(fn):
    @wraps(fn)
    def wrapper(*args, **kwargs):
        try:
            return fn(*args, **kwargs)
        except CollectionNotFoundError as exc:
            return error_response(str(exc), 404, "collection_not_found")
        except FileNotFoundError as exc:
            return error_response(str(exc), 404, "file_not_found")
        except ValueError as exc:
            return error_response(str(exc), 400, "invalid_argument")
        except Exception:  # noqa: BLE001 - 统一转成 JSON 错误
            current_app.logger.exception("request failed")
            return error_response("服务内部错误，请查看服务器日志", 500, "internal_error")

    return wrapper
