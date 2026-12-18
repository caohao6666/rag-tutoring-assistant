"""知识库接口：/api/knowledge/*"""

from __future__ import annotations

import os
import tempfile
import uuid
from pathlib import Path

from flask import Blueprint, request

from ..ingestion import DocumentParser
from .dependencies import (
    error_response,
    get_index,
    get_rag,
    get_settings,
    handle_errors,
    parse_bool,
    parse_k,
    safe_filename,
)

knowledge_bp = Blueprint("knowledge", __name__, url_prefix="/api/knowledge")


class _UploadTooLargeError(Exception):
    pass


def _save_upload(file, destination: Path, limit_bytes: int) -> None:
    """分块落盘到同目录临时文件，超过上限立即中止，成功后原子替换。"""
    destination.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: str | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            dir=destination.parent,
            prefix=".upload.",
            suffix=".tmp",
            delete=False,
        ) as out:
            tmp_path = out.name
            total = 0
            while True:
                chunk = file.stream.read(1024 * 1024)
                if not chunk:
                    break
                total += len(chunk)
                if total > limit_bytes:
                    raise _UploadTooLargeError
                out.write(chunk)
        os.replace(tmp_path, destination)
        tmp_path = None
    finally:
        if tmp_path:
            try:
                os.unlink(tmp_path)
            except OSError:
                pass


@knowledge_bp.post("/documents")
@handle_errors
def upload_document():
    """通过 multipart/form-data 上传文件并入库。"""
    file = request.files.get("file")
    if file is None or not file.filename:
        return error_response("请通过 multipart/form-data 上传 file 字段")

    settings = get_settings()
    filename = safe_filename(file.filename)
    suffix = Path(filename).suffix.lower()
    if suffix not in DocumentParser.SUPPORTED_EXTENSIONS:
        supported = ", ".join(sorted(DocumentParser.SUPPORTED_EXTENSIONS))
        return error_response(
            f"不支持的文件类型 {suffix or '(无后缀)'}，支持: {supported}",
            400,
            "unsupported_file_type",
        )
    saved_path = settings.upload_dir / filename
    limit_bytes = settings.max_upload_bytes or (
        settings.max_content_length_mb * 1024 * 1024
    )
    collection_name = request.form.get("collection_name") or None
    replace = parse_bool(request.form.get("replace"), default=True)
    # 先写唯一临时文件，解析与入库都成功后才移动到最终路径；坏上传不会覆盖旧同名文件。
    staged_path = settings.upload_dir / f".upload-{uuid.uuid4().hex}{suffix}"
    try:
        _save_upload(file, staged_path, limit_bytes)
        result = get_index().ingest_file(
            staged_path,
            collection_name=collection_name,
            replace=replace,
            source_name=filename,
        )
        os.replace(staged_path, saved_path)
        return result
    except _UploadTooLargeError:
        return error_response(
            f"上传文件超过 {limit_bytes} 字节限制", 413, "file_too_large"
        )
    finally:
        if staged_path.exists():
            try:
                staged_path.unlink()
            except OSError:
                pass


@knowledge_bp.post("/documents/import")
@handle_errors
def import_document():
    """按服务器本地路径导入文档（只允许白名单根目录内的文件）。"""
    data = request.get_json(silent=True) or {}
    file_path = str(data.get("file_path") or "").strip()
    if not file_path:
        return error_response("缺少 file_path")
    try:
        candidate = Path(file_path).expanduser().resolve()
    except OSError as exc:
        return error_response(f"文件路径不合法: {exc}", 400, "invalid_argument")
    roots = get_settings().import_roots
    if not any(candidate.is_relative_to(root) for root in roots):
        return error_response(
            "文件路径不在允许导入的目录范围内（请放到 UPLOAD_DIR，"
            "或配置 IMPORT_ALLOWED_DIRS）",
            403,
            "path_not_allowed",
        )
    return get_index().ingest_file(
        str(candidate),
        collection_name=data.get("collection_name") or None,
        replace=parse_bool(data.get("replace"), default=True),
    )


@knowledge_bp.post("/query")
@handle_errors
def query_documents():
    """RAG 问答。"""
    data = request.get_json(silent=True) or {}
    question = (data.get("question") or "").strip()
    if not question:
        return error_response("缺少 question")

    result = get_rag().answer(
        question,
        collection_name=data.get("collection_name") or None,
        k=parse_k(data.get("k")),
    )
    return {"question": question, **result.to_dict()}


@knowledge_bp.post("/search")
@handle_errors
def search_documents():
    """相似度检索（不调用大模型，但按 SCORE_THRESHOLD 过滤，结果可能少于 k 或为空）。"""
    data = request.get_json(silent=True) or {}
    query = (data.get("query") or "").strip()
    if not query:
        return error_response("缺少 query")

    hits = get_rag().search(
        query,
        collection_name=data.get("collection_name") or None,
        k=parse_k(data.get("k")),
    )
    return {"query": query, "count": len(hits), "results": hits}


@knowledge_bp.get("/collections/<collection_name>")
@handle_errors
def describe_collection(collection_name: str):
    return get_index().describe(collection_name)


@knowledge_bp.delete("/collections/<collection_name>")
@handle_errors
def clear_collection(collection_name: str):
    return get_index().clear(collection_name)
