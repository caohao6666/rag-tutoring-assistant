"""知识库接口：/api/knowledge/*"""

from __future__ import annotations

from flask import Blueprint, request

from .dependencies import (
    error_response,
    get_index,
    get_rag,
    get_settings,
    handle_errors,
    parse_k,
    safe_filename,
)

knowledge_bp = Blueprint("knowledge", __name__, url_prefix="/api/knowledge")


@knowledge_bp.post("/documents")
@handle_errors
def upload_document():
    """通过 multipart/form-data 上传文件并入库。"""
    file = request.files.get("file")
    if file is None or not file.filename:
        return error_response("请通过 multipart/form-data 上传 file 字段")

    settings = get_settings()
    filename = safe_filename(file.filename)
    settings.upload_dir.mkdir(parents=True, exist_ok=True)
    saved_path = settings.upload_dir / filename
    file.save(saved_path)

    collection_name = request.form.get("collection_name") or None
    replace = request.form.get("replace", "true").strip().lower() != "false"
    return get_index().ingest_file(saved_path, collection_name=collection_name, replace=replace)


@knowledge_bp.post("/documents/import")
@handle_errors
def import_document():
    """按服务器本地路径导入文档。"""
    data = request.get_json(silent=True) or {}
    file_path = (data.get("file_path") or "").strip()
    if not file_path:
        return error_response("缺少 file_path")
    return get_index().ingest_file(
        file_path,
        collection_name=data.get("collection_name") or None,
        replace=bool(data.get("replace", True)),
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
    """纯相似度检索，不调用大模型。"""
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
