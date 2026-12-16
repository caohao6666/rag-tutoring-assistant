"""对话接口：/api/chat/*"""

from __future__ import annotations

from flask import Blueprint, current_app, request

from ..learning_state import LearningStateAnalyzer
from ..sessions import SessionRepository
from ..tutoring import TutoringService
from .dependencies import (
    error_response,
    get_rag,
    get_settings,
    handle_errors,
    parse_k,
)

chat_bp = Blueprint("chat", __name__, url_prefix="/api/chat")


def get_tutoring_service() -> TutoringService:
    service = current_app.extensions.get("tutoring_service")
    if service is None:
        settings = get_settings()
        service = TutoringService(
            rag=get_rag(),
            analyzer=LearningStateAnalyzer(settings),
            sessions=SessionRepository(settings),
            settings=settings,
        )
        current_app.extensions["tutoring_service"] = service
    return service


@chat_bp.post("/messages")
@handle_errors
def create_message():
    """发送一条消息，返回回答 + 学习状态 + 教学策略。"""
    data = request.get_json(silent=True) or {}
    message = (data.get("message") or "").strip()
    if not message:
        return error_response("缺少 message")

    return get_tutoring_service().chat(
        message,
        session_id=(data.get("session_id") or "").strip() or None,
        collection_name=(data.get("collection_name") or "").strip() or None,
        k=parse_k(data.get("k")),
    )


@chat_bp.get("/sessions/<session_id>")
@handle_errors
def get_session(session_id: str):
    return get_tutoring_service().history(session_id)


@chat_bp.delete("/sessions/<session_id>")
@handle_errors
def delete_session(session_id: str):
    return get_tutoring_service().reset(session_id)
