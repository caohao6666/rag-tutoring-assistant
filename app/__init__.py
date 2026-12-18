"""Flask 应用工厂。"""

from __future__ import annotations

import hmac
from pathlib import Path

from flask import Flask, jsonify, request, send_from_directory
from flask_cors import CORS

from .api.chat import chat_bp
from .api.knowledge import knowledge_bp
from .config import Settings

FRONTEND_DIR = Path(__file__).resolve().parent.parent / "frontend"


def create_app(settings: Settings | None = None) -> Flask:
    settings = settings or Settings.from_env()
    settings.validate_security()

    app = Flask(__name__, static_folder=None)
    app.config["SETTINGS"] = settings
    app.config["MAX_CONTENT_LENGTH"] = settings.max_content_length_mb * 1024 * 1024
    # 只在显式配置了来源白名单时下发 CORS 头；默认同源访问，不再使用通配 *。
    if settings.cors_origins:
        CORS(app, resources={r"/api/*": {"origins": settings.cors_origins}})
    app.register_blueprint(knowledge_bp)
    app.register_blueprint(chat_bp)

    @app.before_request
    def enforce_api_token():
        if not settings.api_token or not request.path.startswith("/api/"):
            return None
        if request.method == "OPTIONS":
            return None
        supplied = request.headers.get("X-API-Token", "").strip()
        auth = request.headers.get("Authorization", "").strip()
        if not supplied and auth.lower().startswith("bearer "):
            supplied = auth[7:].strip()
        if not supplied or not hmac.compare_digest(
            supplied.encode("utf-8"), settings.api_token.encode("utf-8")
        ):
            return (
                jsonify(
                    {
                        "error": {
                            "code": "unauthorized",
                            "message": "未授权：请在 Authorization: Bearer <token> 或 X-API-Token 中提供访问令牌",
                        }
                    }
                ),
                401,
            )
        return None

    @app.get("/")
    def index():
        return send_from_directory(FRONTEND_DIR, "index.html")

    @app.get("/<path:filename>")
    def static_files(filename: str):
        return send_from_directory(FRONTEND_DIR, filename)

    @app.get("/api/health")
    def health():
        return jsonify({"status": "ok", "collection": settings.collection_name})

    @app.errorhandler(413)
    def request_too_large(_err):
        return (
            jsonify(
                {
                    "error": {
                        "code": "file_too_large",
                        "message": f"上传文件超过 {settings.max_content_length_mb} MB 限制",
                    }
                }
            ),
            413,
        )

    return app
