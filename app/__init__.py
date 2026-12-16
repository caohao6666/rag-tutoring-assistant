"""Flask 应用工厂。"""

from __future__ import annotations

from pathlib import Path

from flask import Flask, jsonify, send_from_directory
from flask_cors import CORS

from .api.chat import chat_bp
from .api.knowledge import knowledge_bp
from .config import Settings

FRONTEND_DIR = Path(__file__).resolve().parent.parent / "frontend"


def create_app(settings: Settings | None = None) -> Flask:
    settings = settings or Settings.from_env()

    app = Flask(__name__, static_folder=None)
    app.config["SETTINGS"] = settings
    app.config["MAX_CONTENT_LENGTH"] = settings.max_content_length_mb * 1024 * 1024
    CORS(app)
    app.register_blueprint(knowledge_bp)
    app.register_blueprint(chat_bp)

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
