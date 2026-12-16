"""会话存储：每个会话一个 JSON 文件，保存在 data/sessions/<session_id>.json。"""

from __future__ import annotations

import json
import re
import time
import uuid
from pathlib import Path

from .config import Settings

_SESSION_ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")


class SessionRepository:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.dir = Path(settings.session_dir)
        self.dir.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def _validate(session_id: str) -> str:
        if not isinstance(session_id, str) or not _SESSION_ID_RE.match(session_id):
            raise ValueError("session_id 只能包含字母、数字、下划线和连字符，长度 1~64")
        return session_id

    def _path(self, session_id: str) -> Path:
        return self.dir / f"{self._validate(session_id)}.json"

    def get(self, session_id: str, create: bool = False) -> dict | None:
        sid = self._validate(session_id)
        path = self._path(sid)
        if path.exists():
            with path.open("r", encoding="utf-8") as f:
                return json.load(f)
        if not create:
            return None
        return {"session_id": sid, "created_at": time.time(), "turns": []}

    def get_or_create(self, session_id: str | None = None) -> dict:
        sid = session_id or uuid.uuid4().hex
        session = self.get(sid, create=True)
        assert session is not None
        return session

    def save(self, session: dict) -> None:
        max_turns = max(1, self.settings.session_max_turns)
        session["turns"] = session["turns"][-max_turns:]
        session["updated_at"] = time.time()
        path = self._path(session["session_id"])
        tmp = path.with_suffix(".json.tmp")
        with tmp.open("w", encoding="utf-8") as f:
            json.dump(session, f, ensure_ascii=False, indent=2)
        tmp.replace(path)

    def append_turn(self, session: dict, turn: dict) -> None:
        session["turns"].append(turn)
        self.save(session)

    def reset(self, session_id: str) -> dict:
        path = self._path(session_id)
        if path.exists():
            path.unlink()
        return {"session_id": session_id, "reset": True}
