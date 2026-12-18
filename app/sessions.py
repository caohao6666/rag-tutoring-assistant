"""会话存储：每个会话一个 JSON 文件，保存在 data/sessions/<session_id>.json。"""

from __future__ import annotations

import json
import os
import re
import tempfile
import threading
import time
import uuid
from contextlib import contextmanager
from pathlib import Path

from filelock import FileLock

from .config import Settings

_SESSION_ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")


class SessionRepository:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.dir = Path(settings.session_dir)
        self.dir.mkdir(parents=True, exist_ok=True)
        self._locks: dict[str, threading.RLock] = {}
        self._locks_guard = threading.Lock()

    @staticmethod
    def _validate(session_id: str) -> str:
        if not isinstance(session_id, str) or not _SESSION_ID_RE.match(session_id):
            raise ValueError("session_id 只能包含字母、数字、下划线和连字符，长度 1~64")
        return session_id

    def _path(self, session_id: str) -> Path:
        return self.dir / f"{self._validate(session_id)}.json"

    def _get_lock(self, session_id: str) -> threading.RLock:
        with self._locks_guard:
            return self._locks.setdefault(session_id, threading.RLock())

    @contextmanager
    def _locked(self, session_id: str):
        """同一会话的线程锁 + 跨进程文件锁（重入由内部 *_unlocked 方法避免）。"""
        sid = self._validate(session_id)
        thread_lock = self._get_lock(sid)
        with thread_lock:
            file_lock = FileLock(str(self.dir / f".{sid}.lock"), timeout=120)
            with file_lock:
                yield

    def _get_unlocked(self, session_id: str, create: bool = False) -> dict | None:
        path = self._path(session_id)
        if path.exists():
            with path.open("r", encoding="utf-8") as f:
                return json.load(f)
        if not create:
            return None
        return {"session_id": session_id, "created_at": time.time(), "turns": []}

    def get(self, session_id: str, create: bool = False) -> dict | None:
        sid = self._validate(session_id)
        with self._locked(sid):
            return self._get_unlocked(sid, create=create)

    def get_or_create(self, session_id: str | None = None) -> dict:
        sid = session_id or uuid.uuid4().hex
        self._validate(sid)
        with self._locked(sid):
            session = self._get_unlocked(sid, create=True)
            assert session is not None
            return session

    @contextmanager
    def transaction(self, session_id: str | None = None):
        """获取同一会话的独占事务，覆盖“读历史 -> 调模型 -> 追加轮次”的全过程。"""
        sid = self._validate(session_id) if session_id else uuid.uuid4().hex
        with self._locked(sid):
            session = self._get_unlocked(sid, create=True)
            assert session is not None
            yield session

    def _save_unlocked(self, session: dict) -> None:
        max_turns = max(1, self.settings.session_max_turns)
        session["turns"] = session["turns"][-max_turns:]
        session["updated_at"] = time.time()
        path = self._path(session["session_id"])
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path: str | None = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="w",
                encoding="utf-8",
                dir=path.parent,
                prefix=f".{path.stem}.",
                suffix=".tmp",
                delete=False,
            ) as f:
                tmp_path = f.name
                json.dump(session, f, ensure_ascii=False, indent=2)
                f.flush()
                os.fsync(f.fileno())
            os.replace(tmp_path, path)
            tmp_path = None
        finally:
            if tmp_path:
                try:
                    os.unlink(tmp_path)
                except OSError:
                    pass

    def save(self, session: dict) -> None:
        sid = self._validate(session["session_id"])
        with self._locked(sid):
            self._save_unlocked(session)

    def append_turn(self, session: dict, turn: dict, *, assume_locked: bool = False) -> None:
        """追加一轮对话。

        默认会在锁内重新读取最新会话再追加，避免拿旧快照覆盖其他并发请求写入的轮次；
        TutoringService 已在 transaction() 中持锁时可传 assume_locked=True。
        """
        sid = self._validate(session["session_id"])
        if assume_locked:
            session["turns"].append(turn)
            self._save_unlocked(session)
            return
        with self._locked(sid):
            latest = self._get_unlocked(sid, create=True)
            assert latest is not None
            latest["turns"].append(turn)
            self._save_unlocked(latest)
            session.clear()
            session.update(latest)

    def reset(self, session_id: str) -> dict:
        sid = self._validate(session_id)
        with self._locked(sid):
            path = self._path(sid)
            if path.exists():
                path.unlink()
        return {"session_id": session_id, "reset": True}
