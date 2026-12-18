import io

import pytest

from app import create_app
from app.config import Settings
from app.local_index import LocalVectorIndex
from app.rag import RagService


def build_client(tmp_path, monkeypatch, **overrides):
    values = dict(
        vector_backend="local",
        local_store_dir=tmp_path / "store",
        upload_dir=tmp_path / "uploads",
        session_dir=tmp_path / "sessions",
        collection_name="test_col",
        score_threshold=0.0,
        learner_state_mode="rule",
    )
    values.update(overrides)
    settings = Settings(**values)
    monkeypatch.setattr(
        LocalVectorIndex,
        "embed_texts",
        lambda self, texts: [[1.0, 0.0, 0.0] for _ in texts],
    )
    monkeypatch.setattr(
        RagService,
        "_call_llm",
        lambda self, question, hits, system_prompt, history=None: "根据资料回答 [1]",
    )
    app = create_app(settings)
    app.config.update(TESTING=True)
    return app.test_client()


@pytest.fixture
def client(tmp_path, monkeypatch):
    return build_client(tmp_path, monkeypatch)


def upload_animal_note(client, collection="pets"):
    return client.post(
        "/api/knowledge/documents",
        data={
            "file": (io.BytesIO("猫是常见的宠物。".encode("utf-8")), "animals.txt"),
            "collection_name": collection,
        },
        content_type="multipart/form-data",
    )


def test_document_lifecycle_and_error_shape(client):
    response = upload_animal_note(client)
    assert response.status_code == 200
    body = response.get_json()
    assert body["source"] == "animals.txt"
    assert body["chunks"] == 1
    assert body["skipped"] is False

    response = client.post(
        "/api/knowledge/search", json={"query": "猫", "collection_name": "pets"}
    )
    assert response.status_code == 200
    body = response.get_json()
    assert body["query"] == "猫"
    assert body["count"] == 1
    assert body["results"][0]["source"] == "animals.txt"

    response = client.get("/api/knowledge/collections/pets")
    assert response.status_code == 200
    assert response.get_json()["row_count"] == 1

    response = client.delete("/api/knowledge/collections/pets")
    assert response.status_code == 200
    assert response.get_json()["cleared"] is True

    response = client.get("/api/knowledge/collections/missing_col")
    assert response.status_code == 404
    assert response.get_json()["error"]["code"] == "collection_not_found"


def test_chat_session_lifecycle(client):
    assert upload_animal_note(client).status_code == 200

    response = client.post(
        "/api/chat/messages", json={"message": "什么是 RAG？", "collection_name": "pets"}
    )
    assert response.status_code == 200
    body = response.get_json()
    assert body["answer"] == "根据资料回答 [1]"
    assert body["learner_state"]["label"] == "neutral"
    session_id = body["session_id"]

    response = client.get(f"/api/chat/sessions/{session_id}")
    assert response.status_code == 200
    assert len(response.get_json()["turns"]) == 1

    response = client.delete(f"/api/chat/sessions/{session_id}")
    assert response.status_code == 200
    assert response.get_json()["reset"] is True

    response = client.get(f"/api/chat/sessions/{session_id}")
    assert response.status_code == 200
    assert response.get_json()["turns"] == []


def test_cors_default_closed_and_explicit_whitelist(tmp_path, monkeypatch):
    # 默认配置：不下发 CORS 头
    default_client = build_client(tmp_path, monkeypatch, local_store_dir=tmp_path / "s1")
    response = default_client.get("/api/health", headers={"Origin": "https://evil.example"})
    assert response.status_code == 200
    assert "Access-Control-Allow-Origin" not in response.headers

    allowed_client = build_client(
        tmp_path,
        monkeypatch,
        local_store_dir=tmp_path / "s2",
        cors_allowed_origins="https://trusted.example",
    )
    response = allowed_client.get(
        "/api/health", headers={"Origin": "https://trusted.example"}
    )
    assert response.headers.get("Access-Control-Allow-Origin") == "https://trusted.example"

    with pytest.raises(ValueError):
        Settings(cors_allowed_origins="*").validate_security()


def test_public_listener_requires_api_token(tmp_path, monkeypatch):
    with pytest.raises(ValueError):
        build_client(tmp_path, monkeypatch, host="0.0.0.0", api_token="")

    assert Settings().host == "127.0.0.1"
    app_client = build_client(tmp_path, monkeypatch, host="0.0.0.0", api_token="secret")
    response = app_client.post("/api/knowledge/search", json={"query": "x"})
    assert response.status_code == 401
    assert response.get_json()["error"]["code"] == "unauthorized"

    response = app_client.post(
        "/api/knowledge/search",
        json={"query": "x"},
        headers={"Authorization": "Bearer wrong"},
    )
    assert response.status_code == 401

    response = app_client.post(
        "/api/knowledge/search",
        json={"query": "x"},
        headers={"Authorization": "Bearer secret"},
    )
    assert response.status_code == 404  # 鉴权通过，进入正常业务逻辑
    assert response.get_json()["error"]["code"] == "collection_not_found"


def test_import_document_rejects_paths_outside_roots(tmp_path, monkeypatch):
    outside = tmp_path.parent / (tmp_path.name + "_outside.txt")
    outside.write_text("外部秘密内容", encoding="utf-8")
    inside = tmp_path / "uploads" / "inside.txt"
    inside.parent.mkdir(parents=True, exist_ok=True)
    inside.write_text("允许导入的内容", encoding="utf-8")

    local_client = build_client(tmp_path, monkeypatch)
    response = local_client.post(
        "/api/knowledge/documents/import",
        json={"file_path": str(outside), "collection_name": "pets"},
    )
    assert response.status_code == 403
    assert response.get_json()["error"]["code"] == "path_not_allowed"
    assert (
        local_client.get("/api/knowledge/collections/pets").status_code == 404
    )

    response = local_client.post(
        "/api/knowledge/documents/import",
        json={"file_path": str(inside), "collection_name": "pets"},
    )
    assert response.status_code == 200
    assert response.get_json()["source"] == "inside.txt"

    # 配置额外白名单目录后允许读取该目录
    extra_dir = tmp_path / "extra"
    extra_dir.mkdir()
    extra_file = extra_dir / "extra.txt"
    extra_file.write_text("额外白名单内容", encoding="utf-8")
    extra_root = tmp_path / "uploads2"
    extra_root.mkdir()
    extra_file2 = extra_root / "extra2.txt"
    extra_file2.write_text("第二个根目录内容", encoding="utf-8")
    configured = build_client(
        tmp_path,
        monkeypatch,
        local_store_dir=tmp_path / "store2",
        import_allowed_dirs=str(extra_root),
    )
    assert (
        configured.post(
            "/api/knowledge/documents/import",
            json={"file_path": str(extra_file), "collection_name": "pets"},
        ).status_code
        == 403
    )
    assert (
        configured.post(
            "/api/knowledge/documents/import",
            json={"file_path": str(extra_file2), "collection_name": "pets"},
        ).status_code
        == 200
    )


def test_upload_byte_limit_cleans_temp_file(tmp_path, monkeypatch):
    limited = build_client(
        tmp_path, monkeypatch, local_store_dir=tmp_path / "store_limit", max_upload_bytes=5
    )
    response = limited.post(
        "/api/knowledge/documents",
        data={
            "file": (io.BytesIO("123456".encode("utf-8")), "big.txt"),
            "collection_name": "pets",
        },
        content_type="multipart/form-data",
    )
    assert response.status_code == 413
    assert response.get_json()["error"]["code"] == "file_too_large"
    upload_dir = tmp_path / "uploads"
    assert not (upload_dir / "big.txt").exists()
    assert [p for p in upload_dir.iterdir() if p.name.endswith(".tmp")] == []


def test_api_replace_failure_keeps_previous_document(tmp_path, monkeypatch):
    local_client = build_client(tmp_path, monkeypatch)
    first = upload_animal_note(local_client)
    assert first.status_code == 200

    calls = {"n": 0}

    def flaky_embed(self, texts):
        calls["n"] += 1
        if calls["n"] == 1:
            raise RuntimeError("embedding unavailable")
        return [[1.0, 0.0, 0.0] for _ in texts]

    monkeypatch.setattr(LocalVectorIndex, "embed_texts", flaky_embed)
    response = local_client.post(
        "/api/knowledge/documents",
        data={
            "file": (io.BytesIO("狗是常见的宠物。".encode("utf-8")), "animals.txt"),
            "collection_name": "pets",
        },
        content_type="multipart/form-data",
    )
    assert response.status_code == 500
    info = local_client.get("/api/knowledge/collections/pets").get_json()
    assert info["row_count"] == 1
    assert info["sources"] == ["animals.txt"]


def test_upload_rejects_unsupported_extension_without_touching_disk(tmp_path, monkeypatch):
    local_client = build_client(tmp_path, monkeypatch)
    response = local_client.post(
        "/api/knowledge/documents",
        data={
            "file": (io.BytesIO(b"not a real executable"), "malware.exe"),
            "collection_name": "pets",
        },
        content_type="multipart/form-data",
    )
    assert response.status_code == 400
    assert response.get_json()["error"]["code"] == "unsupported_file_type"
    upload_dir = tmp_path / "uploads"
    assert not upload_dir.exists() or list(upload_dir.iterdir()) == []
    assert local_client.get("/api/knowledge/collections/pets").status_code == 404


def test_upload_parse_failure_cleans_staged_file_and_keeps_existing(tmp_path, monkeypatch):
    local_client = build_client(tmp_path, monkeypatch)
    first = upload_animal_note(local_client)
    assert first.status_code == 200
    uploads = tmp_path / "uploads"
    original = (uploads / "animals.txt").read_bytes()

    response = local_client.post(
        "/api/knowledge/documents",
        data={
            "file": (io.BytesIO(b"   \n  "), "animals.txt"),
            "collection_name": "pets",
            "replace": "true",
        },
        content_type="multipart/form-data",
    )
    assert response.status_code == 400
    assert response.get_json()["error"]["code"] == "invalid_argument"
    assert (uploads / "animals.txt").read_bytes() == original
    assert [p for p in uploads.iterdir() if p.name.startswith(".upload-")] == []
    info = local_client.get("/api/knowledge/collections/pets").get_json()
    assert info["row_count"] == 1
    assert info["sources"] == ["animals.txt"]
    found = local_client.post(
        "/api/knowledge/search", json={"query": "猫", "collection_name": "pets"}
    ).get_json()
    assert found["results"][0]["text"] == "猫是常见的宠物。"


def test_replace_boolean_parsing_is_consistent_across_upload_and_import(tmp_path, monkeypatch):
    local_client = build_client(tmp_path, monkeypatch)
    first = upload_animal_note(local_client)
    assert first.status_code == 200

    skipped = local_client.post(
        "/api/knowledge/documents",
        data={
            "file": (io.BytesIO("新的猫狗故事。".encode("utf-8")), "animals.txt"),
            "collection_name": "pets",
            "replace": "false",
        },
        content_type="multipart/form-data",
    )
    assert skipped.status_code == 200
    assert skipped.get_json()["skipped"] is True
    found = local_client.post(
        "/api/knowledge/search", json={"query": "猫", "collection_name": "pets"}
    ).get_json()
    assert found["results"][0]["text"] == "猫是常见的宠物。"

    invalid = local_client.post(
        "/api/knowledge/documents",
        data={
            "file": (io.BytesIO("新的猫狗故事。".encode("utf-8")), "animals.txt"),
            "collection_name": "pets",
            "replace": "maybe",
        },
        content_type="multipart/form-data",
    )
    assert invalid.status_code == 400

    uploads = tmp_path / "uploads"
    second_file = uploads / "another.txt"
    second_file.write_text("另一个文档的内容。", encoding="utf-8")
    imported = local_client.post(
        "/api/knowledge/documents/import",
        json={
            "file_path": str(second_file),
            "collection_name": "pets",
            "replace": "false",
        },
    )
    assert imported.status_code == 200
    assert imported.get_json()["skipped"] is False
    invalid_import = local_client.post(
        "/api/knowledge/documents/import",
        json={
            "file_path": str(second_file),
            "collection_name": "pets",
            "replace": "maybe",
        },
    )
    assert invalid_import.status_code == 400
