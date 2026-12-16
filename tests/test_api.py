import io

import pytest

from app import create_app
from app.config import Settings
from app.local_index import LocalVectorIndex
from app.rag import RagService


@pytest.fixture
def client(tmp_path, monkeypatch):
    settings = Settings(
        vector_backend="local",
        local_store_dir=tmp_path / "store",
        upload_dir=tmp_path / "uploads",
        session_dir=tmp_path / "sessions",
        collection_name="test_col",
        score_threshold=0.0,
        learner_state_mode="rule",
    )
    monkeypatch.setattr(
        LocalVectorIndex,
        "embed_texts",
        lambda self, texts: [[1.0, 0.0, 0.0] for _ in texts],
    )
    monkeypatch.setattr(
        RagService,
        "_call_llm",
        lambda self, question, hits, system_prompt: "根据资料回答 [1]",
    )
    app = create_app(settings)
    app.config.update(TESTING=True)
    with app.test_client() as test_client:
        yield test_client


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
