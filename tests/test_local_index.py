import pytest

from app.config import Settings
from app.domain import Document
from app.local_index import LocalVectorIndex
from app.vector_index import CollectionNotFoundError

_TABLE = {
    "猫": [1.0, 0.0, 0.0],
    "狗": [0.9, 0.1, 0.0],
    "汽车": [0.0, 1.0, 0.0],
}


def make_manager(tmp_path, embed=None, **overrides):
    settings = Settings(local_store_dir=tmp_path, collection_name="test_col", **overrides)
    manager = LocalVectorIndex(settings)
    table = _TABLE

    def fake_embed(texts):
        if embed is not None:
            return embed(texts)
        return [table[t] for t in texts]

    manager.embed_texts = fake_embed
    return manager


def doc(text, source="animals.txt", chunk_index=0):
    return Document(text, {"source": source, "doc_id": "hash1", "page": 1, "chunk_index": chunk_index})


def test_search_returns_most_similar_first(tmp_path):
    manager = make_manager(tmp_path)
    manager.add_chunks([doc("猫", chunk_index=0), doc("狗", chunk_index=1), doc("汽车", chunk_index=2)])

    hits = manager.search("狗", k=3)
    assert [h["text"] for h in hits] == ["狗", "猫", "汽车"]
    assert hits[0]["score"] == pytest.approx(1.0, abs=1e-4)
    assert hits[0]["source"] == "animals.txt"
    assert hits[0]["chunk_index"] == 1


def test_search_l2_metric_prefers_small_distance(tmp_path):
    manager = make_manager(tmp_path, similarity_metric="L2")
    manager.add_chunks([doc("猫", chunk_index=0), doc("狗", chunk_index=1), doc("汽车", chunk_index=2)])

    hits = manager.search("猫", k=3)
    assert hits[0]["text"] == "猫"
    assert hits[0]["score"] < hits[1]["score"]


def test_source_dedupe_and_replace(tmp_path):
    manager = make_manager(tmp_path, embed=lambda texts: [[1.0, 0.0, 0.0] for _ in texts])
    src = tmp_path / "note.txt"
    src.write_text("第一段内容。第二段内容。", encoding="utf-8")

    first = manager.ingest_file(src)
    assert first["skipped"] is False
    assert first["chunks"] == 1
    assert manager.describe()["row_count"] == 1

    second = manager.ingest_file(src)
    assert second["skipped"] is True

    replaced = manager.ingest_file(src, replace=True)
    assert replaced["skipped"] is False
    assert manager.describe()["row_count"] == 1
    assert manager.has_source("note.txt")
    assert manager.describe()["sources"] == ["note.txt"]


def test_delete_and_clear(tmp_path):
    manager = make_manager(tmp_path, embed=lambda texts: [[1.0, 0.0, 0.0] for _ in texts])
    manager.add_chunks([doc("a", source="a.txt"), doc("b", source="b.txt")])

    manager.delete_source("a.txt")
    assert not manager.has_source("a.txt")
    assert manager.describe()["row_count"] == 1

    manager.clear()
    info = manager.describe()
    assert info["row_count"] == 0
    assert manager.search("anything") == []


def test_missing_collection_raises(tmp_path):
    manager = make_manager(tmp_path)
    with pytest.raises(CollectionNotFoundError):
        manager.search("猫")
    with pytest.raises(CollectionNotFoundError):
        manager.clear("not_exist")
