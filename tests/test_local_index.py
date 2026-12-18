import os
import threading
from concurrent.futures import ThreadPoolExecutor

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


def test_replace_embedding_failure_keeps_old_version(tmp_path):
    src = tmp_path / "note.txt"
    src.write_text("第一版内容", encoding="utf-8")
    state = {"fail_next": True}

    def embed(texts):
        # 只让“第二版文档”的入库向量化失败；检索查询和后续恢复不受影响
        if state["fail_next"] and any("第二版" in text for text in texts):
            state["fail_next"] = False
            raise RuntimeError("embedding service unavailable")
        return [[1.0, 0.0, 0.0] for _ in texts]

    manager = make_manager(tmp_path, embed=embed)
    first = manager.ingest_file(src)
    assert first["skipped"] is False
    assert manager.search("第一版内容")[0]["text"] == "第一版内容"

    src.write_text("第二版内容", encoding="utf-8")
    with pytest.raises(RuntimeError):
        manager.ingest_file(src, replace=True)

    info = manager.describe()
    assert info["row_count"] == 1
    assert info["sources"] == ["note.txt"]
    assert manager.search("第一版内容")[0]["text"] == "第一版内容"

    # 服务恢复后可正常覆盖，且不产生重复 source
    third = manager.ingest_file(src, replace=True)
    assert third["skipped"] is False
    assert manager.describe()["row_count"] == 1
    assert manager.search("第二版内容")[0]["text"] == "第二版内容"


def test_replace_parse_failure_keeps_old_version(tmp_path):
    src = tmp_path / "note.txt"
    src.write_text("旧版本可以检索", encoding="utf-8")
    manager = make_manager(tmp_path, embed=lambda texts: [[1.0, 0.0, 0.0] for _ in texts])
    manager.ingest_file(src)

    src.write_text("   \n  ", encoding="utf-8")
    with pytest.raises(ValueError):
        manager.ingest_file(src, replace=True)

    assert manager.describe()["row_count"] == 1
    assert manager.search("旧版本可以检索")[0]["text"] == "旧版本可以检索"


def test_atomic_save_failure_leaves_old_data_and_no_temp_file(tmp_path, monkeypatch):
    manager = make_manager(tmp_path, embed=lambda texts: [[1.0, 0.0, 0.0] for _ in texts])
    manager.add_chunks([doc("旧数据")])
    old = manager.search("旧数据")[0]["text"]

    def fail_replace(src, dst):
        raise OSError("simulated replace failure")

    monkeypatch.setattr(os, "replace", fail_replace)
    with pytest.raises(OSError):
        manager.add_chunks([doc("新数据", chunk_index=1)])

    assert manager.search("旧数据")[0]["text"] == old
    assert manager.describe()["row_count"] == 1
    assert [p for p in tmp_path.iterdir() if p.name.endswith(".tmp")] == []


def test_concurrent_add_chunks_does_not_lose_records(tmp_path):
    manager = make_manager(
        tmp_path, embed=lambda texts: [[1.0, 0.0, 0.0] for _ in texts]
    )
    manager.add_chunks([doc("初始", chunk_index=0)])
    barrier = threading.Barrier(6)

    def worker(worker_id):
        barrier.wait()
        for i in range(10):
            manager.add_chunks(
                [doc(f"w{worker_id}-{i}", chunk_index=worker_id * 100 + i)]
            )

    with ThreadPoolExecutor(max_workers=6) as pool:
        list(pool.map(worker, range(6)))

    info = manager.describe()
    assert info["row_count"] == 61
    assert len(manager.search("初始", k=100)) == 61


def test_ip_metric_keeps_raw_inner_product_and_table_metadata(tmp_path):
    table = {"a": [2.0, 0.0], "b": [1.0, 0.0]}
    settings = Settings(
        local_store_dir=tmp_path,
        collection_name="test_col",
        similarity_metric="IP",
    )
    manager = LocalVectorIndex(settings)
    manager.embed_texts = lambda texts: [table[t] for t in texts]
    table_doc = Document(
        "表格里的数据",
        {
            "source": "book.xlsx",
            "doc_id": "h",
            "page": 0,
            "chunk_index": 0,
            "sheet": "实验数据",
            "row": "7",
        },
    )
    manager.add_chunks([table_doc], vectors=[[2.0, 0.0]])
    hits = manager.search("b", k=1)
    assert hits[0]["score"] == pytest.approx(2.0)
    assert hits[0]["sheet"] == "实验数据"
    assert hits[0]["row"] == "7"


def test_ip_is_scale_sensitive_and_sorted_without_normalization(tmp_path):
    settings = Settings(
        local_store_dir=tmp_path,
        collection_name="test_col",
        similarity_metric="IP",
    )
    manager = LocalVectorIndex(settings)
    vectors = {"q": [1.0, 0.0], "small": [1.0, 0.0], "large": [100.0, 0.0]}
    manager.embed_texts = lambda texts: [vectors[t] for t in texts]
    from app.domain import Document as D

    manager.add_chunks(
        [
            D("小向量", {"source": "a.txt", "doc_id": "a", "chunk_index": 0}),
            D("大向量", {"source": "b.txt", "doc_id": "b", "chunk_index": 1}),
        ],
        vectors=[vectors["small"], vectors["large"]],
    )
    hits = manager.search("q", k=2)
    assert [h["source"] for h in hits] == ["b.txt", "a.txt"]
    assert hits[0]["score"] == pytest.approx(100.0)
    assert hits[1]["score"] == pytest.approx(1.0)


def test_add_chunks_rejects_wrong_vector_count(tmp_path):
    manager = make_manager(tmp_path)
    with pytest.raises(ValueError):
        manager.add_chunks([doc("a"), doc("b", chunk_index=1)], vectors=[[1.0, 0.0]])


def test_csv_and_xlsx_metadata_flow_end_to_end(tmp_path):
    import pandas as pd

    from app.ingestion import DocumentParser

    csv_path = tmp_path / "animals.csv"
    csv_path.write_text("name,age\nAlice,30\nBob,25\n", encoding="utf-8")
    xlsx_path = tmp_path / "scores.xlsx"
    pd.DataFrame({"name": ["张三", "李四"], "score": [95, 88]}).to_excel(
        xlsx_path, sheet_name="成绩表", index=False
    )

    parser = DocumentParser()
    csv_docs = parser.parse(csv_path)
    assert [d.metadata["row"] for d in csv_docs] == [2, 3]
    assert "sheet" not in csv_docs[0].metadata
    xlsx_docs = parser.parse(xlsx_path)
    assert [d.metadata["row"] for d in xlsx_docs] == [2, 3]
    assert all(d.metadata["sheet"] == "成绩表" for d in xlsx_docs)

    manager = LocalVectorIndex(
        Settings(local_store_dir=tmp_path / "store", collection_name="tables")
    )
    manager.embed_texts = lambda texts: [[1.0, 0.0, 0.0] for _ in texts]
    manager.ingest_file(csv_path)
    manager.ingest_file(xlsx_path)

    csv_hits = manager.search("Alice", k=10)
    alice = next(h for h in csv_hits if "Alice" in h["text"])
    assert alice["source"] == "animals.csv"
    assert alice["row"] == "2"
    assert alice["sheet"] == ""

    xlsx_hits = manager.search("张三", k=10)
    zhang = next(h for h in xlsx_hits if "张三" in h["text"])
    assert zhang["source"] == "scores.xlsx"
    assert zhang["row"] == "2"
    assert zhang["sheet"] == "成绩表"


def test_milvus_describe_paginates_sources_beyond_one_query_limit(tmp_path):
    from app.vector_index import MilvusVectorIndex

    class FakeMilvus:
        def __init__(self):
            self.rows = [
                {"source": f"doc-{i % 3}.md"} for i in range(2301)
            ]
            self.offsets = []

        def has_collection(self, name):
            return True

        def load_collection(self, name):
            return None

        def get_collection_stats(self, name):
            return {"row_count": len(self.rows)}

        def query(self, collection_name, filter, output_fields, limit, offset):
            self.offsets.append(offset)
            # 模拟 Milvus 单次 query 最多返回 1000 条的限制。
            size = min(limit, 1000)
            return self.rows[offset : offset + size]

    index = MilvusVectorIndex(Settings())
    fake = FakeMilvus()
    index._client = fake

    info = index.describe("docs")
    assert info["row_count"] == 2301
    assert info["sources"] == ["doc-0.md", "doc-1.md", "doc-2.md"]
    assert fake.offsets == [0, 1000, 2000]
