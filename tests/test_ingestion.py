import pytest

from app.ingestion import RecursiveChunker


def test_empty_text_returns_no_chunks():
    assert RecursiveChunker().chunk("   \n  ") == []


def test_short_text_returns_single_chunk():
    splitter = RecursiveChunker(chunk_size=100, chunk_overlap=10)
    assert splitter.chunk("这是一段很短的文本。") == ["这是一段很短的文本。"]


def test_long_text_respects_max_length():
    splitter = RecursiveChunker(chunk_size=100, chunk_overlap=20)
    text = "。".join(f"这是第{i}句用于测试递归切分的文本" for i in range(40))
    chunks = splitter.chunk(text)
    assert len(chunks) > 1
    assert all(0 < len(c) <= 120 for c in chunks)


def test_neighbour_chunks_have_overlap():
    splitter = RecursiveChunker(chunk_size=100, chunk_overlap=20)
    text = "。".join(f"这是第{i}句用于测试递归切分的文本" for i in range(40))
    chunks = splitter.chunk(text)
    assert chunks[1].startswith(chunks[0][-20:])


def test_hard_split_without_separators():
    splitter = RecursiveChunker(chunk_size=100, chunk_overlap=20)
    chunks = splitter.chunk("a" * 350)
    assert len(chunks) == 4
    assert all(len(c) <= 120 for c in chunks)
    assert "".join(chunks).count("a") >= 350


def test_invalid_parameters_raise():
    with pytest.raises(ValueError):
        RecursiveChunker(chunk_size=0)
    with pytest.raises(ValueError):
        RecursiveChunker(chunk_size=100, chunk_overlap=100)
    with pytest.raises(ValueError):
        RecursiveChunker(chunk_size=100, chunk_overlap=-1)
