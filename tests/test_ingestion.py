import pytest

from rag_lab.ingestion import chunk_text


def test_chunk_text_returns_empty_for_empty_input():
    assert chunk_text("   ") == []


def test_chunk_text_respects_chunk_size_and_overlap():
    words = [f"w{i}" for i in range(11)]
    chunks = chunk_text(" ".join(words), chunk_size=5, overlap=2)

    assert [len(chunk.split()) for chunk in chunks] == [5, 5, 5]
    assert chunks[0].split()[-2:] == chunks[1].split()[:2]


def test_chunk_text_rejects_invalid_overlap():
    with pytest.raises(ValueError):
        chunk_text("some words", chunk_size=5, overlap=5)
