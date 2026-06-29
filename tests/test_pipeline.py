"""
Unit tests for RAG pipeline components.
"""
import pytest
from langchain.schema import Document
from src.rag_pipeline import chunk_documents


def make_doc(text: str) -> Document:
    return Document(page_content=text, metadata={"source": "test"})


def test_chunk_documents_splits_long_text():
    long_text = "This is a sentence. " * 200  # ~4000 chars
    docs   = [make_doc(long_text)]
    chunks = chunk_documents(docs)
    assert len(chunks) > 1, "Long document should be split into multiple chunks"


def test_chunk_documents_preserves_content():
    text   = "The quick brown fox jumps over the lazy dog. " * 50
    docs   = [make_doc(text)]
    chunks = chunk_documents(docs)
    combined = " ".join(c.page_content for c in chunks)
    # All original words should appear somewhere in chunks
    assert "quick brown fox" in combined


def test_chunk_size_respected():
    text   = "word " * 1000
    docs   = [make_doc(text)]
    chunks = chunk_documents(docs)
    for chunk in chunks:
        assert len(chunk.page_content) <= 1200, "Chunk exceeds expected size bound"
