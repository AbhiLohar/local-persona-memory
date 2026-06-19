"""
test_ingestion.py
-----------------
Tests for DocumentIngester — PDF and text file processing.

WHAT WE'RE TESTING:
  - PDF files are chunked correctly
  - Text files are ingested
  - Empty/tiny chunks are filtered out
  - Non-existent files raise clear errors
  - Unsupported formats raise clear errors
  - Each chunk is a DOCUMENT-category Memory
"""

import pytest
from pathlib import Path
from local_persona_memory.ingestion import DocumentIngester
from local_persona_memory.models import MemoryCategory
from local_persona_memory.exceptions import DocumentIngestionError


@pytest.fixture
def ingester(memory_config):
    return DocumentIngester(config=memory_config)


@pytest.fixture
def sample_txt_file(temp_dir):
    """Create a real .txt file for testing."""
    content = """
    Machine learning is a subset of artificial intelligence.
    It enables systems to learn from data without being explicitly programmed.

    Deep learning uses neural networks with many layers.
    These layers learn hierarchical representations of the data.

    Transformers revolutionized NLP with the attention mechanism.
    The attention mechanism allows models to focus on relevant parts of input.

    RAG combines retrieval with generation for grounded responses.
    It retrieves relevant documents before generating an answer.
    """
    file_path = temp_dir / "ml_notes.txt"
    file_path.write_text(content)
    return file_path


class TestDocumentIngester:
    def test_ingest_txt_returns_memories(self, ingester, sample_txt_file):
        """A text file should produce at least one Memory chunk."""
        chunks = ingester.ingest(sample_txt_file, user_id="alice")
        assert len(chunks) >= 1

    def test_chunks_have_correct_user_id(self, ingester, sample_txt_file):
        """All chunks should be attributed to the correct user."""
        chunks = ingester.ingest(sample_txt_file, user_id="alice")
        assert all(c.user_id == "alice" for c in chunks)

    def test_chunks_are_document_category(self, ingester, sample_txt_file):
        """All chunks from file ingestion should be DOCUMENT category."""
        chunks = ingester.ingest(sample_txt_file, user_id="alice")
        assert all(c.category == MemoryCategory.DOCUMENT for c in chunks)

    def test_chunks_have_source_file(self, ingester, sample_txt_file):
        """source_file should be set to the filename."""
        chunks = ingester.ingest(sample_txt_file, user_id="alice")
        assert all(c.source_file == "ml_notes.txt" for c in chunks)

    def test_no_empty_chunks(self, ingester, sample_txt_file):
        """No chunk should be empty or just whitespace."""
        chunks = ingester.ingest(sample_txt_file, user_id="alice")
        assert all(len(c.text.strip()) >= 20 for c in chunks)

    def test_chunk_size_respected(self, memory_config, sample_txt_file):
        """No chunk should exceed chunk_size by much (splitter is approximate)."""
        memory_config.chunk_size = 100
        ingester = DocumentIngester(config=memory_config)
        chunks = ingester.ingest(sample_txt_file, user_id="alice")
        # Allow 50% tolerance — splitter splits on word boundaries
        for chunk in chunks:
            assert len(chunk.text) <= memory_config.chunk_size * 1.5

    def test_file_not_found_raises_error(self, ingester):
        """Ingesting a nonexistent file should raise DocumentIngestionError."""
        with pytest.raises(DocumentIngestionError, match="not found"):
            ingester.ingest("/path/that/does/not/exist.txt", user_id="alice")

    def test_unsupported_extension_raises_error(self, ingester, temp_dir):
        """Ingesting a .docx or .csv should raise DocumentIngestionError."""
        bad_file = temp_dir / "data.csv"
        bad_file.write_text("col1,col2\n1,2\n")
        with pytest.raises(DocumentIngestionError, match="Unsupported"):
            ingester.ingest(bad_file, user_id="alice")

    def test_chunk_raw_text(self, ingester):
        """chunk_text() should work on raw strings without a file."""
        long_text = "This is a sentence. " * 50  # create a long text
        chunks = ingester.chunk_text(long_text, user_id="bob")
        assert len(chunks) >= 1
        assert all(c.user_id == "bob" for c in chunks)

    def test_directory_ingestion(self, ingester, temp_dir):
        """ingest_directory should process all .txt files in a folder."""
        (temp_dir / "file1.txt").write_text("Content about Python. " * 20)
        (temp_dir / "file2.txt").write_text("Content about Rust. " * 20)
        (temp_dir / "skip.csv").write_text("col,row\n1,2")  # should be skipped

        results = ingester.ingest_directory(temp_dir, user_id="alice")
        assert "file1.txt" in results
        assert "file2.txt" in results
        assert "skip.csv" not in results
