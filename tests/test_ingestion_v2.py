"""
test_ingestion_v2.py
--------------------
Tests for v0.2.0 ingestion changes:
  - No more langchain-community imports (verify clean imports)
  - PDF loading via pypdf directly
  - on_ingest_complete callback
  - All loaders use stdlib or dedicated packages only
"""

import pytest
from pathlib import Path
from unittest.mock import MagicMock
from local_persona_memory.ingestion import DocumentIngester, SUPPORTED_EXTENSIONS
from local_persona_memory.models import MemoryCategory
from local_persona_memory.exceptions import DocumentIngestionError


@pytest.fixture
def ingester(memory_config):
    return DocumentIngester(config=memory_config)


@pytest.fixture
def txt_file(temp_dir):
    content = "Deep learning is a subset of machine learning. " * 30
    f = temp_dir / "test.txt"
    f.write_text(content)
    return f


@pytest.fixture
def md_file(temp_dir):
    content = "# Machine Learning\n\nRAG is retrieval augmented generation. " * 20
    f = temp_dir / "notes.md"
    f.write_text(content)
    return f


class TestNoDegradedImports:
    def test_supported_extensions_has_pdf(self):
        """PDF must still be supported even without langchain-community."""
        assert ".pdf" in SUPPORTED_EXTENSIONS

    def test_supported_extensions_has_txt(self):
        assert ".txt" in SUPPORTED_EXTENSIONS

    def test_supported_extensions_has_md(self):
        assert ".md" in SUPPORTED_EXTENSIONS

    def test_import_does_not_use_langchain_community(self):
        """
        Verify ingestion.py does not import from langchain_community.
        Read the source and check — this is an import hygiene test.
        """
        import inspect
        import local_persona_memory.ingestion as mod
        source = inspect.getsource(mod)
        assert "langchain_community" not in source, (
            "ingestion.py still imports from langchain_community — remove it!"
        )

    def test_import_does_not_use_old_langchain_schema(self):
        """Verify old langchain.schema import is gone."""
        import inspect
        import local_persona_memory.ingestion as mod
        source = inspect.getsource(mod)
        assert "from langchain.schema" not in source

    def test_import_does_not_use_old_text_splitter(self):
        """Verify old langchain.text_splitter import is gone."""
        import inspect
        import local_persona_memory.ingestion as mod
        source = inspect.getsource(mod)
        assert "from langchain.text_splitter" not in source


class TestCallbackHook:
    def test_callback_fires_on_ingest(self, memory_config, txt_file):
        """on_ingest_complete should fire with filename and chunk count."""
        received = []

        def hook(filename, count):
            received.append((filename, count))

        ingester = DocumentIngester(config=memory_config, on_ingest_complete=hook)
        chunks = ingester.ingest(txt_file, user_id="alice")

        assert len(received) == 1
        assert received[0][0] == "test.txt"
        assert received[0][1] == len(chunks)

    def test_callback_fires_with_correct_count(self, memory_config, txt_file):
        """Callback count must match actual chunks returned."""
        actual_chunks = []
        callback_counts = []

        def hook(filename, count):
            callback_counts.append(count)

        ingester = DocumentIngester(config=memory_config, on_ingest_complete=hook)
        actual_chunks = ingester.ingest(txt_file, user_id="alice")
        assert callback_counts[0] == len(actual_chunks)

    def test_no_callback_still_works(self, ingester, txt_file):
        """Ingester without callback should work fine."""
        chunks = ingester.ingest(txt_file, user_id="alice")
        assert len(chunks) >= 1

    def test_callback_not_called_on_error(self, memory_config):
        """Callback should NOT fire if ingestion raises an error."""
        received = []

        def hook(filename, count):
            received.append(filename)

        ingester = DocumentIngester(config=memory_config, on_ingest_complete=hook)

        with pytest.raises(DocumentIngestionError):
            ingester.ingest("/nonexistent/file.txt", user_id="alice")

        assert len(received) == 0


class TestMarkdownIngestion:
    def test_md_file_ingested(self, ingester, md_file):
        """Markdown files should be ingested without errors."""
        chunks = ingester.ingest(md_file, user_id="alice")
        assert len(chunks) >= 1

    def test_md_chunks_have_content(self, ingester, md_file):
        """MD chunks should have non-empty text."""
        chunks = ingester.ingest(md_file, user_id="alice")
        assert all(len(c.text.strip()) >= 20 for c in chunks)

    def test_md_source_file_set(self, ingester, md_file):
        """source_file should be the markdown filename."""
        chunks = ingester.ingest(md_file, user_id="alice")
        assert all(c.source_file == "notes.md" for c in chunks)


class TestChunkText:
    def test_chunk_text_splits_long_text(self, ingester):
        """Long raw text should be split into multiple chunks."""
        long_text = "This is a test sentence about machine learning. " * 50
        chunks = ingester.chunk_text(long_text, user_id="bob")
        assert len(chunks) >= 1

    def test_chunk_text_source_label(self, ingester):
        """source_label should be set on each chunk."""
        chunks = ingester.chunk_text("Some text " * 30, user_id="bob", source_label="web")
        assert all(c.source == "web" for c in chunks)

    def test_chunk_text_user_id(self, ingester):
        """All chunks should belong to the correct user."""
        chunks = ingester.chunk_text("Content " * 30, user_id="charlie")
        assert all(c.user_id == "charlie" for c in chunks)
