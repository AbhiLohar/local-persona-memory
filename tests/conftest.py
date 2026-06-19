"""
conftest.py
-----------
Shared pytest fixtures for all test files.

WHY CONFTEST:
  Any fixture defined here is automatically available to ALL test files
  without importing. pytest discovers conftest.py automatically.

  Fixtures are functions that set up (and tear down) test dependencies.
  They prevent repeating setup code across tests.
"""

import pytest
import tempfile
from pathlib import Path
from unittest.mock import MagicMock, patch

from local_persona_memory.config import LLMConfig, MemoryConfig
from local_persona_memory.models import Memory, MemoryCategory


@pytest.fixture
def temp_dir():
    """A temporary directory that gets deleted after each test.
    ignore_cleanup_errors=True needed on Windows — ChromaDB holds
    file locks that prevent deletion.
    """
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        yield Path(tmp)

@pytest.fixture
def memory_config(temp_dir):
    """
    MemoryConfig using a temp directory.
    WHY: Tests must never write to the user's real ~/.local_persona_memory.
    Each test gets its own isolated, empty ChromaDB.
    """
    return MemoryConfig(
        persist_directory=temp_dir,
        chunk_size=256,
        chunk_overlap=32,
        top_k_memories=3,
        similarity_threshold=0.1,  # Low threshold so tests aren't flaky
    )


@pytest.fixture
def llm_config():
    """LLMConfig pointing to a test model."""
    return LLMConfig(model="llama3", temperature=0.0)


@pytest.fixture
def sample_memory():
    """A pre-built Memory object for tests that just need one."""
    return Memory(
        user_id="test_user",
        text="User prefers Python over JavaScript for backend work",
        category=MemoryCategory.PREFERENCE,
        tags=["programming", "backend"],
    )


@pytest.fixture
def sample_memories():
    """A list of Memory objects covering different categories."""
    return [
        Memory(user_id="test_user", text="User likes dark mode in VS Code",
               category=MemoryCategory.PREFERENCE),
        Memory(user_id="test_user", text="User is building a RAG-based chatbot",
               category=MemoryCategory.CONTEXT),
        Memory(user_id="test_user", text="User knows Python, JavaScript, and a bit of Rust",
               category=MemoryCategory.SKILL),
        Memory(user_id="test_user", text="User's goal is to publish an open source library",
               category=MemoryCategory.GOAL),
    ]


@pytest.fixture
def mock_ollama_running():
    """Mock Ollama as reachable without actually starting it."""
    with patch("local_persona_memory.llm.check_ollama_running", return_value=True):
        with patch("local_persona_memory.llm.check_model_available", return_value=True):
            yield


@pytest.fixture
def mock_embeddings():
    """Mock embedding calls to return predictable vectors."""
    # Returns a 4-dim vector. Real embeddings are 768-dim.
    # We use tiny vectors so tests run instantly without a real model.
    def fake_embed(text):
        # Create a deterministic vector from text length
        # (so different texts get different vectors)
        base = len(text) / 1000.0
        return [base, base * 0.5, base * 0.25, base * 0.1]

    with patch("local_persona_memory.llm.OllamaInterface.embed", side_effect=fake_embed):
        with patch(
            "local_persona_memory.llm.OllamaInterface.embed_batch",
            side_effect=lambda texts: [fake_embed(t) for t in texts],
        ):
            yield fake_embed
