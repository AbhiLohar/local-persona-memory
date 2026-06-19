"""
test_manager.py
---------------
Tests for PersonaMemoryManager — the main public API.

WHAT WE'RE TESTING:
  The manager is the top-level orchestrator. We mock out Ollama
  (since it requires a running server) but use real ChromaDB.

  We test the BEHAVIOUR — does remember() actually store something?
  Does forget() actually remove it? Does recall() return results?

MOCKING STRATEGY:
  - Ollama LLM calls → mocked (returns a fake string)
  - Ollama embeddings → mocked (returns a deterministic fake vector)
  - ChromaDB → REAL (uses temp directory)

  This way tests are fast (no network) but still test real storage logic.
"""

import pytest
from unittest.mock import patch, MagicMock
from local_persona_memory import PersonaMemoryManager, MemoryCategory
from local_persona_memory.config import LLMConfig, MemoryConfig


@pytest.fixture
def manager(memory_config, mock_ollama_running, mock_embeddings):
    """
    A PersonaMemoryManager with:
      - Real ChromaDB in a temp directory
      - Mocked Ollama connectivity checks
      - Mocked embeddings (deterministic fake vectors)
    """
    with patch("local_persona_memory.llm.OllamaEmbeddings"):
        with patch("local_persona_memory.llm.OllamaLLM"):
            mgr = PersonaMemoryManager(
                user_id="test_alice",
                llm_config=LLMConfig(model="llama3"),
                memory_config=memory_config,
            )
            # Patch the embed method directly on the instance
            mgr._llm.embed = mock_embeddings
            mgr._llm.embed_batch = lambda texts: [mock_embeddings(t) for t in texts]
            mgr._llm.generate = MagicMock(return_value="This is a mock response.")
            return mgr


class TestPersonaMemoryManagerRemember:
    def test_remember_stores_memory(self, manager):
        """remember() should increase memory count by 1."""
        before = manager.memory_count()
        manager.remember("Alice likes Python")
        assert manager.memory_count() == before + 1

    def test_remember_returns_id(self, manager):
        """remember() should return a non-empty ID string."""
        memory_id = manager.remember("Alice is a developer")
        assert isinstance(memory_id, str)
        assert len(memory_id) > 0

    def test_remember_multiple_facts(self, manager):
        """Storing multiple facts should all persist."""
        facts = [
            "Alice prefers dark mode",
            "Alice uses VS Code",
            "Alice is learning Rust",
        ]
        for fact in facts:
            manager.remember(fact)
        assert manager.memory_count() == len(facts)

    def test_remember_with_category(self, manager):
        """Category should be stored and retrievable."""
        manager.remember("Alice knows Python", category=MemoryCategory.SKILL)
        memories = manager.list_memories()
        assert any(
            m.category == MemoryCategory.SKILL for m in memories
        )

    def test_remember_with_importance(self, manager):
        """Importance should be stored correctly."""
        manager.remember("Critical preference", importance=0.9)
        memories = manager.list_memories()
        assert any(m.importance == 0.9 for m in memories)


class TestPersonaMemoryManagerRecall:
    def test_recall_returns_list(self, manager):
        """recall() should always return a list (even if empty)."""
        result = manager.recall("anything")
        assert isinstance(result, list)

    def test_recall_finds_stored_memory(self, manager):
        """A stored memory should appear in recall results."""
        manager.remember("Alice loves building AI assistants")
        results = manager.recall("AI assistant building")
        assert len(results) >= 1

    def test_recall_top_k_respected(self, manager):
        """recall() should return at most top_k results."""
        for i in range(10):
            manager.remember(f"Fact number {i} about Alice")
        results = manager.recall("Alice facts", top_k=3)
        assert len(results) <= 3


class TestPersonaMemoryManagerForget:
    def test_forget_removes_memory(self, manager):
        """forget() should reduce memory count by 1."""
        memory_id = manager.remember("Temporary fact")
        assert manager.memory_count() == 1
        manager.forget(memory_id)
        assert manager.memory_count() == 0

    def test_forget_all_clears_everything(self, manager):
        """forget_all() should leave zero memories."""
        for i in range(5):
            manager.remember(f"Fact {i}")
        assert manager.memory_count() == 5
        manager.forget_all()
        assert manager.memory_count() == 0


class TestPersonaMemoryManagerChat:
    def test_chat_returns_string(self, manager):
        """chat() should return a string response."""
        response = manager.chat("What is my name?")
        assert isinstance(response, str)
        assert len(response) > 0

    def test_chat_uses_memories_as_context(self, manager):
        """chat() should call generate() with retrieved memories."""
        manager.remember("Alice is a Python developer")
        manager.chat("What do you know about me?")
        # Verify generate was called (it's mocked)
        assert manager._llm.generate.called

    def test_chat_with_custom_system_prompt(self, manager):
        """chat() should accept and pass through custom system prompts."""
        manager.chat("Hello", system_prompt="You are a friendly tutor.")
        call_kwargs = manager._llm.generate.call_args
        assert "friendly tutor" in str(call_kwargs)


class TestPersonaMemoryManagerRepr:
    def test_repr_contains_user_id(self, manager):
        assert "test_alice" in repr(manager)

    def test_repr_contains_model(self, manager):
        assert "llama3" in repr(manager)
