"""
test_manager_v2.py
------------------
Tests for ALL v0.2.0 features added to PersonaMemoryManager:
  - Conversation history (add, get, clear)
  - Export to JSON
  - Import from JSON
  - Callback hooks (on_remember, on_recall)
  - memory_summary()
  - remember_conversation flag in chat()
"""

import json
import pytest
from pathlib import Path
from unittest.mock import patch, MagicMock

from local_persona_memory import PersonaMemoryManager, MemoryCategory
from local_persona_memory.config import LLMConfig, MemoryConfig


@pytest.fixture
def manager(memory_config, mock_ollama_running, mock_embeddings):
    """Manager with real ChromaDB, mocked Ollama."""
    with patch("local_persona_memory.llm.OllamaEmbeddings"):
        with patch("local_persona_memory.llm.OllamaLLM"):
            mgr = PersonaMemoryManager(
                user_id="test_alice",
                llm_config=LLMConfig(model="llama3"),
                memory_config=memory_config,
            )
            mgr._llm.embed = mock_embeddings
            mgr._llm.embed_batch = lambda texts: [mock_embeddings(t) for t in texts]
            mgr._llm.generate = MagicMock(return_value="Mock response from LLM.")
            return mgr


@pytest.fixture
def manager_with_memories(manager):
    """Manager pre-loaded with sample memories."""
    manager.remember("Alice prefers Python over JavaScript")
    manager.remember("Alice is building a RAG chatbot")
    manager.remember("Alice wants to publish on PyPI", category=MemoryCategory.GOAL)
    return manager


# ── Conversation History ────────────────────────────────────────────────────

class TestConversationHistory:
    def test_chat_adds_to_history(self, manager):
        """chat() should automatically add turns to history."""
        manager.chat("Hello!")
        history = manager.get_conversation_history()
        assert len(history) == 2  # 1 user + 1 assistant
        assert history[0]["role"] == "user"
        assert history[1]["role"] == "assistant"

    def test_chat_content_in_history(self, manager):
        """History should contain the actual message content."""
        manager.chat("What is Python?")
        history = manager.get_conversation_history()
        assert history[0]["content"] == "What is Python?"
        assert history[1]["content"] == "Mock response from LLM."

    def test_multiple_turns_accumulate(self, manager):
        """Multiple chat() calls should accumulate in history."""
        manager.chat("Question one")
        manager.chat("Question two")
        history = manager.get_conversation_history()
        assert len(history) == 4  # 2 turns × 2 messages

    def test_last_n_parameter(self, manager):
        """get_conversation_history(last_n=1) returns only the last turn."""
        manager.chat("First question")
        manager.chat("Second question")
        history = manager.get_conversation_history(last_n=1)
        assert len(history) == 2  # 1 turn = 2 messages
        assert "Second" in history[0]["content"]

    def test_remember_conversation_false(self, manager):
        """chat(remember_conversation=False) should not add to history."""
        manager.chat("Silent question", remember_conversation=False)
        assert len(manager.get_conversation_history()) == 0

    def test_add_conversation_manually(self, manager):
        """add_conversation() should manually add a turn."""
        manager.add_conversation("User said hi", "Assistant said hello")
        history = manager.get_conversation_history()
        assert len(history) == 2
        assert history[0]["content"] == "User said hi"
        assert history[1]["content"] == "Assistant said hello"

    def test_clear_conversation_history(self, manager):
        """clear_conversation_history() should empty the history list."""
        manager.chat("Hello")
        manager.chat("World")
        assert len(manager.get_conversation_history()) == 4
        manager.clear_conversation_history()
        assert len(manager.get_conversation_history()) == 0

    def test_history_has_timestamps(self, manager):
        """Each history entry should have a timestamp string."""
        manager.chat("Test message")
        history = manager.get_conversation_history()
        for entry in history:
            assert "timestamp" in entry
            assert isinstance(entry["timestamp"], str)
            assert len(entry["timestamp"]) > 0

    def test_clear_history_does_not_affect_memories(self, manager):
        """Clearing conversation history must NOT delete stored memories."""
        manager.remember("Important fact about Alice")
        manager.chat("Hello")
        manager.clear_conversation_history()
        assert manager.memory_count() == 1  # memory still there


# ── Callback Hooks ──────────────────────────────────────────────────────────

class TestCallbackHooks:
    def test_on_remember_called(self, memory_config, mock_ollama_running, mock_embeddings):
        """on_remember hook should fire after every remember() call."""
        calls = []

        def hook(fact, memory_id):
            calls.append((fact, memory_id))

        with patch("local_persona_memory.llm.OllamaEmbeddings"):
            with patch("local_persona_memory.llm.OllamaLLM"):
                mgr = PersonaMemoryManager(
                    user_id="hook_test",
                    llm_config=LLMConfig(model="llama3"),
                    memory_config=memory_config,
                    on_remember=hook,
                )
                mgr._llm.embed = mock_embeddings
                mgr._llm.embed_batch = lambda texts: [mock_embeddings(t) for t in texts]
                mgr._llm.generate = MagicMock(return_value="ok")

                mgr.remember("Test fact one")
                mgr.remember("Test fact two")

        assert len(calls) == 2
        assert calls[0][0] == "Test fact one"
        assert calls[1][0] == "Test fact two"

    def test_on_remember_receives_memory_id(self, memory_config, mock_ollama_running, mock_embeddings):
        """Hook receives a non-empty memory ID (UUID string)."""
        received_ids = []

        def hook(fact, memory_id):
            received_ids.append(memory_id)

        with patch("local_persona_memory.llm.OllamaEmbeddings"):
            with patch("local_persona_memory.llm.OllamaLLM"):
                mgr = PersonaMemoryManager(
                    user_id="id_test",
                    llm_config=LLMConfig(model="llama3"),
                    memory_config=memory_config,
                    on_remember=hook,
                )
                mgr._llm.embed = mock_embeddings
                mgr._llm.embed_batch = lambda texts: [mock_embeddings(t) for t in texts]
                mgr._llm.generate = MagicMock(return_value="ok")
                mgr.remember("Fact")

        assert len(received_ids) == 1
        assert isinstance(received_ids[0], str)
        assert len(received_ids[0]) > 0

    def test_on_recall_called(self, memory_config, mock_ollama_running, mock_embeddings):
        """on_recall hook should fire after every recall() call."""
        recall_calls = []

        def hook(query, results):
            recall_calls.append(query)

        with patch("local_persona_memory.llm.OllamaEmbeddings"):
            with patch("local_persona_memory.llm.OllamaLLM"):
                mgr = PersonaMemoryManager(
                    user_id="recall_test",
                    llm_config=LLMConfig(model="llama3"),
                    memory_config=memory_config,
                    on_recall=hook,
                )
                mgr._llm.embed = mock_embeddings
                mgr._llm.embed_batch = lambda texts: [mock_embeddings(t) for t in texts]
                mgr._llm.generate = MagicMock(return_value="ok")

                mgr.remember("Some fact")
                mgr.recall("test query")

        assert "test query" in recall_calls

    def test_no_hook_works_fine(self, manager):
        """Manager without hooks should work exactly as before."""
        mid = manager.remember("No hooks fact")
        assert isinstance(mid, str)


# ── Export / Import ─────────────────────────────────────────────────────────

class TestExportImport:
    def test_export_creates_json_file(self, manager_with_memories, temp_dir):
        """export_memories() should create a valid JSON file."""
        output = temp_dir / "backup.json"
        count = manager_with_memories.export_memories(output)
        assert output.exists()
        assert count == 3

    def test_export_json_structure(self, manager_with_memories, temp_dir):
        """Exported JSON must have correct top-level structure."""
        output = temp_dir / "backup.json"
        manager_with_memories.export_memories(output)
        data = json.loads(output.read_text())
        assert "user_id" in data
        assert "exported_at" in data
        assert "version" in data
        assert "memories" in data
        assert isinstance(data["memories"], list)

    def test_export_contains_all_memories(self, manager_with_memories, temp_dir):
        """All stored memories should appear in export."""
        output = temp_dir / "backup.json"
        manager_with_memories.export_memories(output)
        data = json.loads(output.read_text())
        assert len(data["memories"]) == 3

    def test_export_memory_fields(self, manager_with_memories, temp_dir):
        """Each exported memory must have all required fields."""
        output = temp_dir / "backup.json"
        manager_with_memories.export_memories(output)
        data = json.loads(output.read_text())
        required_fields = {"id", "text", "category", "source", "timestamp", "importance", "tags"}
        for mem in data["memories"]:
            assert required_fields.issubset(mem.keys()), (
                f"Memory missing fields: {required_fields - mem.keys()}"
            )

    def test_import_restores_memories(self, manager_with_memories, temp_dir, memory_config, mock_ollama_running, mock_embeddings):
        """import_memories() should restore all exported memories."""
        output = temp_dir / "backup.json"
        manager_with_memories.export_memories(output)

        # Create a fresh empty manager
        with patch("local_persona_memory.llm.OllamaEmbeddings"):
            with patch("local_persona_memory.llm.OllamaLLM"):
                fresh = PersonaMemoryManager(
                    user_id="fresh_user",
                    llm_config=LLMConfig(model="llama3"),
                    memory_config=memory_config,
                )
                fresh._llm.embed = mock_embeddings
                fresh._llm.embed_batch = lambda texts: [mock_embeddings(t) for t in texts]
                fresh._llm.generate = MagicMock(return_value="ok")

                assert fresh.memory_count() == 0
                imported = fresh.import_memories(output)
                assert imported == 3
                assert fresh.memory_count() == 3

    def test_import_merge_true_adds_to_existing(self, manager_with_memories, temp_dir, memory_config, mock_ollama_running, mock_embeddings):
        """import with merge=True should ADD to existing memories."""
        output = temp_dir / "backup.json"
        manager_with_memories.export_memories(output)

        with patch("local_persona_memory.llm.OllamaEmbeddings"):
            with patch("local_persona_memory.llm.OllamaLLM"):
                mgr = PersonaMemoryManager(
                    user_id="merge_user",
                    llm_config=LLMConfig(model="llama3"),
                    memory_config=memory_config,
                )
                mgr._llm.embed = mock_embeddings
                mgr._llm.embed_batch = lambda texts: [mock_embeddings(t) for t in texts]
                mgr._llm.generate = MagicMock(return_value="ok")
                mgr.remember("Pre-existing memory")
                assert mgr.memory_count() == 1
                mgr.import_memories(output, merge=True)
                assert mgr.memory_count() == 4  # 1 existing + 3 imported

    def test_import_merge_false_replaces(self, manager_with_memories, temp_dir, memory_config, mock_ollama_running, mock_embeddings):
        """import with merge=False should REPLACE all existing memories."""
        output = temp_dir / "backup.json"
        manager_with_memories.export_memories(output)

        with patch("local_persona_memory.llm.OllamaEmbeddings"):
            with patch("local_persona_memory.llm.OllamaLLM"):
                mgr = PersonaMemoryManager(
                    user_id="replace_user",
                    llm_config=LLMConfig(model="llama3"),
                    memory_config=memory_config,
                )
                mgr._llm.embed = mock_embeddings
                mgr._llm.embed_batch = lambda texts: [mock_embeddings(t) for t in texts]
                mgr._llm.generate = MagicMock(return_value="ok")
                mgr.remember("This should be wiped")
                mgr.import_memories(output, merge=False)
                assert mgr.memory_count() == 3  # only imported

    def test_import_nonexistent_file_raises(self, manager):
        """Importing from a missing file should raise FileNotFoundError."""
        with pytest.raises(FileNotFoundError):
            manager.import_memories("/nonexistent/path/memories.json")

    def test_export_empty_memories(self, manager, temp_dir):
        """Exporting with no memories should create valid JSON with empty list."""
        output = temp_dir / "empty.json"
        count = manager.export_memories(output)
        assert count == 0
        data = json.loads(output.read_text())
        assert data["memories"] == []


# ── Memory Summary ──────────────────────────────────────────────────────────

class TestMemorySummary:
    def test_summary_returns_string(self, manager_with_memories):
        """memory_summary() should return a non-empty string."""
        summary = manager_with_memories.memory_summary()
        assert isinstance(summary, str)
        assert len(summary) > 0

    def test_summary_with_no_memories(self, manager):
        """memory_summary() with no memories should return a friendly message."""
        result = manager.memory_summary()
        assert "No memories" in result

    def test_summary_calls_generate(self, manager_with_memories):
        """memory_summary() should call the LLM generate method."""
        manager_with_memories.memory_summary()
        assert manager_with_memories._llm.generate.called
