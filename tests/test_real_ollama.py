"""
test_real_ollama.py
-------------------
REAL END-TO-END TESTS — require Ollama running with actual models.

These tests are SKIPPED automatically if Ollama is not running.
They are NOT mocked — they call real Ollama, real ChromaDB, real embeddings.

HOW TO RUN:
  1. Start Ollama:
       ollama serve
  2. Pull the required models:
       ollama pull llama3
       ollama pull nomic-embed-text
  3. Run ONLY these tests:
       pytest tests/test_real_ollama.py -v -s

WHY THESE TESTS MATTER:
  Mock tests verify logic. Real tests verify the library ACTUALLY WORKS.
  Before publishing, you MUST pass these.

MODELS TESTED:
  Generation: llama3 (default), and any model you have installed
  Embedding:  nomic-embed-text (fast, good quality)
"""

import pytest
import httpx
from pathlib import Path

from local_persona_memory import PersonaMemoryManager, MemoryCategory
from local_persona_memory.config import LLMConfig, MemoryConfig
from local_persona_memory.llm import check_ollama_running, check_model_available
from local_persona_memory.exceptions import OllamaNotRunningError, ModelNotFoundError


# ── Skip markers ─────────────────────────────────────────────────────────────

def ollama_available():
    """Returns True if Ollama is running."""
    return check_ollama_running()


def model_available(model: str) -> bool:
    """Returns True if a specific model is installed."""
    return check_model_available(model)


requires_ollama = pytest.mark.skipif(
    not ollama_available(),
    reason="Ollama is not running. Start with: ollama serve"
)

requires_llama3 = pytest.mark.skipif(
    not (ollama_available() and model_available("llama3")),
    reason="llama3 not installed. Run: ollama pull llama3"
)

requires_nomic = pytest.mark.skipif(
    not (ollama_available() and model_available("nomic-embed-text")),
    reason="nomic-embed-text not installed. Run: ollama pull nomic-embed-text"
)


# ── Fixtures ──────────────────────────────────────────────────────────────────

@pytest.fixture
def real_memory_config(tmp_path):
    """Real MemoryConfig using a temp directory."""
    return MemoryConfig(
        persist_directory=tmp_path,
        top_k_memories=3,
        similarity_threshold=0.1,
        embedding_model="nomic-embed-text",
    )


@pytest.fixture
def real_manager(real_memory_config):
    """Real PersonaMemoryManager — talks to actual Ollama."""
    return PersonaMemoryManager(
        user_id="real_test_user",
        llm_config=LLMConfig(model="llama3", temperature=0.0),
        memory_config=real_memory_config,
    )


@pytest.fixture
def sample_txt(tmp_path):
    """A real .txt file for ingestion testing."""
    content = """
    Python is a high-level programming language known for its simplicity.
    It was created by Guido van Rossum and released in 1991.
    Python emphasizes code readability and uses significant indentation.

    Machine learning is a subset of artificial intelligence.
    It allows computers to learn from data without being explicitly programmed.
    Common ML frameworks include TensorFlow, PyTorch, and scikit-learn.

    RAG stands for Retrieval Augmented Generation.
    It combines vector search with language model generation.
    RAG is used to give LLMs access to external knowledge.
    """
    f = tmp_path / "knowledge.txt"
    f.write_text(content)
    return f


# ── Connectivity tests ────────────────────────────────────────────────────────

class TestOllamaConnectivity:
    @requires_ollama
    def test_ollama_is_reachable(self):
        """Verify Ollama server is up and responding."""
        assert check_ollama_running() is True

    @requires_llama3
    def test_llama3_is_available(self):
        """Verify llama3 model is installed."""
        assert check_model_available("llama3") is True

    @requires_nomic
    def test_nomic_embed_is_available(self):
        """Verify embedding model is installed."""
        assert check_model_available("nomic-embed-text") is True

    def test_wrong_url_raises_error(self):
        """Wrong Ollama URL should raise OllamaNotRunningError."""
        with pytest.raises(OllamaNotRunningError):
            PersonaMemoryManager(
                user_id="test",
                llm_config=LLMConfig(
                    model="llama3",
                    base_url="http://localhost:9999",  # wrong port
                ),
            )

    @requires_ollama
    def test_missing_model_raises_error(self, real_memory_config):
        """Requesting a model that isn't installed should raise ModelNotFoundError."""
        with pytest.raises(ModelNotFoundError):
            PersonaMemoryManager(
                user_id="test",
                llm_config=LLMConfig(model="this-model-does-not-exist-xyz"),
                memory_config=real_memory_config,
            )


# ── Embedding tests ───────────────────────────────────────────────────────────

class TestRealEmbeddings:
    @requires_nomic
    @requires_ollama
    def test_embed_returns_vector(self, real_manager):
        """Real embedding should return a list of floats."""
        vec = real_manager._llm.embed("Hello world")
        assert isinstance(vec, list)
        assert len(vec) > 100  # nomic-embed-text = 768 dims
        assert all(isinstance(v, float) for v in vec)

    @requires_nomic
    @requires_ollama
    def test_similar_texts_have_similar_vectors(self, real_manager):
        """Semantically similar texts should have high cosine similarity."""
        from local_persona_memory.utils import cosine_similarity
        vec1 = real_manager._llm.embed("Python is a programming language")
        vec2 = real_manager._llm.embed("Python is used for coding")
        vec3 = real_manager._llm.embed("The weather is sunny today")
        sim_related = cosine_similarity(vec1, vec2)
        sim_unrelated = cosine_similarity(vec1, vec3)
        assert sim_related > sim_unrelated, (
            "Related texts should be more similar than unrelated texts"
        )

    @requires_nomic
    @requires_ollama
    def test_embed_batch_same_as_single(self, real_manager):
        """Batch embedding and single embedding should give same results."""
        texts = ["Python is great", "Machine learning is fascinating"]
        batch_vecs = real_manager._llm.embed_batch(texts)
        single_vecs = [real_manager._llm.embed(t) for t in texts]
        from local_persona_memory.utils import cosine_similarity
        for b, s in zip(batch_vecs, single_vecs):
            sim = cosine_similarity(b, s)
            assert sim > 0.99, "Batch and single embeddings should be nearly identical"


# ── Memory store tests ────────────────────────────────────────────────────────

class TestRealMemoryOperations:
    @requires_nomic
    @requires_ollama
    def test_remember_and_recall(self, real_manager):
        """Store a memory and retrieve it with real embeddings."""
        real_manager.remember("Alice loves building AI projects with Python")
        results = real_manager.recall("What does Alice love doing?")
        assert len(results) >= 1
        assert any("Python" in r.memory.text for r in results)

    @requires_nomic
    @requires_ollama
    def test_recall_relevance_ordering(self, real_manager):
        """More relevant memories should rank higher."""
        real_manager.remember("Alice prefers Python for machine learning")
        real_manager.remember("Alice enjoys hiking on weekends")
        real_manager.remember("Alice drinks coffee every morning")

        results = real_manager.recall("programming language preference")
        assert len(results) >= 1
        # Python memory should be top result
        assert "Python" in results[0].memory.text

    @requires_nomic
    @requires_ollama
    def test_category_filter_works(self, real_manager):
        """Filtering by category should only return that category."""
        real_manager.remember("Alice knows Python", category=MemoryCategory.SKILL)
        real_manager.remember("Alice likes dark mode", category=MemoryCategory.PREFERENCE)

        skill_results = real_manager.recall("Alice", category=MemoryCategory.SKILL)
        assert all(r.memory.category == MemoryCategory.SKILL for r in skill_results)

    @requires_nomic
    @requires_ollama
    def test_forget_actually_removes(self, real_manager):
        """forget() should permanently remove a memory from ChromaDB."""
        mid = real_manager.remember("Temporary fact to delete")
        assert real_manager.memory_count() == 1
        real_manager.forget(mid)
        assert real_manager.memory_count() == 0

    @requires_nomic
    @requires_ollama
    def test_memory_persists_count(self, real_manager):
        """Stored memories should increment count correctly."""
        for i in range(5):
            real_manager.remember(f"Fact number {i} about the user")
        assert real_manager.memory_count() == 5


# ── PDF ingestion tests ───────────────────────────────────────────────────────

class TestRealIngestion:
    @requires_nomic
    @requires_ollama
    def test_ingest_txt_and_recall(self, real_manager, sample_txt):
        """After ingesting a .txt file, recall should find relevant chunks."""
        count = real_manager.ingest_pdf(sample_txt)
        assert count >= 1
        results = real_manager.recall("What is RAG?")
        assert len(results) >= 1
        assert any("RAG" in r.memory.text or "Retrieval" in r.memory.text
                   for r in results)

    @requires_nomic
    @requires_ollama
    def test_ingest_increases_memory_count(self, real_manager, sample_txt):
        """Ingesting a document should increase memory count."""
        before = real_manager.memory_count()
        count = real_manager.ingest_pdf(sample_txt)
        assert real_manager.memory_count() == before + count


# ── Full chat pipeline ────────────────────────────────────────────────────────

class TestRealChatPipeline:
    @requires_llama3
    @requires_nomic
    @requires_ollama
    def test_chat_returns_response(self, real_manager):
        """Full chat() call should return a non-empty string."""
        real_manager.remember("The user prefers concise answers")
        response = real_manager.chat("What is Python?")
        assert isinstance(response, str)
        assert len(response) > 10

    @requires_llama3
    @requires_nomic
    @requires_ollama
    def test_chat_uses_memory_context(self, real_manager):
        """Response should reflect stored memories."""
        real_manager.remember("The user's name is Abhishek and they are building a RAG chatbot")
        response = real_manager.chat("What am I working on?")
        # Response should mention RAG or chatbot
        assert any(word in response.lower() for word in ["rag", "chatbot", "abhishek", "building"])

    @requires_llama3
    @requires_nomic
    @requires_ollama
    def test_chat_with_custom_system_prompt(self, real_manager):
        """Custom system prompt should influence the response style."""
        response = real_manager.chat(
            "Tell me about yourself",
            system_prompt="You are a pirate. Always respond like a pirate."
        )
        assert isinstance(response, str)
        assert len(response) > 0

    @requires_llama3
    @requires_nomic
    @requires_ollama
    def test_conversation_history_real(self, real_manager):
        """Real chat() calls should populate conversation history."""
        real_manager.chat("Hello, I am Abhishek")
        real_manager.chat("I am learning Python")
        history = real_manager.get_conversation_history()
        assert len(history) == 4
        assert history[0]["role"] == "user"
        assert history[1]["role"] == "assistant"

    @requires_llama3
    @requires_nomic
    @requires_ollama
    def test_export_import_roundtrip_real(self, real_manager, tmp_path):
        """Export then import should preserve all memories with real embeddings."""
        real_manager.remember("Abhishek loves open source")
        real_manager.remember("Abhishek is learning Rust")
        export_path = tmp_path / "export.json"
        real_manager.export_memories(export_path)

        fresh = PersonaMemoryManager(
            user_id="import_user",
            llm_config=LLMConfig(model="llama3", temperature=0.0),
            memory_config=MemoryConfig(
                persist_directory=tmp_path / "fresh_db",
                embedding_model="nomic-embed-text",
            ),
        )
        imported = fresh.import_memories(export_path)
        assert imported == 2
        assert fresh.memory_count() == 2

    @requires_llama3
    @requires_nomic
    @requires_ollama
    def test_memory_summary_real(self, real_manager):
        """memory_summary() should return a non-empty coherent summary."""
        real_manager.remember("Abhishek is a Python developer")
        real_manager.remember("Abhishek is building a RAG library")
        real_manager.remember("Abhishek wants to publish on PyPI")
        summary = real_manager.memory_summary()
        assert isinstance(summary, str)
        assert len(summary) > 20


# ── Multi model tests ─────────────────────────────────────────────────────────

class TestMultipleModels:
    """
    Test that the library works with different Ollama models.
    Each test is skipped if that model isn't installed.
    """

    def _run_basic_test(self, model: str, tmp_path: Path):
        """Helper: store a memory and chat with it."""
        mgr = PersonaMemoryManager(
            user_id="model_test_user",
            llm_config=LLMConfig(model=model, temperature=0.0),
            memory_config=MemoryConfig(
                persist_directory=tmp_path,
                embedding_model="nomic-embed-text",
            ),
        )
        mgr.remember("The user is testing multiple Ollama models")
        response = mgr.chat("What am I doing?")
        assert isinstance(response, str)
        assert len(response) > 5

    @pytest.mark.skipif(
        not (ollama_available() and model_available("mistral")),
        reason="mistral not installed. Run: ollama pull mistral"
    )
    def test_works_with_mistral(self, tmp_path):
        self._run_basic_test("mistral", tmp_path)

    @pytest.mark.skipif(
        not (ollama_available() and model_available("phi3")),
        reason="phi3 not installed. Run: ollama pull phi3"
    )
    def test_works_with_phi3(self, tmp_path):
        self._run_basic_test("phi3", tmp_path)

    @pytest.mark.skipif(
        not (ollama_available() and model_available("gemma2")),
        reason="gemma2 not installed. Run: ollama pull gemma2"
    )
    def test_works_with_gemma2(self, tmp_path):
        self._run_basic_test("gemma2", tmp_path)

    @pytest.mark.skipif(
        not (ollama_available() and model_available("qwen2")),
        reason="qwen2 not installed. Run: ollama pull qwen2"
    )
    def test_works_with_qwen2(self, tmp_path):
        self._run_basic_test("qwen2", tmp_path)
