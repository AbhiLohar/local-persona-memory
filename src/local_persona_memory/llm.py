"""
llm.py
------
Interface to Ollama — works with ANY model, not just phi3.

WHY THIS FILE EXISTS:
  This is the single point where our code talks to Ollama.
  It handles two separate tasks:
    1. EMBEDDINGS: converting text → vectors (for memory storage/search)
    2. GENERATION: asking the LLM to generate a response

  By separating these, we can use a fast small model for embeddings
  (e.g. nomic-embed-text) and a larger smarter model for responses
  (e.g. llama3, mistral) independently.

SUPPORTED MODELS (anything in `ollama list`):
  phi3, phi3.5, llama3, llama3.1, llama3.2, mistral, mistral-nemo,
  gemma2, gemma2:2b, qwen2, qwen2.5, deepseek-r1, codellama,
  deepseek-coder, starcoder2, command-r, solar, yi, vicuna...
"""

import httpx
from tenacity import retry, stop_after_attempt, wait_exponential
from langchain_ollama import OllamaLLM, OllamaEmbeddings

from .config import LLMConfig, MemoryConfig
from .exceptions import OllamaNotRunningError, ModelNotFoundError


def check_ollama_running(base_url: str = "http://localhost:11434") -> bool:
    """
    Check if Ollama server is reachable before making any calls.

    WHY: If Ollama isn't running, we get a cryptic connection error deep
    inside langchain. Better to check early and give a clear message.
    """
    try:
        response = httpx.get(f"{base_url}/api/tags", timeout=5.0)
        return response.status_code == 200
    except (httpx.ConnectError, httpx.TimeoutException):
        return False


def check_model_available(model: str, base_url: str = "http://localhost:11434") -> bool:
    """
    Check if a specific model is installed in Ollama.
    
    The Ollama API returns a list of installed models at /api/tags.
    We check if our model name appears in that list.
    """
    try:
        response = httpx.get(f"{base_url}/api/tags", timeout=5.0)
        if response.status_code != 200:
            return False
        data = response.json()
        installed_models = [m["name"].split(":")[0] for m in data.get("models", [])]
        # Strip tag from requested model too (e.g. "llama3:8b" → "llama3")
        requested_base = model.split(":")[0]
        return requested_base in installed_models
    except Exception:
        return False


class OllamaInterface:
    """
    Unified interface to Ollama for both embeddings and text generation.

    This class is model-agnostic — pass any model name from the Ollama library.

    Args:
        llm_config:    Configuration for the generation model.
        memory_config: Configuration for the embedding model.

    Example:
        interface = OllamaInterface(
            llm_config=LLMConfig(model="llama3"),
            memory_config=MemoryConfig(embedding_model="nomic-embed-text"),
        )
        vec = interface.embed("user likes coffee")
        response = interface.generate("What does the user like?", context=["user likes coffee"])
    """

    def __init__(self, llm_config: LLMConfig, memory_config: MemoryConfig) -> None:
        self.llm_config = llm_config
        self.memory_config = memory_config

        # Validate Ollama is reachable before doing anything else
        if not check_ollama_running(llm_config.base_url):
            raise OllamaNotRunningError(llm_config.base_url)

        # Validate the generation model is installed
        if not check_model_available(llm_config.model, llm_config.base_url):
            raise ModelNotFoundError(llm_config.model)

        # Validate the embedding model is installed
        if not check_model_available(memory_config.embedding_model, llm_config.base_url):
            raise ModelNotFoundError(memory_config.embedding_model)

        # LangChain wrappers — these handle the actual HTTP calls
        self._embeddings = OllamaEmbeddings(
            model=memory_config.embedding_model,
            base_url=llm_config.base_url,
        )
        self._llm = OllamaLLM(
            model=llm_config.model,
            base_url=llm_config.base_url,
            temperature=llm_config.temperature,
            timeout=llm_config.timeout,
            num_ctx=llm_config.context_window,
        )

    @retry(
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=2, max=10),
    )
    def embed(self, text: str) -> list[float]:
        """
        Convert text to a vector embedding.

        @retry means: if Ollama fails (timeout, overload), try again up to
        3 times with exponential backoff (2s, 4s, 8s between attempts).
        This makes the library robust to temporary Ollama hiccups.

        Args:
            text: Any string to embed.

        Returns:
            List of floats (the vector). Length depends on embedding model.
            nomic-embed-text → 768 dimensions
            mxbai-embed-large → 1024 dimensions
        """
        return self._embeddings.embed_query(text)

    def embed_batch(self, texts: list[str]) -> list[list[float]]:
        """
        Embed multiple texts at once — more efficient than calling embed() in a loop.
        Used when ingesting PDF chunks.
        """
        return self._embeddings.embed_documents(texts)

    @retry(
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=2, max=10),
    )
    def generate(
        self,
        query: str,
        context_memories: list[str],
        system_prompt: str | None = None,
    ) -> str:
        """
        Generate a response using retrieved memories as context.

        This is the RAG step: we combine the user's query with
        relevant memories to generate a personalised response.

        Args:
            query: What the user asked.
            context_memories: List of relevant memory strings retrieved from ChromaDB.
            system_prompt: Optional custom system prompt. Defaults to a
                           general personalised assistant prompt.

        Returns:
            Generated response string.
        """
        if not system_prompt:
            system_prompt = (
                "You are a personalized AI assistant with memory of the user. "
                "Use the provided memories to give relevant, personalized responses. "
                "If the memories don't contain relevant info, answer from your knowledge. "
                "Be concise and helpful."
            )

        # Build the context block from memories
        if context_memories:
            memory_block = "\n".join(f"- {m}" for m in context_memories)
            full_prompt = (
                f"{system_prompt}\n\n"
                f"What I remember about this user:\n{memory_block}\n\n"
                f"User: {query}\nAssistant:"
            )
        else:
            full_prompt = f"{system_prompt}\n\nUser: {query}\nAssistant:"

        return self._llm.invoke(full_prompt)

    @property
    def model_name(self) -> str:
        return self.llm_config.model

    @property
    def embedding_model_name(self) -> str:
        return self.memory_config.embedding_model
