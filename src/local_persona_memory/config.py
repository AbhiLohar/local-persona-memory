"""
config.py
---------
All configuration for the library lives here.

WHY THIS FILE EXISTS:
  Instead of scattering magic strings and numbers across the codebase,
  we centralise everything. If a user wants to change the chunk size,
  embedding model, or Ollama host, they change it in ONE place.

  This also makes the library work with ANY Ollama model — the model name
  is just a string that gets passed down. No hardcoded "phi3" anywhere.
"""

from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class LLMConfig:
    """
    Configuration for the local LLM via Ollama.

    Supports any model available in Ollama's library:
      - General:   llama3, llama3.1, llama3.2, mistral, gemma2, qwen2
      - Coding:    codellama, deepseek-coder, starcoder2
      - Small/fast: phi3, phi3.5, tinyllama, gemma2:2b
      - Large:     llama3:70b, mixtral, command-r

    Args:
        model: The Ollama model name (default: "llama3").
               Run `ollama list` in your terminal to see installed models.
        base_url: Where Ollama is running. Default is localhost.
                  Change this if Ollama runs on another machine or port.
        temperature: 0.0 = deterministic, 1.0 = creative.
                     For memory recall we want low (0.1-0.3).
                     For chat responses, medium (0.5-0.7) is fine.
        timeout: Seconds to wait for Ollama before giving up.
                 Larger models need more time on first load.
    """

    model: str = "llama3"
    base_url: str = "http://localhost:11434"
    temperature: float = 0.2
    timeout: int = 120
    context_window: int = 4096  # tokens — increase for larger models


@dataclass
class MemoryConfig:
    """
    Configuration for how memories are stored and retrieved.

    Args:
        persist_directory: Where ChromaDB saves data to disk.
                           This is what makes memory PERMANENT across sessions.
        collection_prefix:  ChromaDB collection name prefix per user.
        chunk_size:         How many characters per PDF chunk.
                            Smaller = more precise retrieval.
                            Larger = more context per chunk.
        chunk_overlap:      How many characters overlap between chunks.
                            Overlap prevents losing context at chunk boundaries.
        top_k_memories:     How many memories to retrieve per query.
        embedding_model:    Which Ollama embedding model to use.
                            "nomic-embed-text" is fast and good.
                            "mxbai-embed-large" is more accurate but slower.
        similarity_threshold: Min similarity score (0-1) to include a memory.
                              Prevents unrelated memories from being returned.
    """

    persist_directory: Path = field(
        default_factory=lambda: Path.home() / ".local_persona_memory"
    )
    collection_prefix: str = "persona"
    chunk_size: int = 512
    chunk_overlap: int = 64
    top_k_memories: int = 5
    embedding_model: str = "nomic-embed-text"
    similarity_threshold: float = 0.3

    def __post_init__(self) -> None:
        # Ensure the persist directory exists when config is created
        self.persist_directory = Path(self.persist_directory)
        self.persist_directory.mkdir(parents=True, exist_ok=True)
