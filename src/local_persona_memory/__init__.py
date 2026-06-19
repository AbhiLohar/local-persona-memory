"""
local-persona-memory v0.2.0
============================
Long-term personalized memory for ANY local LLM running via Ollama.

New in v0.2.0:
  - Conversation history tracking
  - Export / import memories to JSON
  - Callback hooks (on_remember, on_recall) for framework builders
  - memory_summary() — LLM-generated profile of stored memories
  - Fixed all deprecated langchain-community imports
  - No cloud dependencies — 100% local

Quick start:
    from local_persona_memory import PersonaMemoryManager

    mem = PersonaMemoryManager(user_id="alice", model="llama3")
    mem.remember("Alice prefers Python over JavaScript")
    print(mem.chat("What language should I use for my project?"))
"""

from .config import LLMConfig, MemoryConfig
from .exceptions import (
    DocumentIngestionError,
    MemoryStoreError,
    ModelNotFoundError,
    OllamaNotRunningError,
    UserNotFoundError,
)
from .ingestion import DocumentIngester
from .manager import PersonaMemoryManager
from .models import Memory, MemoryCategory, RecallResult

__version__ = "0.2.0"
__author__ = "Your Name"
__license__ = "MIT"

__all__ = [
    "PersonaMemoryManager",
    "MemoryConfig",
    "LLMConfig",
    "Memory",
    "MemoryCategory",
    "RecallResult",
    "DocumentIngester",
    "OllamaNotRunningError",
    "ModelNotFoundError",
    "MemoryStoreError",
    "DocumentIngestionError",
    "UserNotFoundError",
]
