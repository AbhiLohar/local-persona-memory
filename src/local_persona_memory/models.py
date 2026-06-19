"""
models.py
---------
Data models (shapes of data) used throughout the library.

WHY THIS FILE EXISTS:
  Pydantic models act like smart dictionaries. They:
    1. Validate data automatically (wrong type = clear error, not silent bug)
    2. Serialize to/from JSON easily (for storing in ChromaDB metadata)
    3. Give editors autocomplete (developer experience)
    4. Document exactly what data looks like

  Think of these as "blueprints" for memory objects.
"""

from datetime import datetime
from enum import Enum
from typing import Optional
from pydantic import BaseModel, Field
import uuid


class MemoryCategory(str, Enum):
    """
    Categories help organise and filter memories.

    WHY ENUM:
      If we used plain strings ("preference", "Preference", "PREFERENCE")
      we'd get bugs from typos. Enum forces valid values only.
    """

    PREFERENCE = "preference"       # "user likes dark mode"
    FACT = "fact"                   # "user's name is Alice"
    SKILL = "skill"                 # "user knows Python and JavaScript"
    GOAL = "goal"                   # "user wants to build a SaaS product"
    CONTEXT = "context"             # "user is working on a RAG project"
    DOCUMENT = "document"           # chunk ingested from a PDF
    CONVERSATION = "conversation"   # summary of a past chat
    GENERAL = "general"             # anything that doesn't fit above


class Memory(BaseModel):
    """
    A single memory unit stored in ChromaDB.

    This is what every memory looks like — whether it's a user preference,
    a fact from a PDF, or a conversation summary.
    """

    id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    user_id: str
    text: str                                       # the actual memory content
    category: MemoryCategory = MemoryCategory.GENERAL
    source: str = "user"                            # "user", "pdf", "conversation"
    source_file: Optional[str] = None              # filename if from PDF
    timestamp: datetime = Field(default_factory=datetime.now)
    importance: float = Field(default=1.0, ge=0.0, le=1.0)  # 0=low, 1=high
    tags: list[str] = Field(default_factory=list)

    def to_chroma_metadata(self) -> dict:
        """
        Convert to a flat dict for ChromaDB metadata storage.

        WHY: ChromaDB metadata must be flat (no nested objects).
        We convert datetime to ISO string, enum to string value, etc.
        """
        return {
            "user_id": self.user_id,
            "category": self.category.value,
            "source": self.source,
            "source_file": self.source_file or "",
            "timestamp": self.timestamp.isoformat(),
            "importance": self.importance,
            "tags": ",".join(self.tags),
        }

    @classmethod
    def from_chroma_result(cls, doc: str, metadata: dict, doc_id: str) -> "Memory":
        """Reconstruct a Memory from a ChromaDB query result."""
        return cls(
            id=doc_id,
            user_id=metadata["user_id"],
            text=doc,
            category=MemoryCategory(metadata.get("category", "general")),
            source=metadata.get("source", "user"),
            source_file=metadata.get("source_file") or None,
            timestamp=datetime.fromisoformat(metadata["timestamp"]),
            importance=float(metadata.get("importance", 1.0)),
            tags=metadata.get("tags", "").split(",") if metadata.get("tags") else [],
        )


class RecallResult(BaseModel):
    """
    What gets returned when you ask for memories.
    Includes the memory AND how relevant it was to the query.
    """

    memory: Memory
    similarity_score: float = Field(ge=0.0, le=1.0)

    @property
    def is_highly_relevant(self) -> bool:
        return self.similarity_score >= 0.7
