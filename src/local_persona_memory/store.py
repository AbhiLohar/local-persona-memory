"""
store.py
--------
ChromaDB abstraction layer — the "database" for memories.

WHY THIS FILE EXISTS:
  We don't want the rest of the codebase to know about ChromaDB directly.
  If tomorrow someone wants to swap ChromaDB for Qdrant or Pinecone,
  they only change THIS file. Everything else stays the same.
  This is called the Repository Pattern — a core software design principle.

WHAT CHROMADB DOES:
  Normal databases store text and search by exact match.
  ChromaDB stores EMBEDDINGS (vectors = lists of numbers that represent
  meaning) and searches by SIMILARITY. So "user likes Python" and
  "user prefers Python over JS" are considered related — not by keyword
  match but by semantic meaning.

  This is what makes memory retrieval smart instead of dumb.
"""

from typing import Optional
import chromadb
from chromadb.config import Settings

from .config import MemoryConfig
from .models import Memory, RecallResult, MemoryCategory
from .exceptions import MemoryStoreError


class MemoryStore:
    """
    Wraps ChromaDB to provide simple memory storage and retrieval.

    Each user gets their own ChromaDB collection, so memories are
    completely isolated between users.

    Args:
        user_id: Unique identifier for the user. Used to name the collection.
        config:  MemoryConfig object with chunk sizes, paths, etc.
    """

    def __init__(self, user_id: str, config: MemoryConfig) -> None:
        self.user_id = user_id
        self.config = config
        self._collection_name = f"{config.collection_prefix}_{user_id}"

        # Initialize persistent ChromaDB client
        # persist_directory means memories SURVIVE between Python sessions
        try:
            self._client = chromadb.PersistentClient(
                path=str(config.persist_directory),
                settings=Settings(anonymized_telemetry=False),
            )
            # get_or_create: safe to call multiple times,
            # won't duplicate the collection
            self._collection = self._client.get_or_create_collection(
                name=self._collection_name,
                metadata={"hnsw:space": "cosine"},  # cosine = best for text similarity
            )
        except Exception as e:
            raise MemoryStoreError(f"Failed to initialize ChromaDB: {e}") from e

    def add(self, memory: Memory, embedding: list[float]) -> str:
        """
        Store a memory with its embedding vector.

        Args:
            memory: The Memory object to store.
            embedding: The vector representation from the embedding model.
                       This is what enables similarity search.

        Returns:
            The memory ID (UUID string).

        WHY WE NEED THE EMBEDDING:
            ChromaDB can generate embeddings itself, but we generate them
            via Ollama so we use the same embedding model for both storage
            and retrieval. Mismatched models = bad results.
        """
        try:
            self._collection.add(
                ids=[memory.id],
                documents=[memory.text],
                embeddings=[embedding],
                metadatas=[memory.to_chroma_metadata()],
            )
            return memory.id
        except Exception as e:
            raise MemoryStoreError(f"Failed to store memory: {e}") from e

    def search(
        self,
        query_embedding: list[float],
        top_k: int = 5,
        category: Optional[MemoryCategory] = None,
        min_similarity: float = 0.3,
    ) -> list[RecallResult]:
        """
        Find memories similar to the query.

        Args:
            query_embedding: Vector of the search query.
            top_k: Maximum number of memories to return.
            category: Optional filter — only return memories of this category.
            min_similarity: Minimum similarity score. Filters out irrelevant matches.

        Returns:
            List of RecallResult sorted by relevance (most relevant first).

        HOW SIMILARITY SEARCH WORKS:
            ChromaDB computes cosine similarity between the query vector and
            every stored memory vector. Score of 1.0 = identical, 0.0 = unrelated.
            We return the top_k highest-scoring memories above the threshold.
        """
        try:
            if category:
                where_filter = {
                    "$and": [
                        {"user_id": self.user_id},
                        {"category": category.value},
                    ]
                }
            else:
                where_filter = {"user_id": self.user_id}
            results = self._collection.query(
                query_embeddings=[query_embedding],
                n_results=min(top_k, self._collection.count() or 1),
                where=where_filter,
                include=["documents", "metadatas", "distances"],
            )

            recall_results = []
            docs = results["documents"][0] if results["documents"] else []
            metas = results["metadatas"][0] if results["metadatas"] else []
            distances = results["distances"][0] if results["distances"] else []
            ids = results["ids"][0] if results["ids"] else []

            for doc, meta, distance, doc_id in zip(docs, metas, distances, ids):
                # ChromaDB returns DISTANCE (lower = more similar)
                # We convert to SIMILARITY (higher = more similar) for clarity
                similarity = min(1.0, max(0.0, 1.0 - distance))
                if similarity >= min_similarity:
                    memory = Memory.from_chroma_result(doc, meta, doc_id)
                    recall_results.append(
                        RecallResult(memory=memory, similarity_score=similarity)
                    )

            return sorted(recall_results, key=lambda r: r.similarity_score, reverse=True)

        except Exception as e:
            raise MemoryStoreError(f"Failed to search memories: {e}") from e

    def delete(self, memory_id: str) -> None:
        """Delete a specific memory by ID."""
        try:
            self._collection.delete(ids=[memory_id])
        except Exception as e:
            raise MemoryStoreError(f"Failed to delete memory {memory_id}: {e}") from e

    def delete_all(self) -> None:
        """Delete ALL memories for this user. Irreversible."""
        try:
            self._client.delete_collection(self._collection_name)
            self._collection = self._client.get_or_create_collection(
                name=self._collection_name,
                metadata={"hnsw:space": "cosine"},
            )
        except Exception as e:
            raise MemoryStoreError(f"Failed to clear memories: {e}") from e

    def count(self) -> int:
        """Return total number of memories stored for this user."""
        return self._collection.count()

    def list_all(self) -> list[Memory]:
        """Return all memories for this user (use sparingly — can be large)."""
        try:
            results = self._collection.get(
                where={"user_id": self.user_id},
                include=["documents", "metadatas"],
            )
            memories = []
            for doc, meta, doc_id in zip(
                results["documents"], results["metadatas"], results["ids"]
            ):
                memories.append(Memory.from_chroma_result(doc, meta, doc_id))
            return memories
        except Exception as e:
            raise MemoryStoreError(f"Failed to list memories: {e}") from e
