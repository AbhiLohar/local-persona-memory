"""
manager.py
----------
The main class users interact with. Orchestrates all other modules.

CHANGES IN v0.2.0:
  - Added conversation history tracking
  - Added export_memories() / import_memories() for backup/transfer
  - Added on_remember / on_recall callback hooks for framework builders
  - Added add_conversation() and get_conversation_history()
  - Added memory_summary() — asks LLM to summarise all stored memories
"""

from pathlib import Path
from typing import Optional, Callable
from datetime import datetime
import json
from rich.console import Console

from .config import LLMConfig, MemoryConfig
from .models import Memory, MemoryCategory, RecallResult
from .store import MemoryStore
from .llm import OllamaInterface
from .ingestion import DocumentIngester

console = Console()


class PersonaMemoryManager:
    """
    Long-term personalized memory manager for ANY local LLM via Ollama.

    v0.2.0 adds:
      - Conversation history
      - Export / import memories (JSON)
      - Callback hooks for framework builders
      - memory_summary()

    Args:
        user_id:       Unique identifier for the user.
        model:         Any Ollama model name. Default: "llama3"
        llm_config:    Advanced LLM config (optional).
        memory_config: Advanced memory config (optional).
        on_remember:   Callback fired after every remember() call.
                       Signature: (fact: str, memory_id: str) -> None
        on_recall:     Callback fired after every recall() call.
                       Signature: (query: str, results: list[RecallResult]) -> None

    Basic example:
        mem = PersonaMemoryManager(user_id="alice", model="llama3")
        mem.remember("Alice prefers Python")
        print(mem.chat("What language should I use?"))

    Framework builder example:
        def log_memory(fact, memory_id):
            print(f"[LOG] Stored: {fact}")

        mem = PersonaMemoryManager(
            user_id="alice",
            model="llama3",
            on_remember=log_memory,
        )
    """

    def __init__(
        self,
        user_id: str,
        model: str = "llama3",
        llm_config: Optional[LLMConfig] = None,
        memory_config: Optional[MemoryConfig] = None,
        on_remember: Optional[Callable[[str, str], None]] = None,
        on_recall: Optional[Callable[[str, list], None]] = None,
    ) -> None:
        self.user_id = user_id
        self.llm_config = llm_config or LLMConfig(model=model)
        self.memory_config = memory_config or MemoryConfig()

        # v0.2.0 — callback hooks
        self._on_remember = on_remember
        self._on_recall = on_recall

        # v0.2.0 — in-session conversation history
        self._conversation_history: list[dict] = []

        self._llm = OllamaInterface(self.llm_config, self.memory_config)
        self._store = MemoryStore(user_id=user_id, config=self.memory_config)
        self._ingester = DocumentIngester(config=self.memory_config)

    # ------------------------------------------------------------------ #
    #  Core API                                                             #
    # ------------------------------------------------------------------ #

    def remember(
        self,
        fact: str,
        category: MemoryCategory = MemoryCategory.GENERAL,
        importance: float = 1.0,
        tags: list[str] | None = None,
    ) -> str:
        """
        Store a new memory about the user.

        Args:
            fact:       Clear factual statement about the user.
            category:   Type of memory (PREFERENCE, SKILL, GOAL, etc.)
            importance: 0.0–1.0. Higher = retrieved more aggressively.
            tags:       Optional labels for filtering.

        Returns:
            Memory ID (UUID) — save if you want to delete it later.
        """
        memory = Memory(
            user_id=self.user_id,
            text=fact,
            category=category,
            importance=importance,
            tags=tags or [],
        )
        embedding = self._llm.embed(fact)
        memory_id = self._store.add(memory, embedding)
        console.print(f"[green]✓[/green] Remembered: {fact[:70]}")

        # Fire callback if set
        if self._on_remember:
            self._on_remember(fact, memory_id)

        return memory_id

    def recall(
        self,
        query: str,
        top_k: Optional[int] = None,
        category: Optional[MemoryCategory] = None,
    ) -> list[RecallResult]:
        """
        Find memories relevant to a query using vector similarity search.

        Args:
            query:    Natural language question or topic.
            top_k:    Max memories to return (default from config).
            category: Optional filter by memory type.

        Returns:
            List of RecallResult sorted by relevance (highest first).
        """
        query_embedding = self._llm.embed(query)
        results = self._store.search(
            query_embedding=query_embedding,
            top_k=top_k or self.memory_config.top_k_memories,
            category=category,
            min_similarity=self.memory_config.similarity_threshold,
        )

        if self._on_recall:
            self._on_recall(query, results)

        return results

    def chat(
        self,
        message: str,
        system_prompt: Optional[str] = None,
        remember_conversation: bool = True,
    ) -> str:
        """
        Send a message and get a memory-augmented response.

        Full RAG pipeline:
          1. Embed the message
          2. Retrieve relevant memories from ChromaDB
          3. Build prompt with memories as context
          4. Generate response via Ollama
          5. Optionally store conversation turn in history

        Args:
            message:                The user's message.
            system_prompt:          Custom system prompt.
            remember_conversation:  If True, saves this turn to history.

        Returns:
            Generated response string.
        """
        recall_results = self.recall(message)
        context_texts = [r.memory.text for r in recall_results]

        response = self._llm.generate(
            query=message,
            context_memories=context_texts,
            system_prompt=system_prompt,
        )

        # v0.2.0 — track conversation turns
        if remember_conversation:
            self._conversation_history.append({
                "role": "user",
                "content": message,
                "timestamp": datetime.now().isoformat(),
            })
            self._conversation_history.append({
                "role": "assistant",
                "content": response,
                "timestamp": datetime.now().isoformat(),
            })

        return response

    def ingest_pdf(self, file_path: str | Path) -> int:
        """
        Learn from a PDF, TXT, or MD document.
        Splits into chunks, embeds each, stores as DOCUMENT memories.

        Args:
            file_path: Path to .pdf, .txt, or .md file.

        Returns:
            Number of chunks stored.
        """
        path = Path(file_path)
        console.print(f"[blue]→[/blue] Ingesting {path.name}...")

        chunks = self._ingester.ingest(path, self.user_id)
        if not chunks:
            console.print("[yellow]Warning:[/yellow] No content extracted.")
            return 0

        texts = [chunk.text for chunk in chunks]
        embeddings = self._llm.embed_batch(texts)

        for chunk, embedding in zip(chunks, embeddings):
            self._store.add(chunk, embedding)

        console.print(
            f"[green]✓[/green] Ingested {len(chunks)} chunks from {path.name}"
        )
        return len(chunks)

    def forget(self, memory_id: str) -> None:
        """Delete a specific memory by ID."""
        self._store.delete(memory_id)
        console.print(f"[yellow]✗[/yellow] Forgot memory: {memory_id}")

    def forget_all(self) -> None:
        """Delete ALL memories for this user. Cannot be undone."""
        self._store.delete_all()
        console.print(f"[red]✗[/red] Cleared all memories for: {self.user_id}")

    # ------------------------------------------------------------------ #
    #  v0.2.0 — Conversation history                                        #
    # ------------------------------------------------------------------ #

    def add_conversation(self, user_message: str, assistant_response: str) -> None:
        """
        Manually add a conversation turn to history.
        Useful for framework builders who manage chat outside this class.

        Args:
            user_message:       What the user said.
            assistant_response: What the assistant replied.
        """
        self._conversation_history.append({
            "role": "user",
            "content": user_message,
            "timestamp": datetime.now().isoformat(),
        })
        self._conversation_history.append({
            "role": "assistant",
            "content": assistant_response,
            "timestamp": datetime.now().isoformat(),
        })

    def get_conversation_history(self, last_n: int = 10) -> list[dict]:
        """
        Return the last N conversation turns.

        Args:
            last_n: How many turns to return (default 10).
                    Each turn = one user message + one assistant reply = 2 items.

        Returns:
            List of dicts with keys: role, content, timestamp.
        """
        return self._conversation_history[-(last_n * 2):]

    def clear_conversation_history(self) -> None:
        """Clear in-session conversation history (does not delete memories)."""
        self._conversation_history = []

    # ------------------------------------------------------------------ #
    #  v0.2.0 — Export / Import                                             #
    # ------------------------------------------------------------------ #

    def export_memories(self, output_path: str | Path) -> int:
        """
        Export all memories to a JSON file for backup or transfer.

        WHY: Users should own their data. This lets them:
          - Back up memories before reinstalling
          - Transfer memories between machines
          - Inspect what the AI knows about them

        Args:
            output_path: Path to write the JSON file.

        Returns:
            Number of memories exported.
        """
        memories = self._store.list_all()
        data = {
            "user_id": self.user_id,
            "exported_at": datetime.now().isoformat(),
            "version": "0.2.0",
            "memories": [
                {
                    "id": m.id,
                    "text": m.text,
                    "category": m.category.value,
                    "source": m.source,
                    "source_file": m.source_file,
                    "timestamp": m.timestamp.isoformat(),
                    "importance": m.importance,
                    "tags": m.tags,
                }
                for m in memories
            ],
        }
        output = Path(output_path)
        output.write_text(json.dumps(data, indent=2), encoding="utf-8")
        console.print(f"[green]✓[/green] Exported {len(memories)} memories to {output.name}")
        return len(memories)

    def import_memories(self, input_path: str | Path, merge: bool = True) -> int:
        """
        Import memories from a JSON file previously exported with export_memories().

        Args:
            input_path: Path to the JSON file.
            merge:      If True, adds to existing memories (default).
                        If False, clears all memories first then imports.

        Returns:
            Number of memories imported.
        """
        input_file = Path(input_path)
        if not input_file.exists():
            raise FileNotFoundError(f"Import file not found: {input_file}")

        data = json.loads(input_file.read_text(encoding="utf-8"))

        if not merge:
            self._store.delete_all()

        imported = 0
        for item in data.get("memories", []):
            try:
                memory = Memory(
                    user_id=self.user_id,
                    text=item["text"],
                    category=MemoryCategory(item.get("category", "general")),
                    source=item.get("source", "import"),
                    source_file=item.get("source_file"),
                    importance=float(item.get("importance", 1.0)),
                    tags=item.get("tags", []),
                )
                embedding = self._llm.embed(memory.text)
                self._store.add(memory, embedding)
                imported += 1
            except Exception as e:
                console.print(f"[yellow]Warning:[/yellow] Skipped memory: {e}")

        console.print(f"[green]✓[/green] Imported {imported} memories")
        return imported

    def memory_summary(self) -> str:
        """
        Ask the LLM to generate a human-readable summary of all stored memories.

        Useful for:
          - Showing users what the AI knows about them
          - Debugging what's in the memory store
          - Building "profile" views in apps

        Returns:
            A natural language summary string.
        """
        all_memories = self._store.list_all()
        if not all_memories:
            return "No memories stored yet."

        memory_text = "\n".join(f"- [{m.category.value}] {m.text}" for m in all_memories)
        prompt = (
            f"Here are all the memories stored about this user:\n\n"
            f"{memory_text}\n\n"
            f"Write a brief, friendly summary of what you know about this person "
            f"in 3-5 sentences. Group related facts together."
        )
        return self._llm.generate(
            query=prompt,
            context_memories=[],
            system_prompt="You are summarizing a user's memory profile. Be concise and friendly.",
        )

    # ------------------------------------------------------------------ #
    #  Utility                                                              #
    # ------------------------------------------------------------------ #

    def memory_count(self) -> int:
        """Total number of memories stored for this user."""
        return self._store.count()

    def list_memories(self) -> list[Memory]:
        """Return all stored memories (use sparingly on large collections)."""
        return self._store.list_all()

    def __repr__(self) -> str:
        return (
            f"PersonaMemoryManager("
            f"user_id={self.user_id!r}, "
            f"model={self.llm_config.model!r}, "
            f"memories={self.memory_count()})"
        )
