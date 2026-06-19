"""
retrieval.py
------------
High-level retrieval helpers — convenience wrappers around MemoryStore.

WHY THIS FILE EXISTS:
  store.py handles raw ChromaDB operations.
  retrieval.py builds higher-level retrieval strategies on top:
    - Get only highly relevant memories (above threshold)
    - Get memories by category
    - Format memories as a context string for prompt injection
    - Deduplicate very similar results

  These are patterns that come up repeatedly when building RAG pipelines,
  so we extract them here instead of repeating in manager.py.
"""

from .models import Memory, MemoryCategory, RecallResult
from .store import MemoryStore


def format_memories_as_context(results: list[RecallResult]) -> str:
    """
    Convert recall results into a formatted string for LLM context.

    WHY: LLMs expect a clean text block, not Python objects.
    This formats memories like:
      "- [preference] User prefers Python over JavaScript"
      "- [goal] User wants to publish an open source library"

    Args:
        results: Sorted list of RecallResult from MemoryStore.search()

    Returns:
        Multi-line string ready to inject into a prompt.
    """
    if not results:
        return "No relevant memories found."

    lines = []
    for r in results:
        category_label = r.memory.category.value
        lines.append(f"- [{category_label}] {r.memory.text}")
    return "\n".join(lines)


def deduplicate_results(
    results: list[RecallResult], similarity_cutoff: float = 0.95
) -> list[RecallResult]:
    """
    Remove near-duplicate memories from results.

    WHY: If a user stored "User likes Python" and "User prefers Python"
    both might be retrieved for the same query. They're redundant.
    We keep the higher-scored one and drop near-duplicates.

    Args:
        results: List of RecallResult (should be sorted by score desc).
        similarity_cutoff: Results with similarity > cutoff are considered duplicates.

    Returns:
        Deduplicated list.
    """
    seen_texts: list[str] = []
    unique: list[RecallResult] = []

    for result in results:
        text = result.memory.text.lower().strip()
        # Simple dedup: if text is very similar to an already-seen result, skip it
        is_duplicate = any(
            _text_overlap(text, seen) > similarity_cutoff for seen in seen_texts
        )
        if not is_duplicate:
            unique.append(result)
            seen_texts.append(text)

    return unique


def filter_by_category(
    results: list[RecallResult], category: MemoryCategory
) -> list[RecallResult]:
    """Filter results to only those matching a specific category."""
    return [r for r in results if r.memory.category == category]


def get_top_by_category(
    results: list[RecallResult],
) -> dict[str, list[RecallResult]]:
    """
    Group results by category.

    Useful for building structured context like:
      "Skills: ..."
      "Preferences: ..."
      "Goals: ..."

    Returns:
        Dict mapping category value → list of RecallResult.
    """
    grouped: dict[str, list[RecallResult]] = {}
    for result in results:
        key = result.memory.category.value
        grouped.setdefault(key, []).append(result)
    return grouped


def _text_overlap(text_a: str, text_b: str) -> float:
    """
    Simple word-overlap ratio between two texts.
    Not as good as semantic similarity, but fast and dependency-free.
    Used internally for deduplication.

    Returns a float between 0 (no overlap) and 1 (identical word sets).
    """
    words_a = set(text_a.split())
    words_b = set(text_b.split())
    if not words_a or not words_b:
        return 0.0
    intersection = words_a & words_b
    union = words_a | words_b
    return len(intersection) / len(union)  # Jaccard similarity
