"""
test_retrieval.py
-----------------
Tests for retrieval helper functions.

WHAT WE'RE TESTING:
  - format_memories_as_context produces correct string
  - deduplicate_results removes near-duplicates
  - filter_by_category works correctly
  - get_top_by_category groups correctly
"""

import pytest
from local_persona_memory.models import Memory, MemoryCategory, RecallResult
from local_persona_memory.retrieval import (
    format_memories_as_context,
    deduplicate_results,
    filter_by_category,
    get_top_by_category,
)


def make_result(text: str, category: MemoryCategory, score: float) -> RecallResult:
    """Helper to build RecallResult without needing ChromaDB."""
    mem = Memory(user_id="alice", text=text, category=category)
    return RecallResult(memory=mem, similarity_score=score)


@pytest.fixture
def mixed_results():
    return [
        make_result("Alice knows Python", MemoryCategory.SKILL, 0.95),
        make_result("Alice prefers dark mode", MemoryCategory.PREFERENCE, 0.88),
        make_result("Alice wants to publish a library", MemoryCategory.GOAL, 0.82),
        make_result("Alice is building a RAG project", MemoryCategory.CONTEXT, 0.75),
    ]


class TestFormatMemoriesAsContext:
    def test_formats_each_memory(self, mixed_results):
        context = format_memories_as_context(mixed_results)
        assert "Alice knows Python" in context
        assert "Alice prefers dark mode" in context

    def test_includes_category_label(self, mixed_results):
        context = format_memories_as_context(mixed_results)
        assert "[skill]" in context
        assert "[preference]" in context

    def test_empty_results_returns_message(self):
        context = format_memories_as_context([])
        assert "No relevant" in context

    def test_each_memory_on_own_line(self, mixed_results):
        context = format_memories_as_context(mixed_results)
        lines = [l for l in context.split("\n") if l.strip()]
        assert len(lines) == len(mixed_results)


class TestDeduplicateResults:
    def test_no_duplicates_unchanged(self, mixed_results):
        result = deduplicate_results(mixed_results)
        assert len(result) == len(mixed_results)

    def test_exact_duplicate_removed(self):
        results = [
            make_result("Alice likes Python", MemoryCategory.SKILL, 0.9),
            make_result("Alice likes Python", MemoryCategory.SKILL, 0.85),
        ]
        deduped = deduplicate_results(results)
        assert len(deduped) == 1
        # Should keep the higher-scored one (first in list)
        assert deduped[0].similarity_score == 0.9


class TestFilterByCategory:
    def test_filters_correctly(self, mixed_results):
        skills = filter_by_category(mixed_results, MemoryCategory.SKILL)
        assert all(r.memory.category == MemoryCategory.SKILL for r in skills)

    def test_empty_when_no_match(self, mixed_results):
        docs = filter_by_category(mixed_results, MemoryCategory.DOCUMENT)
        assert docs == []


class TestGetTopByCategory:
    def test_groups_by_category(self, mixed_results):
        grouped = get_top_by_category(mixed_results)
        assert "skill" in grouped
        assert "preference" in grouped
        assert "goal" in grouped

    def test_all_results_present(self, mixed_results):
        grouped = get_top_by_category(mixed_results)
        total = sum(len(v) for v in grouped.values())
        assert total == len(mixed_results)
