"""
test_models.py
--------------
Tests for data models — Memory, MemoryCategory, RecallResult.

WHAT WE'RE TESTING:
  Data models are the foundation. If they're broken, everything breaks.
  We test: creation, validation, serialization, and deserialization.
"""

import pytest
from datetime import datetime
from local_persona_memory.models import Memory, MemoryCategory, RecallResult


class TestMemory:
    def test_default_id_is_generated(self):
        """Every Memory should get a unique UUID automatically."""
        m1 = Memory(user_id="alice", text="test")
        m2 = Memory(user_id="alice", text="test")
        assert m1.id != m2.id  # UUIDs must be unique

    def test_default_timestamp_is_set(self):
        """Timestamp should be set to now automatically."""
        before = datetime.now()
        m = Memory(user_id="alice", text="test")
        after = datetime.now()
        assert before <= m.timestamp <= after

    def test_to_chroma_metadata_is_flat(self):
        """ChromaDB metadata must be flat (no nested dicts or lists)."""
        m = Memory(
            user_id="alice",
            text="likes Python",
            category=MemoryCategory.PREFERENCE,
            tags=["coding", "language"],
        )
        meta = m.to_chroma_metadata()
        for key, value in meta.items():
            assert isinstance(value, (str, int, float, bool)), (
                f"Metadata value for '{key}' must be a primitive, got {type(value)}"
            )

    def test_tags_stored_as_csv_string(self):
        """Tags are stored as comma-separated string in metadata."""
        m = Memory(user_id="alice", text="test", tags=["a", "b", "c"])
        meta = m.to_chroma_metadata()
        assert meta["tags"] == "a,b,c"

    def test_from_chroma_result_roundtrip(self):
        """A Memory stored to ChromaDB format can be fully reconstructed."""
        original = Memory(
            user_id="bob",
            text="Bob likes Rust for systems programming",
            category=MemoryCategory.SKILL,
            source="user",
            tags=["rust", "systems"],
            importance=0.9,
        )
        meta = original.to_chroma_metadata()
        reconstructed = Memory.from_chroma_result(original.text, meta, original.id)

        assert reconstructed.user_id == original.user_id
        assert reconstructed.text == original.text
        assert reconstructed.category == original.category
        assert reconstructed.importance == original.importance

    def test_empty_tags_roundtrip(self):
        """Memory with no tags should roundtrip without errors."""
        m = Memory(user_id="alice", text="test", tags=[])
        meta = m.to_chroma_metadata()
        restored = Memory.from_chroma_result(m.text, meta, m.id)
        assert restored.tags == [] or restored.tags == [""]

    def test_importance_must_be_between_0_and_1(self):
        """Pydantic should reject importance outside 0-1 range."""
        with pytest.raises(Exception):
            Memory(user_id="alice", text="test", importance=1.5)
        with pytest.raises(Exception):
            Memory(user_id="alice", text="test", importance=-0.1)


class TestMemoryCategory:
    def test_all_categories_are_valid_strings(self):
        for cat in MemoryCategory:
            assert isinstance(cat.value, str)

    def test_category_from_string(self):
        """Should be able to recreate a category from its string value."""
        assert MemoryCategory("preference") == MemoryCategory.PREFERENCE
        assert MemoryCategory("document") == MemoryCategory.DOCUMENT


class TestRecallResult:
    def test_is_highly_relevant_threshold(self):
        mem = Memory(user_id="alice", text="test")
        high = RecallResult(memory=mem, similarity_score=0.8)
        low = RecallResult(memory=mem, similarity_score=0.5)
        assert high.is_highly_relevant is True
        assert low.is_highly_relevant is False
