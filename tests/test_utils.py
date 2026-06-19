"""
test_utils.py
-------------
Tests for utility functions.

WHAT WE'RE TESTING:
  - Text cleaning removes PDF artifacts correctly
  - Batching splits lists correctly
  - Stable ID generation is deterministic
  - Cosine similarity returns correct scores
  - User ID sanitization handles edge cases
"""

import pytest
from local_persona_memory.utils import (
    clean_text,
    truncate_text,
    generate_stable_id,
    batch_list,
    sanitize_user_id,
    cosine_similarity,
)


class TestCleanText:
    def test_removes_hyphenated_line_breaks(self):
        """PDF often splits words like 'impor-\ntant' across lines."""
        assert clean_text("impor-\ntant") == "important"

    def test_collapses_multiple_spaces(self):
        assert clean_text("hello    world") == "hello world"

    def test_collapses_multiple_newlines(self):
        assert clean_text("line1\n\n\nline2") == "line1 line2"

    def test_strips_whitespace(self):
        assert clean_text("  hello  ") == "hello"

    def test_empty_string(self):
        assert clean_text("") == ""

    def test_normal_text_unchanged(self):
        text = "This is a normal sentence."
        assert clean_text(text) == text


class TestTruncateText:
    def test_short_text_unchanged(self):
        text = "short"
        assert truncate_text(text, max_chars=100) == text

    def test_long_text_gets_ellipsis(self):
        text = "a" * 200
        result = truncate_text(text, max_chars=50)
        assert result.endswith("...")
        assert len(result) <= 53  # 50 + "..."

    def test_exactly_max_length_unchanged(self):
        text = "a" * 100
        assert truncate_text(text, max_chars=100) == text


class TestGenerateStableId:
    def test_same_inputs_same_id(self):
        id1 = generate_stable_id("User likes Python", "alice")
        id2 = generate_stable_id("User likes Python", "alice")
        assert id1 == id2

    def test_different_users_different_ids(self):
        id1 = generate_stable_id("User likes Python", "alice")
        id2 = generate_stable_id("User likes Python", "bob")
        assert id1 != id2

    def test_different_text_different_ids(self):
        id1 = generate_stable_id("User likes Python", "alice")
        id2 = generate_stable_id("User likes Rust", "alice")
        assert id1 != id2

    def test_case_insensitive(self):
        """Same text different case = same ID (we normalize to lowercase)."""
        id1 = generate_stable_id("User likes Python", "alice")
        id2 = generate_stable_id("user likes python", "alice")
        assert id1 == id2


class TestBatchList:
    def test_even_split(self):
        result = batch_list([1, 2, 3, 4], batch_size=2)
        assert result == [[1, 2], [3, 4]]

    def test_uneven_split(self):
        result = batch_list([1, 2, 3, 4, 5], batch_size=2)
        assert result == [[1, 2], [3, 4], [5]]

    def test_batch_larger_than_list(self):
        result = batch_list([1, 2, 3], batch_size=10)
        assert result == [[1, 2, 3]]

    def test_empty_list(self):
        result = batch_list([], batch_size=5)
        assert result == []

    def test_all_items_preserved(self):
        items = list(range(100))
        batches = batch_list(items, batch_size=7)
        flat = [x for batch in batches for x in batch]
        assert flat == items


class TestSanitizeUserId:
    def test_email_sanitized(self):
        result = sanitize_user_id("alice@example.com")
        assert "@" not in result
        assert "." not in result

    def test_normal_id_unchanged(self):
        assert sanitize_user_id("alice") == "alice"

    def test_starts_with_number_fixed(self):
        result = sanitize_user_id("123alice")
        assert result[0].isalpha()

    def test_empty_string_returns_default(self):
        result = sanitize_user_id("")
        assert result == "default_user"

    def test_max_length_enforced(self):
        long_id = "a" * 100
        assert len(sanitize_user_id(long_id)) <= 60


class TestCosineSimilarity:
    def test_identical_vectors_score_one(self):
        vec = [0.1, 0.2, 0.3, 0.4]
        score = cosine_similarity(vec, vec)
        assert abs(score - 1.0) < 0.0001

    def test_orthogonal_vectors_score_zero(self):
        vec_a = [1.0, 0.0]
        vec_b = [0.0, 1.0]
        score = cosine_similarity(vec_a, vec_b)
        assert abs(score - 0.0) < 0.0001

    def test_similar_vectors_high_score(self):
        vec_a = [0.9, 0.1]
        vec_b = [0.8, 0.2]
        score = cosine_similarity(vec_a, vec_b)
        assert score > 0.9

    def test_mismatched_dimensions_raises(self):
        with pytest.raises(ValueError):
            cosine_similarity([1.0, 2.0], [1.0, 2.0, 3.0])

    def test_zero_vector_returns_zero(self):
        score = cosine_similarity([0.0, 0.0], [0.5, 0.5])
        assert score == 0.0
