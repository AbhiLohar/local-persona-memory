"""
utils.py
--------
Helper functions used across the library.

WHY THIS FILE EXISTS:
  Small reusable functions that don't belong to any single module.
  Keeping them here prevents circular imports and keeps other files clean.

  Rules for what goes here:
    - Pure functions (no side effects)
    - Used by 2+ modules
    - Generic enough to not belong to one specific class
"""

import re
import hashlib
from datetime import datetime
from typing import Any


def clean_text(text: str) -> str:
    """
    Normalize text before embedding or storing.

    WHY: Raw text from PDFs often has weird artifacts:
      - Multiple spaces/newlines from PDF extraction
      - Hyphenated words split across lines ("impor-\ntant" → "important")
      - Leading/trailing whitespace
      - Unicode weirdness

    Cleaning before embedding ensures consistent vectors.
    """
    # Fix hyphenated line breaks from PDFs
    text = re.sub(r"(\w)-\n(\w)", r"\1\2", text)
    # Collapse multiple whitespace/newlines into single space
    text = re.sub(r"\s+", " ", text)
    # Remove non-printable characters
    text = re.sub(r"[^\x20-\x7E\u00A0-\uFFFF]", "", text)
    return text.strip()


def truncate_text(text: str, max_chars: int = 100) -> str:
    """
    Truncate text for display purposes (logging, repr, etc.).
    Never use this before storing — only for UI/debug output.
    """
    if len(text) <= max_chars:
        return text
    return text[:max_chars].rstrip() + "..."


def generate_stable_id(text: str, user_id: str) -> str:
    """
    Generate a deterministic ID from text + user_id.

    WHY: Sometimes you want to avoid duplicate memories.
    If the same fact is added twice, it gets the same ID,
    so ChromaDB will just overwrite instead of duplicate.

    Uses MD5 — not for security, just for stable hashing.
    """
    content = f"{user_id}:{text.strip().lower()}"
    return hashlib.md5(content.encode()).hexdigest()


def format_timestamp(dt: datetime) -> str:
    """Human-readable timestamp for display."""
    return dt.strftime("%Y-%m-%d %H:%M")


def batch_list(items: list[Any], batch_size: int) -> list[list[Any]]:
    """
    Split a list into batches.

    WHY: When embedding 500 PDF chunks, we don't send all 500 to Ollama
    at once. We batch them to avoid timeouts and memory issues.

    Example:
        batch_list([1,2,3,4,5], 2) → [[1,2], [3,4], [5]]
    """
    return [items[i : i + batch_size] for i in range(0, len(items), batch_size)]


def sanitize_user_id(user_id: str) -> str:
    """
    Make user_id safe for use as a ChromaDB collection name.

    ChromaDB collection names must:
      - Be 3-63 characters
      - Contain only alphanumeric chars and underscores/hyphens
      - Not start or end with a special char

    WHY: If a user passes "alice@example.com" as user_id, ChromaDB
    would crash. We sanitize silently instead.
    """
    # Replace invalid chars with underscores
    clean = re.sub(r"[^a-zA-Z0-9_-]", "_", user_id)
    # Ensure it starts with a letter
    if clean and not clean[0].isalpha():
        clean = "u_" + clean
    # Enforce length
    return clean[:60] or "default_user"


def cosine_similarity(vec_a: list[float], vec_b: list[float]) -> float:
    """
    Compute cosine similarity between two vectors manually.

    WHY: Useful for unit tests — lets us verify similarity logic
    without needing ChromaDB running. Also good to understand
    what ChromaDB does internally.

    Score of 1.0 = identical direction, 0.0 = perpendicular, -1.0 = opposite.
    For text embeddings, scores are typically 0.0–1.0.
    """
    if len(vec_a) != len(vec_b):
        raise ValueError("Vectors must have the same dimension")

    dot = sum(a * b for a, b in zip(vec_a, vec_b))
    mag_a = sum(a ** 2 for a in vec_a) ** 0.5
    mag_b = sum(b ** 2 for b in vec_b) ** 0.5

    if mag_a == 0 or mag_b == 0:
        return 0.0

    return dot / (mag_a * mag_b)
