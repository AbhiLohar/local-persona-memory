"""
test_config.py
--------------
Tests for configuration objects.

WHAT WE'RE TESTING:
  - Default values are sensible
  - persist_directory is created automatically
  - Custom values are accepted
"""

import pytest
from pathlib import Path
from local_persona_memory.config import LLMConfig, MemoryConfig


class TestLLMConfig:
    def test_default_model(self):
        config = LLMConfig()
        assert config.model == "llama3"

    def test_custom_model(self):
        """Any string is accepted as a model name."""
        for model in ["phi3", "mistral", "gemma2", "qwen2", "codellama"]:
            config = LLMConfig(model=model)
            assert config.model == model

    def test_temperature_range(self):
        config = LLMConfig(temperature=0.0)
        assert config.temperature == 0.0
        config = LLMConfig(temperature=1.0)
        assert config.temperature == 1.0


class TestMemoryConfig:
    def test_persist_directory_is_created(self, temp_dir):
        """MemoryConfig should create the persist directory automatically."""
        new_dir = temp_dir / "nested" / "db"
        assert not new_dir.exists()
        config = MemoryConfig(persist_directory=new_dir)
        assert new_dir.exists()

    def test_default_persist_directory_is_home(self):
        """Default persist directory should be under user's home."""
        config = MemoryConfig()
        assert str(Path.home()) in str(config.persist_directory)

    def test_custom_chunk_size(self, temp_dir):
        config = MemoryConfig(persist_directory=temp_dir, chunk_size=256)
        assert config.chunk_size == 256
