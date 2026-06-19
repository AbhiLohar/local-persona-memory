"""
test_exceptions.py
------------------
Tests for custom exception classes.

WHAT WE'RE TESTING:
  - Each exception has a meaningful message
  - Exceptions are catchable by their base class
  - Error messages contain actionable information
    (e.g. "run `ollama serve`", "run `ollama pull phi3`")
"""

import pytest
from local_persona_memory.exceptions import (
    LocalPersonaMemoryError,
    OllamaNotRunningError,
    ModelNotFoundError,
    EmbeddingModelNotFoundError,
    MemoryStoreError,
    DocumentIngestionError,
    UserNotFoundError,
)


class TestExceptionHierarchy:
    def test_all_exceptions_inherit_from_base(self):
        """Every exception should be catchable as LocalPersonaMemoryError."""
        exceptions = [
            OllamaNotRunningError(),
            ModelNotFoundError("llama3"),
            EmbeddingModelNotFoundError("nomic-embed-text"),
            MemoryStoreError("db error"),
            DocumentIngestionError("bad file"),
            UserNotFoundError("alice"),
        ]
        for exc in exceptions:
            assert isinstance(exc, LocalPersonaMemoryError), (
                f"{type(exc).__name__} does not inherit from LocalPersonaMemoryError"
            )

    def test_catchable_as_base_exception(self):
        """Catching the base class should catch all library errors."""
        with pytest.raises(LocalPersonaMemoryError):
            raise OllamaNotRunningError()

        with pytest.raises(LocalPersonaMemoryError):
            raise ModelNotFoundError("phi3")


class TestOllamaNotRunningError:
    def test_message_contains_serve_command(self):
        """Error message must tell the user how to fix it."""
        exc = OllamaNotRunningError()
        assert "ollama serve" in str(exc)

    def test_message_contains_url(self):
        exc = OllamaNotRunningError("http://192.168.1.1:11434")
        assert "192.168.1.1" in str(exc)

    def test_base_url_attribute(self):
        exc = OllamaNotRunningError("http://localhost:11434")
        assert exc.base_url == "http://localhost:11434"


class TestModelNotFoundError:
    def test_message_contains_model_name(self):
        exc = ModelNotFoundError("llama3")
        assert "llama3" in str(exc)

    def test_message_contains_pull_command(self):
        exc = ModelNotFoundError("mistral")
        assert "ollama pull mistral" in str(exc)

    def test_model_name_attribute(self):
        exc = ModelNotFoundError("phi3")
        assert exc.model_name == "phi3"


class TestUserNotFoundError:
    def test_message_contains_user_id(self):
        exc = UserNotFoundError("alice")
        assert "alice" in str(exc)

    def test_user_id_attribute(self):
        exc = UserNotFoundError("bob")
        assert exc.user_id == "bob"
