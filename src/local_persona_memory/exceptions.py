"""
exceptions.py
-------------
Custom exceptions for the library.

WHY CUSTOM EXCEPTIONS:
  If we raised plain Exception("something went wrong"), the user's code
  can't distinguish between different failure types. Custom exceptions let
  users write:

      try:
          memory.remember("fact")
      except OllamaNotRunningError:
          print("Please start Ollama: run `ollama serve`")
      except ModelNotFoundError as e:
          print(f"Pull the model first: ollama pull {e.model_name}")

  This is production-grade error handling — libraries MUST do this.
"""


class LocalPersonaMemoryError(Exception):
    """Base exception. All our errors inherit from this.
    Users can catch this to handle ANY error from our library."""
    pass


class OllamaNotRunningError(LocalPersonaMemoryError):
    """
    Raised when Ollama is not running or not reachable.

    Solution: Run `ollama serve` in a terminal, or start the Ollama app.
    """

    def __init__(self, base_url: str = "http://localhost:11434"):
        self.base_url = base_url
        super().__init__(
            f"Cannot connect to Ollama at {base_url}. "
            "Make sure Ollama is running: `ollama serve`"
        )


class ModelNotFoundError(LocalPersonaMemoryError):
    """
    Raised when the requested model is not installed in Ollama.

    Solution: Run `ollama pull <model_name>` to download it.
    """

    def __init__(self, model_name: str):
        self.model_name = model_name
        super().__init__(
            f"Model '{model_name}' not found in Ollama. "
            f"Install it with: `ollama pull {model_name}`"
        )


class EmbeddingModelNotFoundError(LocalPersonaMemoryError):
    """Raised when the embedding model is missing."""

    def __init__(self, model_name: str):
        self.model_name = model_name
        super().__init__(
            f"Embedding model '{model_name}' not found. "
            f"Install it with: `ollama pull {model_name}`"
        )


class MemoryStoreError(LocalPersonaMemoryError):
    """Raised when ChromaDB operations fail."""
    pass


class DocumentIngestionError(LocalPersonaMemoryError):
    """Raised when a PDF or document cannot be ingested."""
    pass


class UserNotFoundError(LocalPersonaMemoryError):
    """Raised when querying memories for a user that doesn't exist."""

    def __init__(self, user_id: str):
        self.user_id = user_id
        super().__init__(f"No memories found for user '{user_id}'.")
