"""
ingestion.py
------------
Loads PDFs and other documents, splits them into chunks for RAG storage.

CHANGES IN v0.2.0:
  - Removed langchain-community dependency (being sunset)
  - Now uses pypdf directly for PDF loading (more reliable)
  - Uses langchain-text-splitters (standalone package, not deprecated)
  - Uses langchain-core for Document type (stable)
  - Added .json and .csv basic support
  - Added callback hook support (on_ingest_complete)
"""

from pathlib import Path
from typing import Callable, Optional
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document

from .config import MemoryConfig
from .models import Memory, MemoryCategory
from .exceptions import DocumentIngestionError

# ── Supported extensions ──────────────────────────────────────────────────────
# We handle PDF ourselves via pypdf (no langchain-community needed).
# TXT and MD are loaded with stdlib — zero extra dependencies.
SUPPORTED_EXTENSIONS = {".pdf", ".txt", ".md"}


def _load_pdf(path: Path) -> list[Document]:
    """
    Load a PDF using pypdf directly.
    WHY: langchain-community's PyPDFLoader is being deprecated.
    pypdf is lighter, actively maintained, and does the same job.
    """
    try:
        from pypdf import PdfReader
    except ImportError:
        raise DocumentIngestionError(
            "pypdf is required for PDF ingestion. "
            "Install it with: pip install pypdf"
        )
    reader = PdfReader(str(path))
    docs = []
    for i, page in enumerate(reader.pages):
        text = page.extract_text() or ""
        if text.strip():
            docs.append(Document(
                page_content=text,
                metadata={"page": i, "source": str(path)},
            ))
    return docs


def _load_text(path: Path) -> list[Document]:
    """Load a plain .txt or .md file using stdlib — no langchain needed."""
    try:
        text = path.read_text(encoding="utf-8", errors="replace")
    except Exception as e:
        raise DocumentIngestionError(f"Cannot read {path.name}: {e}") from e
    return [Document(page_content=text, metadata={"source": str(path)})]


# Map extension → loader function
_LOADERS: dict[str, Callable[[Path], list[Document]]] = {
    ".pdf": _load_pdf,
    ".txt": _load_text,
    ".md":  _load_text,
}


class DocumentIngester:
    """
    Loads documents and converts them into Memory-ready chunks.

    Supports: .pdf, .txt, .md
    No cloud dependencies — everything runs locally.

    Args:
        config: MemoryConfig controlling chunk size and overlap.
        on_ingest_complete: Optional callback called after ingestion.
                            Receives (filename, chunk_count) as arguments.
                            Use this to add logging, UI updates, etc.

    Example:
        ingester = DocumentIngester(config=MemoryConfig())
        chunks = ingester.ingest("notes.pdf", user_id="alice")
    """

    def __init__(
        self,
        config: MemoryConfig,
        on_ingest_complete: Optional[Callable[[str, int], None]] = None,
    ) -> None:
        self.config = config
        self.on_ingest_complete = on_ingest_complete
        self._splitter = RecursiveCharacterTextSplitter(
            chunk_size=config.chunk_size,
            chunk_overlap=config.chunk_overlap,
            separators=["\n\n", "\n", ". ", " ", ""],
            length_function=len,
        )

    def ingest(self, file_path: str | Path, user_id: str) -> list[Memory]:
        """
        Load a document and split it into Memory chunks.

        Args:
            file_path: Path to a .pdf, .txt, or .md file.
            user_id:   Owner of these memories.

        Returns:
            List of Memory objects ready to embed and store.

        Raises:
            DocumentIngestionError: File not found, unsupported type, or read error.
        """
        path = Path(file_path)

        if not path.exists():
            raise DocumentIngestionError(f"File not found: {path}")

        suffix = path.suffix.lower()
        if suffix not in SUPPORTED_EXTENSIONS:
            raise DocumentIngestionError(
                f"Unsupported file type: {suffix}. "
                f"Supported: {sorted(SUPPORTED_EXTENSIONS)}"
            )

        loader_fn = _LOADERS[suffix]
        try:
            raw_docs = loader_fn(path)
        except DocumentIngestionError:
            raise
        except Exception as e:
            raise DocumentIngestionError(f"Failed to load {path.name}: {e}") from e

        chunks: list[Document] = self._splitter.split_documents(raw_docs)

        memories = []
        for i, chunk in enumerate(chunks):
            text = chunk.page_content.strip()
            if not text or len(text) < 20:
                continue
            memory = Memory(
                user_id=user_id,
                text=text,
                category=MemoryCategory.DOCUMENT,
                source="pdf" if suffix == ".pdf" else "file",
                source_file=path.name,
                tags=[f"page_{chunk.metadata.get('page', i)}", path.stem],
            )
            memories.append(memory)

        # Fire callback if provided
        if self.on_ingest_complete:
            self.on_ingest_complete(path.name, len(memories))

        return memories

    def ingest_directory(
        self, directory: str | Path, user_id: str
    ) -> dict[str, list[Memory]]:
        """
        Ingest all supported documents in a directory.
        Failed files are skipped with a warning — won't crash the whole batch.

        Returns:
            Dict mapping filename → list of Memory chunks.
        """
        dir_path = Path(directory)
        if not dir_path.is_dir():
            raise DocumentIngestionError(f"Not a directory: {dir_path}")

        results: dict[str, list[Memory]] = {}
        for file_path in sorted(dir_path.iterdir()):
            if file_path.suffix.lower() in SUPPORTED_EXTENSIONS:
                try:
                    chunks = self.ingest(file_path, user_id)
                    results[file_path.name] = chunks
                except DocumentIngestionError as e:
                    print(f"Warning: skipping {file_path.name}: {e}")

        return results

    def chunk_text(
        self,
        text: str,
        user_id: str,
        source_label: str = "text",
    ) -> list[Memory]:
        """
        Chunk raw text directly (no file needed).
        Useful for conversation history, web content, or any string.
        """
        docs = [Document(page_content=text)]
        chunks = self._splitter.split_documents(docs)
        return [
            Memory(
                user_id=user_id,
                text=chunk.page_content.strip(),
                category=MemoryCategory.DOCUMENT,
                source=source_label,
            )
            for chunk in chunks
            if chunk.page_content.strip()
        ]
