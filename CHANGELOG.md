# Changelog

## [0.2.0] - 2024-XX-XX

### Fixed (Breaking warnings resolved)
- Removed `langchain-community` dependency (was being sunset)
- PDF loading now uses `pypdf` directly — no deprecated wrapper
- `Document` type now from `langchain-core` (stable)
- `RecursiveCharacterTextSplitter` now from `langchain-text-splitters` (standalone)
- No more deprecation warnings on install or import

### Added
- `add_conversation()` — manually add conversation turns to history
- `get_conversation_history(last_n)` — retrieve recent chat turns
- `clear_conversation_history()` — reset in-session history
- `export_memories(path)` — back up all memories to JSON
- `import_memories(path, merge)` — restore from JSON backup
- `memory_summary()` — LLM-generated natural language profile
- `on_remember` callback hook — fires after every `remember()` call
- `on_recall` callback hook — fires after every `recall()` call
- `on_ingest_complete` callback on `DocumentIngester`
- `remember_conversation` flag on `chat()` to opt out of history tracking
- Real Ollama integration test suite (`test_real_ollama.py`)

### Changed
- `pyproject.toml` dependencies updated — `langchain-community` removed
- Version bumped to `0.2.0`

## [0.1.0] - 2024-XX-XX
### Added
- Initial release
- `PersonaMemoryManager` with `remember()`, `recall()`, `chat()`, `ingest_pdf()`, `forget()`
- ChromaDB persistent vector storage
- Any Ollama model support
- PDF, TXT, MD ingestion
- User isolation
- 97 tests, 83% coverage
