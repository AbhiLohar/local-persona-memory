# Contributing to local-persona-memory

Thank you for your interest! Here's how to get started.

## Setup

```bash
git clone https://github.com/yourname/local-persona-memory
cd local-persona-memory
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
pre-commit install
```

## Running tests

```bash
pytest tests/ -v --cov=src/local_persona_memory
```

## Code style

We use `ruff` for linting:
```bash
ruff check src/
ruff format src/
```

## Adding a new feature

1. Open an issue first to discuss
2. Create a branch: `git checkout -b feat/your-feature`
3. Write tests BEFORE writing code (TDD)
4. Make tests pass
5. Open a pull request

## Adding support for a new document type

1. Add the file extension and loader to `SUPPORTED_EXTENSIONS` in `ingestion.py`
2. Add a test in `tests/test_ingestion.py`
3. Update the README supported formats table

## Reporting bugs

Include:
- Python version (`python --version`)
- Ollama version (`ollama --version`)
- Model being used
- Full traceback
- Minimal reproducible example
