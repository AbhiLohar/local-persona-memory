"""
pre_publish_real_test.py
------------------------
Run this MANUALLY before publishing to verify everything works
with a REAL Ollama model end-to-end.

Requirements:
    ollama serve          (in a separate terminal)
    ollama pull llama3
    ollama pull nomic-embed-text

Run:
    python examples/pre_publish_real_test.py
"""

import sys
import tempfile
from pathlib import Path


def check(label: str, passed: bool, detail: str = ""):
    status = "✅ PASS" if passed else "❌ FAIL"
    print(f"  {status}  {label}")
    if detail and not passed:
        print(f"          {detail}")
    return passed


def run_all_checks():
    print("\n" + "="*60)
    print("  local-persona-memory v0.2.0 — Pre-Publish Checklist")
    print("="*60 + "\n")

    results = []

    # ── 1. Import check ───────────────────────────────────────────
    print("[ 1 ] Import checks")
    try:
        from local_persona_memory import (
            PersonaMemoryManager, MemoryConfig, LLMConfig,
            MemoryCategory, DocumentIngester
        )
        results.append(check("All public classes importable", True))
    except ImportError as e:
        results.append(check("All public classes importable", False, str(e)))
        print("\nFATAL: Cannot import library. Fix imports before continuing.")
        return

    # ── 2. No deprecated imports ──────────────────────────────────
    print("\n[ 2 ] Deprecated import checks")
    import inspect
    import local_persona_memory.ingestion as ing_mod
    source = inspect.getsource(ing_mod)
    results.append(check("No langchain_community import", "langchain_community" not in source))
    results.append(check("No langchain.schema import", "from langchain.schema" not in source))
    results.append(check("No langchain.text_splitter import", "from langchain.text_splitter" not in source))

    # ── 3. Ollama connectivity ────────────────────────────────────
    print("\n[ 3 ] Ollama connectivity")
    from local_persona_memory.llm import check_ollama_running, check_model_available
    ollama_up = check_ollama_running()
    results.append(check("Ollama is running", ollama_up, "Run: ollama serve"))
    if not ollama_up:
        print("\n  ⚠️  Skipping remaining tests — Ollama not running.\n")
        _print_summary(results)
        return

    llama3_ok = check_model_available("llama3")
    nomic_ok = check_model_available("nomic-embed-text")
    results.append(check("llama3 installed", llama3_ok, "Run: ollama pull llama3"))
    results.append(check("nomic-embed-text installed", nomic_ok, "Run: ollama pull nomic-embed-text"))

    if not (llama3_ok and nomic_ok):
        print("\n  ⚠️  Pull missing models then re-run.\n")
        _print_summary(results)
        return

    # ── 4. Core memory operations ─────────────────────────────────
    print("\n[ 4 ] Core memory operations")
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmpdir:
        try:
            mem = PersonaMemoryManager(
                user_id="publish_test",
                llm_config=LLMConfig(model="llama3", temperature=0.0),
                memory_config=MemoryConfig(
                    persist_directory=Path(tmpdir),
                    embedding_model="nomic-embed-text",
                ),
            )
            results.append(check("Manager initializes", True))
        except Exception as e:
            results.append(check("Manager initializes", False, str(e)))
            _print_summary(results)
            return

        # remember
        try:
            mid = mem.remember("User is testing the publish checklist")
            results.append(check("remember() works", isinstance(mid, str)))
        except Exception as e:
            results.append(check("remember() works", False, str(e)))

        # recall
        try:
            results_list = mem.recall("testing")
            results.append(check("recall() returns results", len(results_list) >= 1))
        except Exception as e:
            results.append(check("recall() works", False, str(e)))

        # chat
        try:
            response = mem.chat("What am I doing?")
            results.append(check("chat() returns string", isinstance(response, str) and len(response) > 0))
        except Exception as e:
            results.append(check("chat() works", False, str(e)))

        # forget
        try:
            mem.forget(mid)
            results.append(check("forget() removes memory", mem.memory_count() == 0))
        except Exception as e:
            results.append(check("forget() works", False, str(e)))

    # ── 5. v0.2.0 features ───────────────────────────────────────
    print("\n[ 5 ] v0.2.0 features")
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmpdir:
        mem = PersonaMemoryManager(
            user_id="v2_test",
            llm_config=LLMConfig(model="llama3", temperature=0.0),
            memory_config=MemoryConfig(
                persist_directory=Path(tmpdir),
                embedding_model="nomic-embed-text",
            ),
        )
        mem.remember("Abhishek is building local-persona-memory")
        mem.remember("Abhishek wants to publish on PyPI")

        # Conversation history
        mem.chat("Hello!")
        history = mem.get_conversation_history()
        results.append(check("Conversation history works", len(history) == 2))

        # Export
        export_path = Path(tmpdir) / "backup.json"
        count = mem.export_memories(export_path)
        results.append(check("export_memories() creates file", export_path.exists()))
        results.append(check("export_memories() exports correct count", count == 2))

        # Import
        fresh = PersonaMemoryManager(
            user_id="import_v2",
            llm_config=LLMConfig(model="llama3", temperature=0.0),
            memory_config=MemoryConfig(
                persist_directory=Path(tmpdir) / "fresh",
                embedding_model="nomic-embed-text",
            ),
        )
        imported = fresh.import_memories(export_path)
        results.append(check("import_memories() restores memories", imported == 2))

        # Callback
        hook_fired = []
        mem2 = PersonaMemoryManager(
            user_id="hook_v2",
            llm_config=LLMConfig(model="llama3", temperature=0.0),
            memory_config=MemoryConfig(
                persist_directory=Path(tmpdir) / "hooks",
                embedding_model="nomic-embed-text",
            ),
            on_remember=lambda f, mid: hook_fired.append(f),
        )
        mem2.remember("Hook test fact")
        results.append(check("on_remember callback fires", len(hook_fired) == 1))

        # Memory summary
        summary = mem.memory_summary()
        results.append(check("memory_summary() returns text", isinstance(summary, str) and len(summary) > 10))

    # ── 6. Document ingestion ─────────────────────────────────────
    print("\n[ 6 ] Document ingestion")
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmpdir:
        txt_file = Path(tmpdir) / "test.txt"
        txt_file.write_text("RAG combines retrieval with generation. " * 30)
        mem = PersonaMemoryManager(
            user_id="ingest_test",
            llm_config=LLMConfig(model="llama3", temperature=0.0),
            memory_config=MemoryConfig(
                persist_directory=Path(tmpdir) / "db",
                embedding_model="nomic-embed-text",
            ),
        )
        try:
            n = mem.ingest_pdf(txt_file)
            results.append(check("ingest_pdf() ingests .txt file", n >= 1))
            rag_results = mem.recall("What is RAG?")
            results.append(check("recall() finds ingested content", len(rag_results) >= 1))
        except Exception as e:
            results.append(check("Document ingestion works", False, str(e)))

    _print_summary(results)


def _print_summary(results: list):
    passed = sum(results)
    total = len(results)
    print("\n" + "="*60)
    print(f"  Result: {passed}/{total} checks passed")
    if passed == total:
        print("  🚀 ALL CHECKS PASSED — Ready to publish!")
    else:
        print("  ⚠️  Fix failing checks before publishing.")
    print("="*60 + "\n")


if __name__ == "__main__":
    run_all_checks()
