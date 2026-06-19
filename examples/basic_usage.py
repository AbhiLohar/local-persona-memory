"""
examples/basic_usage.py
-----------------------
Run this AFTER:
  1. Installing Ollama: https://ollama.com
  2. Pulling models:
       ollama pull llama3
       ollama pull nomic-embed-text
  3. pip install local-persona-memory
"""

from local_persona_memory import PersonaMemoryManager, MemoryCategory

# ── Works with ANY Ollama model ──────────────────────────────────────────────
# Replace "llama3" with: mistral, phi3, gemma2, qwen2, deepseek-r1, etc.
mem = PersonaMemoryManager(user_id="alice", model="llama3")

# ── Store memories ───────────────────────────────────────────────────────────
mem.remember("Alice is a software developer specialising in Python and AI")
mem.remember("Alice prefers dark mode in all her editors and tools")
mem.remember("Alice is building a RAG-based AI assistant as a side project")
mem.remember("Alice's goal is to publish an open source library on PyPI",
             category=MemoryCategory.GOAL)

# ── Learn from a PDF ─────────────────────────────────────────────────────────
# mem.ingest_pdf("path/to/your_document.pdf")

# ── Chat with memory context ─────────────────────────────────────────────────
response = mem.chat("What should I focus on this week?")
print("Response:", response)

# ── Inspect memories ─────────────────────────────────────────────────────────
print(f"\nTotal memories: {mem.memory_count()}")

results = mem.recall("programming preferences")
for r in results:
    print(f"  [{r.similarity_score:.2f}] {r.memory.text}")

print(repr(mem))
