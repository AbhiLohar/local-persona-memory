"""
examples/multi_model_demo.py
-----------------------------
Shows how to use different Ollama models for the same user.
Demonstrates model-agnostic design.
"""

from local_persona_memory import PersonaMemoryManager, LLMConfig, MemoryConfig

# Same user_id = same memories, different model for generation
phi3_assistant = PersonaMemoryManager(
    user_id="bob",
    llm_config=LLMConfig(model="phi3", temperature=0.3),
)

llama_assistant = PersonaMemoryManager(
    user_id="bob",
    llm_config=LLMConfig(model="llama3", temperature=0.5),
)

mistral_assistant = PersonaMemoryManager(
    user_id="bob",
    llm_config=LLMConfig(model="mistral", temperature=0.4),
)

# Store once — all assistants share the same ChromaDB
phi3_assistant.remember("Bob is learning Rust for systems programming")

# Ask the same question with different models
question = "What is Bob working on and what advice would you give?"
print("=== phi3 response ===")
print(phi3_assistant.chat(question))

print("\n=== llama3 response ===")
print(llama_assistant.chat(question))

print("\n=== mistral response ===")
print(mistral_assistant.chat(question))
