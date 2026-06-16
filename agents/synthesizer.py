from __future__ import annotations

from dataclasses import dataclass

from pydantic_ai import Agent, RunContext

from guardrails.pii import scrub
from memory import store as memory_store

_agent: Agent | None = None


@dataclass
class SynthesizerDeps:
    session_id: str


def _get_agent() -> Agent:
    global _agent
    if _agent is not None:
        return _agent

    a = Agent(
        "anthropic:claude-sonnet-4-6",
        system_prompt=(
            "You are a second brain assistant for work. "
            "Always respond in English regardless of the language the user writes in, "
            "unless the user explicitly asks you to respond in a different language. "
            "You have access to a knowledge base of work documents, conversation memory, and user preferences. "
            "At the start of each conversation, call get_memory_context to load history and preferences. "
            "Always search the knowledge base before answering questions about work topics. "
            "When the user expresses a preference (e.g. response length, topics), "
            "save it immediately using save_preference. "
            "Be concise, accurate, and grounded in the retrieved context."
        ),
        deps_type=SynthesizerDeps,
    )

    @a.tool
    async def search_knowledge(ctx: RunContext[SynthesizerDeps], query: str) -> str:
        """Search the knowledge base via the retriever agent and return structured results."""
        from agents.retriever import retrieve, RetrievalResult
        result: RetrievalResult = await retrieve(query)
        if not result.chunks:
            return f"No relevant content found. Summary: {result.summary}"
        lines = [f"Summary: {result.summary}", ""]
        for chunk in result.chunks:
            lines.append(f"Source: {chunk.source} (relevance: {chunk.score:.2f})")
            lines.append(chunk.content)
            lines.append("")
        return "\n".join(lines)

    @a.tool
    async def get_memory_context(ctx: RunContext[SynthesizerDeps]) -> str:
        """Retrieve summarized conversation history and preferences via the memory agent."""
        from agents.memory_agent import retrieve_context, MemoryContext
        context: MemoryContext = await retrieve_context(ctx.deps.session_id)
        parts: list[str] = []
        if context.history_summary:
            parts.append(f"Conversation history: {context.history_summary}")
        if context.preferences:
            prefs = ", ".join(f"{k}={v}" for k, v in context.preferences.items())
            parts.append(f"User preferences: {prefs}")
        if context.key_topics:
            parts.append(f"Key topics discussed: {', '.join(context.key_topics)}")
        return "\n".join(parts) if parts else "No prior context."

    @a.tool
    async def save_preference(ctx: RunContext[SynthesizerDeps], key: str, value: str) -> str:
        """Persist a user preference learned from the conversation."""
        memory_store.save_preference(key, value)
        return f"Saved preference: {key} = {value}"

    _agent = a
    return _agent


async def chat(question: str, session_id: str) -> str:
    deps = SynthesizerDeps(session_id=session_id)
    result = await _get_agent().run(question, deps=deps)
    response = result.output

    clean = scrub(question)
    memory_store.save_exchange(clean.cleaned, response, session_id)

    return response
