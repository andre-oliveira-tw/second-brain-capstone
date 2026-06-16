from __future__ import annotations

from dataclasses import dataclass

from pydantic import BaseModel
from pydantic_ai import Agent, RunContext

from memory import store as memory_store

_agent: Agent | None = None


@dataclass
class MemoryDeps:
    session_id: str


class MemoryContext(BaseModel):
    history_summary: str
    preferences: dict[str, str]
    key_topics: list[str]


def _get_agent() -> Agent:
    global _agent
    if _agent is not None:
        return _agent

    a = Agent(
        "anthropic:claude-haiku-4-5-20251001",
        output_type=MemoryContext,
        system_prompt=(
            "You summarize conversation memory for a work assistant. "
            "Fetch the raw history and preferences, then return: "
            "a concise history_summary (empty string if no history), "
            "the preferences dict as-is, "
            "and key_topics extracted from the conversation (empty list if none)."
        ),
        deps_type=MemoryDeps,
    )

    @a.tool
    def get_history(ctx: RunContext[MemoryDeps]) -> str:
        """Retrieve raw conversation history for the current session."""
        history = memory_store.get_history(ctx.deps.session_id, limit=6)
        if not history:
            return "No previous conversation history."
        lines = []
        for ex in history:
            lines.append(f"User: {ex.user_message}")
            lines.append(f"Assistant: {ex.assistant_message}")
        return "\n".join(lines)

    @a.tool_plain
    def get_preferences() -> dict[str, str]:
        """Retrieve all saved user preferences."""
        return memory_store.get_preferences()

    _agent = a
    return _agent


async def retrieve_context(session_id: str) -> MemoryContext:
    """Ask the memory agent to summarize history and preferences for a session."""
    deps = MemoryDeps(session_id=session_id)
    result = await _get_agent().run(
        "Fetch conversation history and preferences, then return the structured context.",
        deps=deps,
    )
    return result.output
