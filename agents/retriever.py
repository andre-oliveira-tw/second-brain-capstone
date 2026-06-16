from __future__ import annotations

from pydantic import BaseModel
from pydantic_ai import Agent

from rag import vector_store

_agent: Agent | None = None


class RetrievedChunk(BaseModel):
    content: str
    source: str
    score: float


class RetrievalResult(BaseModel):
    query: str
    chunks: list[RetrievedChunk]
    summary: str


def _get_agent() -> Agent:
    global _agent
    if _agent is not None:
        return _agent

    a = Agent(
        "anthropic:claude-haiku-4-5-20251001",
        output_type=RetrievalResult,
        system_prompt=(
            "You retrieve relevant information from a knowledge base of work documents. "
            "Search for context and return a structured result with the query, "
            "matching chunks (each with content, source, and score), "
            "and a concise summary of findings. "
            "If nothing is found, return empty chunks and say so in the summary."
        ),
    )

    @a.tool_plain
    def search_knowledge_base(query: str, n_results: int = 5) -> str:
        """Search the vector store for chunks relevant to the query."""
        results = vector_store.search(query, n_results=n_results)
        if not results:
            return "No relevant content found in the knowledge base."
        parts = [
            f"[{i+1}] Source: {r.source} (score: {r.score:.2f})\n{r.content}"
            for i, r in enumerate(results)
        ]
        return "\n\n".join(parts)

    _agent = a
    return _agent


async def retrieve(query: str) -> RetrievalResult:
    result = await _get_agent().run(f"Find relevant information about: {query}")
    return result.output
