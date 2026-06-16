from __future__ import annotations

import re
from pathlib import Path

from pydantic_ai import Agent

from rag import vector_store

CHUNK_SIZE = 600
OVERLAP_WORDS = 15

_agent: Agent | None = None


def _get_agent() -> Agent:
    global _agent
    if _agent is not None:
        return _agent

    a = Agent(
        "anthropic:claude-haiku-4-5-20251001",
        system_prompt=(
            "You process documents for the knowledge base. "
            "When given a file path and source name, read the file and store its content "
            "as searchable chunks."
        ),
    )

    @a.tool_plain
    def read_file(file_path: str) -> str:
        """Read the full text content of a file."""
        return Path(file_path).read_text(encoding="utf-8")

    @a.tool_plain
    def chunk_and_store(content: str, source: str) -> str:
        """Split content into overlapping chunks and store in the vector database."""
        paragraphs = [p.strip() for p in re.split(r"\n\n+", content) if p.strip()]
        chunks: list[str] = []
        current = ""
        for para in paragraphs:
            if len(current) + len(para) > CHUNK_SIZE and current:
                chunks.append(current)
                words = current.split()
                current = " ".join(words[-OVERLAP_WORDS:]) + " " + para
            else:
                current = (current + " " + para).strip() if current else para
        if current:
            chunks.append(current)
        stored = vector_store.add_documents(chunks, source)
        return f"Stored {stored} chunks from '{source}'."

    _agent = a
    return _agent


async def ingest(file_path: str) -> str:
    source = Path(file_path).stem
    result = await _get_agent().run(
        f"Process the document at '{file_path}' using source name '{source}'. "
        "Read it and store all chunks."
    )
    return result.output
