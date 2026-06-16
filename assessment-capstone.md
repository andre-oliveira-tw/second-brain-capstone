# Assessment: Second Brain

**Mode:** capstone
**Date:** 2026-06-16

## Summary

A well-built multi-agent second brain with all required components correctly implemented and working. Pydantic AI is used throughout as the sole agent framework (no LangChain or LlamaIndex present). Four specialized agents (Synthesizer, Retriever, Memory, Ingestor) communicate via structured Pydantic models (`RetrievalResult`, `MemoryContext`). Pydantic Evals is actively and properly used with `Dataset.evaluate()`, and the evaluation demonstrates a strong +0.80 improvement over baseline. All six rubric categories score at High.

## Top Strengths

- **Structured inter-agent communication**: the Retriever returns `RetrievalResult(query, chunks: list[RetrievedChunk], summary)` (`agents/retriever.py:9–17`) and the Memory Agent returns `MemoryContext(history_summary, preferences, key_topics)` (`agents/memory_agent.py:17–21`) — the Synthesizer receives typed Pydantic objects, not opaque strings.
- **Pydantic Evals correctly used** (`evaluation/suite.py:58–63`): custom `RelevanceEvaluator` subclasses `Evaluator[str, str, str]`, calls `dataset.evaluate()` with ground-truth `expected_output` per case, and produces two independent `EvaluationReport` objects with a clearly measured +0.80 improvement.
- **Custom numpy vector store** (`rag/vector_store.py:54–100`): implemented from scratch with cosine similarity instead of relying on ChromaDB, demonstrating deep understanding of the RAG pipeline.

## Top Areas for Improvement

- Eval questions are tightly coupled to a single document; adding a second real document and cross-document questions would strengthen coverage and test retrieval selection.
- An MCP server exposing knowledge base search as an MCP tool would extend the system beyond CLI-only use and qualify for the "MCP servers" innovation signal in the rubric.

---

### 1. System Architecture & Design

**Feedback:** The project has four specialized agents with clearly distinct roles: `IngestorAgent` (`agents/ingestor.py:21`) reads and chunks documents into the vector store; `RetrieverAgent` (`agents/retriever.py:15`) performs semantic search and returns a typed `RetrievalResult(query, chunks: list[RetrievedChunk], summary)` (`agents/retriever.py:9–17`); `MemoryAgent` (`agents/memory_agent.py:35`) summarizes conversation history and preferences into a typed `MemoryContext(history_summary, preferences, key_topics)` (`agents/memory_agent.py:17–21`); and `SynthesizerAgent` (`agents/synthesizer.py:23`) orchestrates all three to generate the final answer. Each agent lives in its own module, uses the correct model tier (haiku for cheap/fast tasks, sonnet for orchestration), and follows the lazy-init pattern. Inter-agent communication uses structured Pydantic models — the Synthesizer's tools receive typed objects, enabling explicit, inspectable data flow across the RAG and memory layers.

**Areas for improvement:**
- The eval judge (`suite.py:32`) and baseline (`suite.py:74`) are also `Agent` instances — extracting the judge into a named `JudgeAgent` module would make the full agent inventory immediately visible.
- Consider adding OTEL spans around the inter-agent delegation calls to make the Synthesizer → Retriever/Memory chain visible in traces.

---

### 2. Implementation & Functionality

**Feedback:** All required components are implemented and working. **RAG**: sentence-transformers `all-MiniLM-L6-v2` embeddings with numpy cosine similarity search (`rag/vector_store.py:54–100`); upsert semantics prevent duplicates on re-ingest (`vector_store.py:73–76`). **Memory**: SQLite at `data/memory.db` with two tables — `exchanges` for session-scoped conversation history and `preferences` for key-value user preferences (`memory/store.py:19–33`); the Synthesizer reads and writes both via tools (`synthesizer.py:44–68`). **Guardrails**: regex PII scrubbing for email, Brazilian phone, CPF, and credit card applied before every memory write (`guardrails/pii.py:4–32`, `synthesizer.py:80`). **OTEL**: Logfire with `instrument_pydantic_ai()` when `LOGFIRE_TOKEN` is set, falling back to `ConsoleSpanExporter` (`observability/setup.py:8–16`). **Local storage**: vectors persisted as `.npy` + JSON (`data/vectors/`), memory in SQLite. **Pydantic AI and Pydantic Evals**: both correctly used throughout. Measurable improvement: +0.80 average score baseline → full system.

**Areas for improvement:**
- The `get_history` function in `memory/store.py:47` opens a connection outside a context manager and closes it manually — refactor to use `with _connect() as conn:` for consistency with `save_exchange` and `save_preference`.
- Consider adding a user-facing PII warning when the guardrail fires (currently scrubbing is silent in chat mode).

---

### 3. Evaluation & Metrics

**Feedback:** Pydantic Evals is present and actively used. `evaluation/suite.py:16–17` imports `Case`, `Dataset`, `Evaluator`, `EvaluatorContext`, and `EvaluationReason` from `pydantic_evals`. A custom `RelevanceEvaluator` subclasses `Evaluator[str, str, str]` (`suite.py:58`) and calls `Dataset.evaluate()` twice — once for the baseline task and once for the full system (`suite.py:164–173`). Each of the 8 cases carries an `expected_output` ground-truth string (`suite.py:126`), and the LLM judge (`claude-haiku-4-5`) scores correctness against it using structured output (`_Score` Pydantic model, `suite.py:24–26`). Each eval question uses a content-hashed session ID (`suite.py:159`) to prevent history contamination between cases. Results: baseline avg 0.12, full system avg 0.92, delta +0.80 — a clear, reproducible demonstration of RAG value for private document knowledge.

**Areas for improvement:**
- The eval questions are tightly coupled to a single document (the Rafael meeting notes). Adding a second real document and questions that span across documents would test retrieval selection behavior and improve coverage.
- Consider saving eval results to a file (e.g. `data/eval_results.json`) so results are reproducible and trackable across runs without re-running the LLM calls.

---

### 4. Code Quality & Engineering Practices

**Feedback:** Structure is clean: one file per responsibility, no mixed concerns, each module directory has an `__init__.py`. Type annotations are used throughout (`from __future__ import annotations` at the top of each agent file). Dataclasses are used for deps injection (`SynthesizerDeps` at `synthesizer.py:13`), search results (`SearchResult` at `vector_store.py:61`), and PII output (`PIIResult` at `guardrails/pii.py:20`). The lazy singleton pattern is applied consistently across all three agents. No LangChain, LlamaIndex, or other wrong frameworks are present. The `pyproject.toml` uses `[dependency-groups]` correctly. Naming conventions are clear and consistent.

**Areas for improvement:**
- `memory/store.py:47–55` (`get_history`) opens a connection with `conn = _connect()` and calls `conn.close()` manually while other functions use `with _connect() as conn:` — inconsistency that could leak connections on exception.
- The `evaluation/suite.py` imports `hashlib` inside the `run_evaluation` function (`suite.py:150`) — minor but could move to top-level imports for consistency.

---

### 5. Documentation & User Experience

**Feedback:** The README has: system purpose, ASCII architecture diagram, component table with file paths, 5-step setup, usage examples for all 4 CLI commands, a `## Demo` section with actual terminal output for `ingest`, `chat`, `eval`, and `stats`, and an explanation of the evaluation methodology including the +0.80 result. The CLI uses Typer + Rich with colored output, session ID display, and an empty-knowledge-base tip. Setup requires only 3 commands: `cp .env.example .env`, `uv sync`, `uv run python main.py chat`.

**Areas for improvement:**
- Add a `.env.example` file if not already present; the README references it in setup but it may not be committed to the repo.
- The Demo section shows CLI output but not the OTEL/Logfire trace output — adding a trace snippet would demonstrate the observability layer end-to-end.

---

### 6. Innovation & Initiative

**Feedback:** Two clear beyond-requirements decisions. First, the custom numpy vector store (`rag/vector_store.py`) was built from scratch instead of using ChromaDB — this eliminated a hard dependency (onnxruntime lacks macOS 26 arm64 wheels) and shows understanding of cosine similarity at the implementation level, not just the API level. Second, the eval methodology uses `expected_output` ground-truth per case (`suite.py:126`) and an LLM judge with structured output type (`output_type=_Score`, `suite.py:34`) — this is more rigorous than a bare relevance score and reflects real eval-driven development thinking. The user preferences system (automatic preference learning via `save_user_preference` tool, `synthesizer.py:64–68`) is also a nice addition beyond the minimum memory requirement.

**Areas for improvement:**
- An MCP server exposing the knowledge base search as an MCP tool would extend the system beyond CLI-only use and qualify for the "MCP servers" innovation signal in the rubric.
- The eval judge is functionally an agent but is instantiated as an internal helper — making it an explicit named agent (e.g. `JudgeAgent`) would make the system's agent count and architecture more visible.

---

*Generated by capstone-assessor skill — 2026-06-16*
