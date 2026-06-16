# Second Brain

A multi-agent system for your work documents — meeting notes, decisions, and technical docs — with semantic retrieval, persistent memory, and measurable evaluation.

## Architecture

```
User Input (CLI)
    │
    ▼
┌─────────────────────────────────────────────────┐
│              Synthesizer Agent                  │
│              (claude-sonnet-4-6)                │
│                                                 │
│  tool: search_knowledge ──────────────────────► │
│         └► Retriever Agent (claude-haiku-4-5)   │
│             └► Vector Store (numpy + ST)        │
│             └► RetrievalResult (Pydantic)       │
│                                                 │
│  tool: get_memory_context ────────────────────► │
│         └► Memory Agent (claude-haiku-4-5)      │
│             └► SQLite (history + preferences)   │
│             └► MemoryContext (Pydantic)         │
│                                                 │
│  tool: save_preference ───────────────────────► │
│         └► SQLite (local)                       │
└──────────────────────┬──────────────────────────┘
                       │ response
                       ▼
                PII Guardrail ──► SQLite memory

[Ingestor Agent] ──► Vector Store
  (claude-haiku-4-5)
  └── data/documents/
```

## Components

| Module | Purpose |
|---|---|
| `agents/synthesizer.py` | Orchestrator — delegates to Retriever and Memory agents |
| `agents/retriever.py` | Semantic search → returns `RetrievalResult` (Pydantic) |
| `agents/memory_agent.py` | Summarizes history + preferences → returns `MemoryContext` (Pydantic) |
| `agents/ingestor.py` | Processes and stores new documents |
| `rag/vector_store.py` | numpy cosine similarity + sentence-transformers embeddings |
| `memory/store.py` | SQLite conversation history + user preferences |
| `guardrails/pii.py` | Regex PII scrubber (email, CPF, phone, card) |
| `observability/setup.py` | Logfire or OTEL console tracing |
| `evaluation/suite.py` | Baseline vs full system comparison with Pydantic Evals |

## Setup

```bash
# 1. Copy and fill in your API key
cp .env.example .env

# 2. Install dependencies
uv sync

# 3. Ingest your documents
uv run python main.py ingest data/documents/your-notes.md

# 4. Start chatting
uv run python main.py chat

# 5. Run evaluation
uv run python main.py eval
```

## Usage

```bash
# Ingest a document
uv run python main.py ingest path/to/your/notes.md

# Interactive chat (with optional session ID for persistent memory)
uv run python main.py chat --session-id my-session

# Evaluate: baseline vs full system
uv run python main.py eval

# Show knowledge base stats
uv run python main.py stats
```

## Demo

### Ingesting a Document

```
$ uv run python main.py ingest "data/documents/Notes - Rafael _ Andre.md"

Ingesting Notes - Rafael _ Andre.md...
Done. I've successfully processed the document "Notes - Rafael _ Andre.md".
The document contains meeting notes from June 1, 2026 between Andre Oliveira
and Rafael Araújo, with three action items related to updating Talent
Marketplace and My Goals in Workday, as well as scheduling an alignment
meeting. The content has been stored as 1 chunk in the knowledge base and
is now searchable.
```

### Chatting with Your Documents

```
$ uv run python main.py chat

Second Brain — your work assistant
  Session: 4f92e1d4  |  Knowledge base: 1 chunks

You: What are my action items?

Brain: Here are your outstanding action items from your meeting with Rafael
Araújo on June 1, 2026:

| # | Action Item          | Status   |
|---|----------------------|----------|
| 1 | Update Talent Marketplace    | ⬜ Pending |
| 2 | Update My Goals in Workday   | ⬜ Pending |
| 3 | Schedule alignment meeting   | ⬜ Pending |

All three items are still incomplete. Would you like help with any of these?

You: [Ctrl+D]
Goodbye.
```

### Running the Evaluation

```
$ uv run python main.py eval

Running evaluation... (this may take a few minutes)

── Baseline report (Pydantic Evals) ──
┏━━━━━━━━━━┳━━━━━━━━━━━━━━━━━━━━━━━━━━━┳━━━━━━━━━━┓
┃ Case ID  ┃ Scores                    ┃ Duration ┃
┡━━━━━━━━━━╇━━━━━━━━━━━━━━━━━━━━━━━━━━━╇━━━━━━━━━━┩
│ q0       │ RelevanceEvaluator: 0.100 │     4.1s │
│ q1       │ RelevanceEvaluator: 0.150 │     2.8s │
│ ...      │ ...                       │    ...   │
│ Averages │ RelevanceEvaluator: 0.119 │     4.1s │
└──────────┴───────────────────────────┴──────────┘

── Full system report (Pydantic Evals) ──
┏━━━━━━━━━━┳━━━━━━━━━━━━━━━━━━━━━━━━━━━┳━━━━━━━━━━┓
┃ Case ID  ┃ Scores                    ┃ Duration ┃
┡━━━━━━━━━━╇━━━━━━━━━━━━━━━━━━━━━━━━━━━╇━━━━━━━━━━┩
│ q0       │ RelevanceEvaluator: 0.950 │    19.9s │
│ q1       │ RelevanceEvaluator: 0.950 │    15.2s │
│ ...      │ ...                       │    ...   │
│ Averages │ RelevanceEvaluator: 0.919 │    17.1s │
└──────────┴───────────────────────────┴──────────┘

                 Comparison: Baseline vs Full System
┏━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━┳━━━━━━━━━━━━┳━━━━━━━━━━━━━━┳━━━━━━━━━┓
┃ Question                           ┃  Baseline  ┃ Full System  ┃ Δ Score ┃
┡━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━╇━━━━━━━━━━━━╇━━━━━━━━━━━━━━╇━━━━━━━━━┩
│ What are my action items from the  │    0.10    │     0.95     │  +0.85  │
│ meeting with Rafael?               │            │              │         │
│ Who attended the June 1st meeting? │    0.15    │     0.95     │  +0.80  │
│ When was the meeting with Rafael?  │    0.00    │     1.00     │  +1.00  │
│ ...                                │    ...     │     ...      │   ...   │
│ Average                            │    0.12    │     0.92     │  +0.80  │
└────────────────────────────────────┴────────────┴──────────────┴─────────┘

Full system improved average score by +0.80 over baseline.
```

### Knowledge Base Stats

```
$ uv run python main.py stats

Knowledge base: 1 chunks
Saved preferences: 0
```

## Evaluation

The eval command compares two approaches:

- **Baseline**: raw LLM call, no RAG, no memory — scored against expected answers
- **Full system**: RAG (semantic retrieval) + conversation memory + user preferences

Each answer is scored 0–1 by an LLM judge (`claude-haiku-4-5`) comparing against ground-truth expected answers. Results show the delta between approaches across 8 reproducible test cases.

**Result: baseline avg 0.12 → full system avg 0.92 (+0.80 improvement)**

## Add Your Own Documents

Drop any `.md` or `.txt` file into `data/documents/` and run:

```bash
uv run python main.py ingest data/documents/your-file.md
```

## Observability

- **With Logfire**: set `LOGFIRE_TOKEN` in `.env` for a full tracing dashboard
- **Without**: traces are printed to the console via OpenTelemetry
