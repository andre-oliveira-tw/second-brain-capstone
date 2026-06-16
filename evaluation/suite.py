"""
Evaluation suite using Pydantic Evals.

Methodology (eval-driven development):
1. Define evaluation dataset BEFORE building (questions that require document knowledge)
2. Measure baseline: raw LLM, no RAG, no memory
3. Measure full system: RAG + memory
4. Compare — improvement demonstrates value of each component
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass

from pydantic import BaseModel
from pydantic_ai import Agent
from pydantic_evals import Case, Dataset
from pydantic_evals.evaluators import Evaluator, EvaluatorContext, EvaluationReason

# ── LLM judge agent (lazy) ────────────────────────────────────────────────────

_judge_agent: Agent | None = None


class _Score(BaseModel):
    score: float
    reason: str


def _get_judge() -> Agent:
    global _judge_agent
    if _judge_agent is None:
        _judge_agent = Agent(
            "anthropic:claude-haiku-4-5-20251001",
            output_type=_Score,
            system_prompt=(
                "You evaluate answer quality. Given a question and an answer, "
                "return a score between 0.0 (irrelevant/wrong) and 1.0 (accurate and complete), "
                "plus a brief reason."
            ),
        )
    return _judge_agent


async def _llm_score(question: str, answer: str, expected: str) -> tuple[float, str]:
    prompt = (
        f"Question: {question}\n\n"
        f"Expected answer (ground truth): {expected}\n\n"
        f"Actual answer: {answer}"
    )
    result = await _get_judge().run(prompt)
    score = max(0.0, min(1.0, result.output.score))
    return score, result.output.reason


# ── Custom evaluator (registered in the Dataset) ──────────────────────────────

@dataclass
class RelevanceEvaluator(Evaluator[str, str, str]):
    """LLM-as-judge: scores answer correctness against the expected output, 0.0 to 1.0."""

    async def evaluate(self, ctx: EvaluatorContext[str, str, str]) -> EvaluationReason:
        score, reason = await _llm_score(ctx.inputs, ctx.output, ctx.expected_output)
        return EvaluationReason(value=score, reason=reason)


# ── Baseline agent (lazy) ─────────────────────────────────────────────────────

_baseline_agent: Agent | None = None


def _get_baseline() -> Agent:
    global _baseline_agent
    if _baseline_agent is None:
        _baseline_agent = Agent(
            "anthropic:claude-sonnet-4-6",
            system_prompt="You are a helpful assistant. Answer questions as best you can.",
        )
    return _baseline_agent


# ── Eval dataset ──────────────────────────────────────────────────────────────

# Each entry: (question, expected_answer_from_document)
QUESTIONS: list[tuple[str, str]] = [
    (
        "What are my action items from the meeting with Rafael?",
        "Atualizar Talent Marketplace, Atualizar My Goals no Workday, Marcar reunião de alinhamento",
    ),
    (
        "Who attended the June 1st meeting?",
        "Andre Oliveira and Rafael Araújo",
    ),
    (
        "What do I need to update in Workday?",
        "My Goals in Workday (Atualizar My Goals no Workday)",
    ),
    (
        "What is the Talent Marketplace task I need to complete?",
        "Update (Atualizar) the Talent Marketplace",
    ),
    (
        "When was the meeting with Rafael Araújo?",
        "June 1, 2026",
    ),
    (
        "What alignment meeting do I need to schedule?",
        "Marcar reunião de alinhamento — schedule an alignment meeting",
    ),
    (
        "What are my pending work tasks?",
        "Update Talent Marketplace, update My Goals in Workday, schedule alignment meeting",
    ),
    (
        "What happened in the Rafael meeting on June 1st, 2026?",
        "Meeting between Andre Oliveira and Rafael Araújo with three action items: "
        "Atualizar Talent Marketplace, Atualizar My Goals no Workday, Marcar reunião de alinhamento",
    ),
]


def build_dataset() -> Dataset[str, str]:
    """Build the evaluation dataset with RelevanceEvaluator attached."""
    ds: Dataset[str, str] = Dataset(
        name="second_brain_eval",
        cases=[
            Case(name=f"q{i}", inputs=q, expected_output=expected)
            for i, (q, expected) in enumerate(QUESTIONS)
        ],
    )
    ds.add_evaluator(RelevanceEvaluator())
    return ds


# ── Run ───────────────────────────────────────────────────────────────────────

@dataclass
class ComparisonRow:
    question: str
    baseline_score: float
    system_score: float
    baseline_latency_s: float
    system_latency_s: float


async def run_evaluation() -> tuple[object, object, list[ComparisonRow]]:
    """
    Runs both baseline and full system through the pydantic_evals Dataset.
    Returns (baseline_report, system_report, comparison_rows).
    """
    from agents.synthesizer import chat as system_chat

    async def baseline_task(question: str) -> str:
        result = await _get_baseline().run(question)
        return result.output

    async def full_system_task(question: str) -> str:
        # Each question gets its own isolated session to avoid history contamination
        session_id = "eval_" + hashlib.md5(question.encode()).hexdigest()[:8]
        return await system_chat(question, session_id=session_id)

    dataset = build_dataset()

    baseline_report = await dataset.evaluate(
        baseline_task,
        name="baseline — LLM only (no RAG, no memory)",
        progress=True,
    )
    system_report = await dataset.evaluate(
        full_system_task,
        name="full system — RAG + memory",
        progress=True,
    )

    # Build comparison rows from the two reports
    rows: list[ComparisonRow] = []
    for bl, sys in zip(baseline_report.cases, system_report.cases):
        bl_score = bl.scores.get("RelevanceEvaluator")
        sys_score = sys.scores.get("RelevanceEvaluator")
        rows.append(ComparisonRow(
            question=bl.inputs,
            baseline_score=float(bl_score.value) if bl_score else 0.0,
            system_score=float(sys_score.value) if sys_score else 0.0,
            baseline_latency_s=bl.task_duration,
            system_latency_s=sys.task_duration,
        ))

    return baseline_report, system_report, rows
