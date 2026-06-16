import asyncio
import os
import uuid
from pathlib import Path

import typer
from dotenv import load_dotenv
from rich.console import Console
from rich.prompt import Prompt
from rich.table import Table

load_dotenv()

from observability.setup import setup_observability

setup_observability()

app = typer.Typer(help="Second Brain — multi-agent work assistant")
console = Console()


@app.command()
def ingest(file_path: str = typer.Argument(..., help="Path to the document to ingest")):
    """Ingest a document into the knowledge base."""
    from agents.ingestor import ingest as do_ingest

    path = Path(file_path)
    if not path.exists():
        console.print(f"[red]File not found:[/red] {file_path}")
        raise typer.Exit(1)

    console.print(f"[yellow]Ingesting[/yellow] {path.name}...")
    result = asyncio.run(do_ingest(str(path)))
    console.print(f"[green]Done.[/green] {result}")


@app.command()
def chat(
    session_id: str = typer.Option(None, help="Session ID (generated if omitted)"),
):
    """Start an interactive chat session with your second brain."""
    from agents.synthesizer import chat as do_chat
    from rag.vector_store import get_stats

    sid = session_id or str(uuid.uuid4())[:8]
    stats = get_stats()

    console.print("\n[bold green]Second Brain[/bold green] — your work assistant")
    console.print(f"  Session: [dim]{sid}[/dim]  |  Knowledge base: [dim]{stats['total_chunks']} chunks[/dim]")
    if stats["total_chunks"] == 0:
        console.print("[yellow]  Tip:[/yellow] Run [bold]ingest <file>[/bold] to add documents first.\n")
    else:
        console.print()

    while True:
        try:
            question = Prompt.ask("[bold blue]You[/bold blue]")
        except (KeyboardInterrupt, EOFError):
            console.print("\n[dim]Goodbye.[/dim]")
            break

        if question.strip().lower() in ("exit", "quit", "q"):
            console.print("[dim]Goodbye.[/dim]")
            break

        with console.status("[dim]Thinking...[/dim]"):
            response = asyncio.run(do_chat(question, session_id=sid))

        console.print(f"[bold green]Brain:[/bold green] {response}\n")


@app.command()
def eval():
    """Run the evaluation suite: baseline LLM vs full system (via Pydantic Evals)."""
    from evaluation.suite import run_evaluation
    from rag.vector_store import get_stats

    stats = get_stats()
    if stats["total_chunks"] == 0:
        console.print("[red]Knowledge base is empty.[/red] Run [bold]ingest[/bold] first.")
        raise typer.Exit(1)

    console.print("[yellow]Running evaluation...[/yellow] (this may take a few minutes)\n")
    baseline_report, system_report, rows = asyncio.run(run_evaluation())

    # Pydantic Evals native reports
    console.print("\n[bold cyan]── Baseline report (Pydantic Evals) ──[/bold cyan]")
    baseline_report.print()

    console.print("\n[bold cyan]── Full system report (Pydantic Evals) ──[/bold cyan]")
    system_report.print()

    # Delta comparison table
    table = Table(title="Comparison: Baseline vs Full System", show_lines=True)
    table.add_column("Question", max_width=38)
    table.add_column("Baseline", justify="center")
    table.add_column("Full System", justify="center")
    table.add_column("Δ Score", justify="center")

    total_bl, total_sys = 0.0, 0.0
    for r in rows:
        delta = r.system_score - r.baseline_score
        delta_str = f"[green]+{delta:.2f}[/green]" if delta > 0.01 else (
            f"[red]{delta:.2f}[/red]" if delta < -0.01 else "[dim]0.00[/dim]"
        )
        table.add_row(
            r.question[:55],
            f"{r.baseline_score:.2f} ({r.baseline_latency_s:.1f}s)",
            f"{r.system_score:.2f} ({r.system_latency_s:.1f}s)",
            delta_str,
        )
        total_bl += r.baseline_score
        total_sys += r.system_score

    n = len(rows)
    table.add_row(
        "[bold]Average[/bold]",
        f"[bold]{total_bl/n:.2f}[/bold]",
        f"[bold]{total_sys/n:.2f}[/bold]",
        f"[bold]{(total_sys-total_bl)/n:+.2f}[/bold]",
    )

    console.print()
    console.print(table)
    console.print(
        f"\n[green]Full system improved average score by "
        f"{(total_sys - total_bl)/n:+.2f} over baseline.[/green]"
    )


@app.command()
def stats():
    """Show knowledge base and memory statistics."""
    from memory.store import get_preferences, get_history
    from rag.vector_store import get_stats

    kb = get_stats()
    console.print(f"Knowledge base: [bold]{kb['total_chunks']}[/bold] chunks")
    prefs = get_preferences()
    console.print(f"Saved preferences: [bold]{len(prefs)}[/bold]")


if __name__ == "__main__":
    app()
