from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Optional
import typer
from rich.console import Console
from rich.table import Table

from autodata.core.config import load_config
from autodata.core.schemas import SourceDocument
from autodata.llm.factory import build_llm_client
from autodata.pipeline.build import build_orchestrator
from autodata.training.exporters import export_dpo, export_grpo, export_sft

app = typer.Typer(help="Autodata Lite CLI")
console = Console()


@app.command("run-one")
def run_one(
    config: Path = typer.Option(..., "--config", "-c", help="Path to YAML config"),
    input: Path = typer.Option(..., "--input", "-i", help="Source document text file"),
    doc_id: str = typer.Option("doc_001", "--doc-id", help="Document ID"),
    output_dir: Optional[Path] = typer.Option(None, "--output-dir", "-o", help="Output directory"),
    title: Optional[str] = typer.Option(None, "--title", help="Optional title"),
):
    """Run the generation loop for one document."""
    cfg = load_config(config)
    llm = build_llm_client(cfg)
    orchestrator = build_orchestrator(cfg, llm, str(output_dir) if output_dir else None)
    text = input.read_text(encoding="utf-8")
    doc = SourceDocument(id=doc_id, domain=cfg.domain, title=title or input.stem, text=text)
    result = asyncio.run(orchestrator.run_document(doc))

    table = Table(title="Autodata Run Result")
    table.add_column("Field")
    table.add_column("Value")
    table.add_row("run_id", result.run_id)
    table.add_row("document", result.source_document_id)
    table.add_row("accepted", str(result.accepted))
    table.add_row("attempts", str(len(result.attempts)))
    table.add_row("reason", result.final_decision.reason)
    table.add_row("weak_avg", str(result.final_decision.summary.weak_avg))
    table.add_row("strong_avg", str(result.final_decision.summary.strong_avg))
    table.add_row("gap", str(result.final_decision.summary.gap))
    console.print(table)


@app.command("run-batch")
def run_batch(
    config: Path = typer.Option(..., "--config", "-c"),
    input_dir: Path = typer.Option(..., "--input-dir", "-i"),
    output_dir: Optional[Path] = typer.Option(None, "--output-dir", "-o"),
    suffix: str = typer.Option(".txt", "--suffix"),
):
    """Run the loop for every text file in a directory, sequentially."""
    cfg = load_config(config)
    llm = build_llm_client(cfg)
    orchestrator = build_orchestrator(cfg, llm, str(output_dir) if output_dir else None)

    async def _run_all():
        results = []
        for path in sorted(input_dir.glob(f"*{suffix}")):
            doc = SourceDocument(id=path.stem, domain=cfg.domain, title=path.stem, text=path.read_text(encoding="utf-8"))
            console.print(f"Running [bold]{path.name}[/bold]")
            results.append(await orchestrator.run_document(doc))
        return results

    results = asyncio.run(_run_all())
    accepted = sum(1 for r in results if r.accepted)
    console.print(f"Finished {len(results)} documents. Accepted: {accepted}.")


@app.command("export-sft")
def cli_export_sft(
    input_dir: Path = typer.Option(..., "--input-dir", "-i"),
    output: Path = typer.Option(..., "--output", "-o"),
):
    n = export_sft(input_dir, output)
    console.print(f"Wrote {n} SFT rows to {output}")


@app.command("export-dpo")
def cli_export_dpo(
    input_dir: Path = typer.Option(..., "--input-dir", "-i"),
    output: Path = typer.Option(..., "--output", "-o"),
):
    n = export_dpo(input_dir, output)
    console.print(f"Wrote {n} DPO rows to {output}")


@app.command("export-grpo")
def cli_export_grpo(
    input_dir: Path = typer.Option(..., "--input-dir", "-i"),
    output: Path = typer.Option(..., "--output", "-o"),
):
    n = export_grpo(input_dir, output)
    console.print(f"Wrote {n} GRPO rows to {output}")


if __name__ == "__main__":
    app()
