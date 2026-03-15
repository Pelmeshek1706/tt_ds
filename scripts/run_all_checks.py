from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

import typer

ROOT = Path(__file__).resolve().parents[1]
app = typer.Typer(add_completion=False)


def _run_step(label: str, command: list[str]) -> None:
    typer.echo(f"\n=== {label} ===")
    typer.echo(" ".join(command))
    completed = subprocess.run(command, cwd=ROOT, check=False)
    if completed.returncode != 0:
        raise typer.Exit(completed.returncode)


@app.command()
def main(
    modes: str = "bm25,dense,hybrid,chunk,auto",
    top_k: int = 10,
    include_agent: bool = True,
) -> None:
    python_bin = sys.executable
    ruff_bin = shutil.which("ruff")
    if ruff_bin is None:
        raise typer.BadParameter("ruff is not installed in the current environment.")

    _run_step("Ruff", [ruff_bin, "check", "."])
    _run_step("Pytest", [python_bin, "-m", "pytest"])
    _run_step("Retrieval Eval", [python_bin, "scripts/run_eval.py"])
    _run_step(
        "Track Benchmark",
        [python_bin, "scripts/run_track_benchmark.py", "--modes", modes, "--top-k", str(top_k)],
    )

    if include_agent:
        _run_step("Agent Eval", [python_bin, "scripts/run_agent_eval.py"])


if __name__ == "__main__":
    app()
