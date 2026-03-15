from __future__ import annotations

import typer

from src.common.logging import setup_logging
from src.common.settings import get_settings
from src.eval.run_retrieval_eval import evaluate_retrieval, render_retrieval_report, save_retrieval_report

app = typer.Typer(add_completion=False)


@app.command()
def main() -> None:
    settings = get_settings()
    setup_logging(settings.log_level)
    report = evaluate_retrieval(settings=settings)
    json_path = save_retrieval_report(report, settings=settings)
    typer.echo(render_retrieval_report(report))
    typer.echo("")
    typer.echo(f"Saved JSON report: {json_path}")
    typer.echo(f"Saved CSV report: {json_path.with_suffix('.csv')}")


if __name__ == "__main__":
    app()
