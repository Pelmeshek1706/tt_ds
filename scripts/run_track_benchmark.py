from __future__ import annotations

import typer

from src.common.logging import setup_logging
from src.common.settings import get_settings
from src.eval.track_benchmark import (
    benchmark_retrieval_modes,
    benchmark_summary,
    parse_modes,
    render_markdown,
    render_summary,
    save_benchmark_report,
)

app = typer.Typer(add_completion=False)


@app.command()
def main(
    modes: str = "bm25,dense,hybrid,chunk,auto",
    top_k: int = 10,
) -> None:
    settings = get_settings()
    setup_logging(settings.log_level)

    results = benchmark_retrieval_modes(
        queries_path=settings.eval_queries_path,
        qrels_path=settings.eval_qrels_path,
        modes=parse_modes(modes),
        top_k=top_k,
    )
    summary = benchmark_summary(
        queries_path=settings.eval_queries_path,
        qrels_path=settings.eval_qrels_path,
    )
    json_path, markdown_path = save_benchmark_report(results, settings=settings, summary=summary)
    typer.echo(render_summary(summary))
    typer.echo("")
    typer.echo(render_markdown(results))
    typer.echo("")
    typer.echo(f"Saved JSON report: {json_path}")
    typer.echo(f"Saved Markdown report: {markdown_path}")


if __name__ == "__main__":
    app()
