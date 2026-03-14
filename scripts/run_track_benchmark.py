from __future__ import annotations

import typer

from src.common.logging import setup_logging
from src.common.settings import get_settings
from src.eval.track_benchmark import benchmark_retrieval_modes, parse_modes, save_benchmark_report

app = typer.Typer(add_completion=False)


@app.command()
def main(
    modes: str = "dense,keyword,hybrid,chunk,auto",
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
    save_benchmark_report(results, settings=settings)


if __name__ == "__main__":
    app()
