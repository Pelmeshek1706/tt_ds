from __future__ import annotations

import typer

from src.common.logging import setup_logging
from src.common.settings import get_settings
from src.eval.run_retrieval_eval import evaluate_retrieval, save_retrieval_report

app = typer.Typer(add_completion=False)


@app.command()
def main() -> None:
    settings = get_settings()
    setup_logging(settings.log_level)
    report = evaluate_retrieval(settings=settings)
    save_retrieval_report(report, settings=settings)


if __name__ == "__main__":
    app()
