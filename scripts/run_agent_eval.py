from __future__ import annotations

import typer

from src.common.logging import setup_logging
from src.common.settings import get_settings
from src.eval.run_agent_eval import evaluate_agent, save_agent_report

app = typer.Typer(add_completion=False)


@app.command()
def main() -> None:
    settings = get_settings()
    setup_logging(settings.log_level)
    report = evaluate_agent(settings=settings)
    save_agent_report(report, settings=settings)


if __name__ == "__main__":
    app()
