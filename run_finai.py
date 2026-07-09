"""Small command runner for the FinAI project.

This keeps the day-to-day workflow simple:

    python run_finai.py refresh
    python run_finai.py app
"""

from __future__ import annotations

import argparse
import importlib.util
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parent


def run(command: list[str]) -> None:
    print(f"\n> {' '.join(command)}")
    subprocess.run(command, cwd=ROOT, check=True)


def python_module(module: str, *args: str) -> list[str]:
    return [sys.executable, "-m", module, *args]


def setup() -> None:
    run([sys.executable, "-m", "pip", "install", "--upgrade", "pip"])
    run([sys.executable, "-m", "pip", "install", "-e", ".", "-r", "requirements.txt"])


def refresh(size: str) -> None:
    if size == "demo":
        run(
            python_module(
                "finai_agent.pipeline",
                "--customers",
                "1000",
                "--merchants",
                "150",
                "--transactions",
                "10000",
                "--campaigns",
                "2500",
                "--support-cases",
                "1200",
            )
        )
    else:
        run(python_module("finai_agent.pipeline"))
    run(python_module("finai_agent.modeling"))
    run(python_module("finai_agent.decision_engine"))
    run(python_module("finai_agent.executive_summary"))
    run(python_module("finai_agent.rag_ingestion"))
    run(python_module("finai_agent.evaluation"))


def test() -> None:
    if importlib.util.find_spec("pytest"):
        run([sys.executable, "-m", "pytest"])
    else:
        run([sys.executable, "-m", "unittest", "discover", "-s", "tests"])


def app() -> None:
    run(["streamlit", "run", "app/streamlit_app.py"])


def api() -> None:
    run(["uvicorn", "app.api:app", "--reload", "--host", "0.0.0.0", "--port", "8080"])


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="FinAI project runner")
    parser.add_argument(
        "command",
        choices=["setup", "refresh", "demo", "test", "app", "api"],
        help=(
            "setup installs dependencies; refresh rebuilds full outputs; demo rebuilds a smaller dataset; "
            "test runs tests; app starts Streamlit; api starts FastAPI."
        ),
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.command == "setup":
        setup()
    elif args.command == "refresh":
        refresh(size="full")
    elif args.command == "demo":
        refresh(size="demo")
    elif args.command == "test":
        test()
    elif args.command == "app":
        app()
    elif args.command == "api":
        api()


if __name__ == "__main__":
    main()
