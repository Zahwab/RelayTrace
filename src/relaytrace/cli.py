"""Command-line task factory entry point."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from relaytrace.factory import generate_task_set
from relaytrace.packages import save_task_package


def main() -> None:
    parser = argparse.ArgumentParser(prog="relaytrace")
    subparsers = parser.add_subparsers(dest="command", required=True)
    demo = subparsers.add_parser("demo", help="Generate a reproducible sample task set")
    demo.add_argument("--output", type=Path, default=Path("data/demo"))
    demo.add_argument("--seed", type=int, default=2407)
    demo.add_argument("--count", type=int, default=10)
    demo.add_argument("--scan-artifacts", action="store_true")
    args = parser.parse_args()

    if args.command == "demo":
        tasks = generate_task_set(args.seed, args.count)
        paths = [
            save_task_package(
                task,
                args.output,
                scan_artifacts=args.scan_artifacts,
            )
            for task in tasks
        ]
        print(
            json.dumps(
                {
                    "generated_tasks": len(paths),
                    "output_directory": str(args.output.resolve()),
                    "mock_model_results": False,
                },
                indent=2,
            )
        )


if __name__ == "__main__":
    main()
