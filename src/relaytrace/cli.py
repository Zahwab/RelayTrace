"""Command-line task factory, package verifier, and evaluation entry point."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from relaytrace.adapters import MockAdapter, OpenAICompatibleVisionAdapter
from relaytrace.factory import generate_task_set
from relaytrace.packages import load_task_packages, save_task_package, verify_task_package
from relaytrace.scoring import score_predictions


def main() -> None:
    parser = argparse.ArgumentParser(prog="relaytrace")
    subparsers = parser.add_subparsers(dest="command", required=True)

    demo = subparsers.add_parser("demo", help="Generate a reproducible sample task set")
    demo.add_argument("--output", type=Path, default=Path("data/demo"))
    demo.add_argument("--seed", type=int, default=2407)
    demo.add_argument("--count", type=int, default=10)
    demo.add_argument("--layout", choices=("ladder", "ladder_reversed", "horizontal_bus"), default="ladder")
    demo.add_argument("--symbol-style", choices=("iec", "nema"), default="iec")
    demo.add_argument("--scan-artifacts", action="store_true")

    verify = subparsers.add_parser("verify", help="Verify saved task packages for integrity and zero leakage")
    verify.add_argument("directory", type=Path)

    evaluate = subparsers.add_parser("evaluate", help="Evaluate saved packages with Mock or configured API adapter")
    evaluate.add_argument("directory", type=Path)
    evaluate.add_argument("--adapter", choices=("mock", "api"), default="mock")

    args = parser.parse_args()

    if args.command == "demo":
        tasks = generate_task_set(args.seed, args.count)
        paths = [
            save_task_package(
                task,
                args.output,
                layout=args.layout,
                symbol_style=args.symbol_style,
                scan_artifacts=args.scan_artifacts,
            )
            for task in tasks
        ]
        print(
            json.dumps(
                {
                    "generated_tasks": len(paths),
                    "output_directory": str(args.output.resolve()),
                    "layout": args.layout,
                    "symbol_style": args.symbol_style,
                    "scan_artifacts": args.scan_artifacts,
                    "mock_model_results": False,
                },
                indent=2,
            )
        )
    elif args.command == "verify":
        pkg_dirs = sorted(p for p in args.directory.iterdir() if p.is_dir()) if args.directory.is_dir() else []
        reports = [verify_task_package(p) for p in pkg_dirs]
        all_ok = bool(reports) and all(r["valid"] for r in reports)
        print(
            json.dumps(
                {"checked": len(reports), "all_valid": all_ok, "reports": reports},
                indent=2,
            )
        )
        if not all_ok:
            raise SystemExit(1)
    elif args.command == "evaluate":
        tasks = load_task_packages(args.directory)
        if not tasks:
            raise SystemExit(f"No valid task packages found in {args.directory}")
        adapter = (
            MockAdapter()
            if args.adapter == "mock"
            else OpenAICompatibleVisionAdapter.from_env()
        )
        predictions: dict[str, object] = {}
        for task in tasks:
            model_dir = args.directory / task.task_id / "model_input"
            task_json = json.loads((model_dir / "task.json").read_text(encoding="utf-8"))
            images = [(model_dir / name).read_bytes() for name in task_json["image_files"]]
            predictions[task.task_id] = adapter.predict(images, task_json["question"])
        summary = score_predictions(tasks, predictions)
        print(
            json.dumps(
                {
                    "adapter": adapter.name,
                    "is_mock": adapter.is_mock,
                    "warning": "Development-only mock output; not benchmark evidence" if adapter.is_mock else None,
                    "summary": summary.as_dict(),
                },
                indent=2,
            )
        )


if __name__ == "__main__":
    main()
