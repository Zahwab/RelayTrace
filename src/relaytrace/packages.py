"""Persistence and loading for model-facing task inputs and private metadata."""

from __future__ import annotations

import json
from pathlib import Path

from relaytrace.factory import BenchmarkTask, Scenario
from relaytrace.renderer import Layout, RenderOptions, SymbolStyle, render_png
from relaytrace.schema import Circuit
from relaytrace.solver import solve_circuit, validate_circuit


def save_task_package(
    task: BenchmarkTask,
    output_dir: str | Path,
    *,
    layout: Layout = "ladder",
    symbol_style: SymbolStyle = "iec",
    scan_artifacts: bool = False,
) -> Path:
    """Write separated public inputs and private ground-truth material."""
    task_dir = Path(output_dir) / task.task_id
    model_dir = task_dir / "model_input"
    private_dir = task_dir / "private"
    model_dir.mkdir(parents=True, exist_ok=True)
    private_dir.mkdir(parents=True, exist_ok=True)

    images = [
        render_png(
            task.scenario,
            RenderOptions(
                layout=layout,
                symbol_style=symbol_style,
                scan_artifacts=scan_artifacts,
                seed=task.scenario.seed,
            ),
        )
    ]
    filenames = ["image.png"]
    if task.paired_scenario is not None:
        images.append(
            render_png(
                task.paired_scenario,
                RenderOptions(
                    layout=layout,
                    symbol_style=symbol_style,
                    scan_artifacts=scan_artifacts,
                    seed=task.paired_scenario.seed,
                ),
            )
        )
        filenames = ["image_a.png", "image_b.png"]
    for filename, image in zip(filenames, images):
        (model_dir / filename).write_bytes(image)

    model_task = {
        "task_id": task.task_id,
        "question": task.question,
        "image_files": filenames,
    }
    (model_dir / "task.json").write_text(
        json.dumps(model_task, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )

    private_spec: dict[str, object] = {
        "A": task.scenario.circuit.model_dump(mode="json"),
        "branches_A": [list(b) for b in task.scenario.branches],
        "solution_A": task.scenario.solution.as_reference(),
    }
    if task.paired_scenario is not None:
        private_spec["B"] = task.paired_scenario.circuit.model_dump(mode="json")
        private_spec["branches_B"] = [list(b) for b in task.paired_scenario.branches]
        private_spec["solution_B"] = task.paired_scenario.solution.as_reference()
    (private_dir / "circuit_spec.json").write_text(
        json.dumps(private_spec, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    (private_dir / "answer.json").write_text(
        json.dumps(
            {"reference_answer": task.reference_answer, "family": task.family},
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )
    generation = {
        "seed": task.scenario.seed,
        "task_family": task.family,
        "archetype": task.scenario.archetype,
        "counterfactual_edit": task.counterfactual_edit,
        "layout": layout,
        "symbol_style": symbol_style,
        "scan_artifacts": scan_artifacts,
        "validation_report_A": task.scenario.validation_report,
        "validation_report_B": (
            task.paired_scenario.validation_report if task.paired_scenario else None
        ),
    }
    (private_dir / "generation.json").write_text(
        json.dumps(generation, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    (private_dir / "validation_report.json").write_text(
        json.dumps(
            {
                "A": task.scenario.validation_report,
                "B": task.paired_scenario.validation_report if task.paired_scenario else None,
            },
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )
    return task_dir


def load_task_packages(root_dir: str | Path) -> list[BenchmarkTask]:
    """Load saved task packages from disk, re-verifying schemas and solver solutions."""
    root = Path(root_dir)
    if not root.is_dir():
        return []
    tasks: list[BenchmarkTask] = []
    for task_dir in sorted(root.iterdir()):
        if not task_dir.is_dir():
            continue
        model_task_path = task_dir / "model_input" / "task.json"
        spec_path = task_dir / "private" / "circuit_spec.json"
        ans_path = task_dir / "private" / "answer.json"
        gen_path = task_dir / "private" / "generation.json"
        if not (model_task_path.is_file() and spec_path.is_file() and ans_path.is_file()):
            continue

        model_task = json.loads(model_task_path.read_text(encoding="utf-8"))
        spec = json.loads(spec_path.read_text(encoding="utf-8"))
        ans = json.loads(ans_path.read_text(encoding="utf-8"))
        gen = json.loads(gen_path.read_text(encoding="utf-8")) if gen_path.is_file() else {}

        circuit_a = Circuit.model_validate(spec["A"])
        branches_a = tuple(tuple(b) for b in spec.get("branches_A", ()))
        scen_a = Scenario(
            circuit=circuit_a,
            branches=branches_a,
            seed=int(gen.get("seed", 0)),
            solution=solve_circuit(circuit_a),
            validation_report=validate_circuit(circuit_a),
            archetype=gen.get("archetype", "relay_control"),
        )
        scen_b: Scenario | None = None
        if "B" in spec:
            circuit_b = Circuit.model_validate(spec["B"])
            branches_b = tuple(tuple(b) for b in spec.get("branches_B", ()))
            scen_b = Scenario(
                circuit=circuit_b,
                branches=branches_b,
                seed=int(gen.get("seed", 0)),
                solution=solve_circuit(circuit_b),
                validation_report=validate_circuit(circuit_b),
                archetype=gen.get("archetype", "relay_control"),
            )
        tasks.append(
            BenchmarkTask(
                task_id=str(model_task["task_id"]),
                family=ans["family"],
                question=str(model_task["question"]),
                reference_answer=dict(ans["reference_answer"]),
                scenario=scen_a,
                paired_scenario=scen_b,
                counterfactual_edit=gen.get("counterfactual_edit"),
            )
        )
    return tasks


def verify_task_package(task_dir: str | Path) -> dict[str, object]:
    """Audit a single saved task package for separation, PNG integrity, and solver consistency."""
    pkg = Path(task_dir)
    model_dir = pkg / "model_input"
    private_dir = pkg / "private"
    errors: list[str] = []

    if not (model_dir / "task.json").is_file():
        errors.append("Missing model_input/task.json")
        return {"task_id": pkg.name, "valid": False, "errors": errors}

    for path in model_dir.rglob("*"):
        if any(token in path.name.lower() for token in ("answer", "seed", "private", "spec")):
            errors.append(f"Suspicious filename in model_input: {path.name}")

    model_task = json.loads((model_dir / "task.json").read_text(encoding="utf-8"))
    if set(model_task) != {"task_id", "question", "image_files"}:
        errors.append(f"Unexpected keys in model_input/task.json: {sorted(model_task)}")

    for img_name in model_task.get("image_files", []):
        img_path = model_dir / img_name
        if not img_path.is_file():
            errors.append(f"Missing image file: {img_name}")
        elif not img_path.read_bytes().startswith(b"\x89PNG\r\n\x1a\n"):
            errors.append(f"Invalid PNG header: {img_name}")

    spec = json.loads((private_dir / "circuit_spec.json").read_text(encoding="utf-8"))
    circuit_a = Circuit.model_validate(spec["A"])
    solved_a = solve_circuit(circuit_a).as_reference()
    if solved_a != spec.get("solution_A"):
        errors.append("solution_A does not match deterministic solver output")
    if "B" in spec:
        circuit_b = Circuit.model_validate(spec["B"])
        solved_b = solve_circuit(circuit_b).as_reference()
        if solved_b != spec.get("solution_B"):
            errors.append("solution_B does not match deterministic solver output")

    return {"task_id": model_task.get("task_id", pkg.name), "valid": not errors, "errors": errors}
