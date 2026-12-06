"""Persistence for model-facing task inputs and private reference metadata."""

from __future__ import annotations

import json
from pathlib import Path

from relaytrace.factory import BenchmarkTask
from relaytrace.renderer import RenderOptions, render_png


def save_task_package(
    task: BenchmarkTask,
    output_dir: str | Path,
    *,
    layout: str = "ladder",
    scan_artifacts: bool = False,
) -> Path:
    """Write separated public inputs and private ground-truth material."""
    task_dir = Path(output_dir) / task.task_id
    model_dir = task_dir / "model_input"
    private_dir = task_dir / "private"
    model_dir.mkdir(parents=True, exist_ok=True)
    private_dir.mkdir(parents=True, exist_ok=True)

    images = [render_png(
        task.scenario,
        RenderOptions(layout=layout, scan_artifacts=scan_artifacts, seed=task.scenario.seed),
    )]
    filenames = ["image.png"]
    if task.paired_scenario is not None:
        images.append(
            render_png(
                task.paired_scenario,
                RenderOptions(
                    layout=layout,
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
        "solution_A": task.scenario.solution.as_reference(),
    }
    if task.paired_scenario is not None:
        private_spec["B"] = task.paired_scenario.circuit.model_dump(mode="json")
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
