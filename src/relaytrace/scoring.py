"""Deterministic answer and evidence scoring."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

from relaytrace.factory import BenchmarkTask
from relaytrace.schema import Supply


def _extract_answer(prediction: Any) -> str:
    if isinstance(prediction, dict):
        for key in ("answer", "component_id", "fault"):
            if key in prediction:
                return str(prediction[key]).strip()
    return str(prediction).strip()


def _normalize(value: str) -> str:
    normalized = value.strip().casefold()
    normalized = re.sub(r"^[\s`*_]+|[\s`*_.,:;!?]+$", "", normalized)
    return normalized


def answer_is_correct(expected: dict[str, object], prediction: Any) -> bool:
    expected_value = str(expected.get("answer", expected.get("component_id", "")))
    actual = _normalize(_extract_answer(prediction))
    expected_normalized = _normalize(expected_value)
    if expected_normalized in ("yes", "no"):
        match = re.match(r"^(yes|no)(?:\b|,)", actual)
        return match is not None and match.group(1) == expected_normalized
    if expected_normalized in ("a", "b", "neither"):
        token = re.match(r"^(a|b|neither)\b", actual)
        return token is not None and token.group(1) == expected_normalized
    return actual.upper() == expected_value.upper()


@dataclass(frozen=True)
class EvaluationSummary:
    answer_accuracy: float | None
    active_path_component_accuracy: float | None
    fault_localization_accuracy: float | None
    counterfactual_consistency: float | None
    evaluated_tasks: int

    def as_dict(self) -> dict[str, float | int | None]:
        return {
            "answer_accuracy": self.answer_accuracy,
            "active_path_component_accuracy": self.active_path_component_accuracy,
            "fault_localization_accuracy": self.fault_localization_accuracy,
            "counterfactual_consistency": self.counterfactual_consistency,
            "evaluated_tasks": self.evaluated_tasks,
        }


def _ratio(correct: int, total: int) -> float | None:
    return correct / total if total else None


def score_predictions(
    tasks: list[BenchmarkTask],
    predictions: dict[str, Any],
) -> EvaluationSummary:
    """Score only predictions provided by an adapter; missing outputs are excluded."""
    scored = [task for task in tasks if task.task_id in predictions]
    if not scored:
        return EvaluationSummary(None, None, None, None, 0)
    correct = sum(answer_is_correct(task.reference_answer, predictions[task.task_id]) for task in scored)

    path_correct = 0
    path_total = 0
    for task in scored:
        prediction = predictions[task.task_id]
        if not isinstance(prediction, dict) or "active_path_components" not in prediction:
            continue
        expected = set(task.scenario.solution.energized_components)
        actual = set(prediction["active_path_components"])
        universe = {
            component.id
            for component in task.scenario.circuit.components
            if len(component.terminals) == 2 and not isinstance(component, Supply)
        } | actual
        path_correct += sum((component_id in expected) == (component_id in actual) for component_id in universe)
        path_total += len(universe)

    fault_tasks = [task for task in scored if task.family == "fault_localization"]
    fault_correct = sum(
        answer_is_correct(task.reference_answer, predictions[task.task_id])
        for task in fault_tasks
    )
    counterfactual_tasks = [task for task in scored if task.family == "counterfactual"]
    counterfactual_correct = sum(
        answer_is_correct(task.reference_answer, predictions[task.task_id])
        for task in counterfactual_tasks
    )
    return EvaluationSummary(
        answer_accuracy=_ratio(correct, len(scored)),
        active_path_component_accuracy=_ratio(path_correct, path_total),
        fault_localization_accuracy=_ratio(fault_correct, len(fault_tasks)),
        counterfactual_consistency=_ratio(
            counterfactual_correct, len(counterfactual_tasks)
        ),
        evaluated_tasks=len(scored),
    )
