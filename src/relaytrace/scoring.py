"""Deterministic answer and evidence scoring."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any

from relaytrace.factory import BenchmarkTask
from relaytrace.schema import Supply


def _parse_json_dict(text: str) -> dict[str, Any] | None:
    stripped = text.strip()
    if stripped.startswith("```"):
        stripped = re.sub(r"^```(?:json)?\s*|\s*```$", "", stripped, flags=re.IGNORECASE | re.DOTALL).strip()
    if stripped.startswith("{") and stripped.endswith("}"):
        try:
            parsed = json.loads(stripped)
            if isinstance(parsed, dict):
                return parsed
        except json.JSONDecodeError:
            return None
    match = re.search(r"\{[^{}]*\}", stripped, flags=re.DOTALL)
    if match:
        try:
            parsed = json.loads(match.group(0))
            if isinstance(parsed, dict):
                return parsed
        except json.JSONDecodeError:
            return None
    return None


def coerce_prediction(prediction: Any) -> dict[str, Any] | Any:
    """Extract structured fields when a model returns JSON inside text or answer."""
    if isinstance(prediction, dict):
        answer_val = prediction.get("answer")
        if isinstance(answer_val, str) and "{" in answer_val:
            parsed = _parse_json_dict(answer_val)
            if parsed is not None:
                merged = dict(prediction)
                for key in ("answer", "component_id", "fault", "active_path_components", "reasoning"):
                    if key in parsed:
                        merged[key] = parsed[key]
                return merged
        return prediction
    if isinstance(prediction, str) and "{" in prediction:
        parsed = _parse_json_dict(prediction)
        if parsed is not None:
            return parsed
    return prediction


def _extract_answer(prediction: Any) -> str:
    prediction = coerce_prediction(prediction)
    if isinstance(prediction, dict):
        for key in ("answer", "component_id", "fault"):
            if key in prediction and prediction[key] is not None:
                return str(prediction[key]).strip()
    return str(prediction).strip()


def _normalize(value: str) -> str:
    normalized = value.strip().casefold()
    normalized = re.sub(r"^[\s`*_]+|[\s`*_.,:;!?]+$", "", normalized)
    return normalized


def answer_is_correct(expected: dict[str, object], prediction: Any) -> bool:
    expected_value = str(expected.get("answer", expected.get("component_id", "")))
    raw_text = _extract_answer(prediction)
    actual = _normalize(raw_text)
    expected_normalized = _normalize(expected_value)

    if expected_normalized in ("yes", "no"):
        for pattern in (
            r"^(yes|no)(?:\b|,)",
            r"(?:final\s+)?answer\s*(?:is|:|-)\s*\**\s*(yes|no)\b",
            r"\b(yes|no)\s*$",
        ):
            match = re.search(pattern, actual)
            if match is not None:
                return match.group(1) == expected_normalized
        return False

    if expected_normalized in ("a", "b", "neither"):
        for pattern in (
            r"^(a|b|neither)\b",
            r"(?:final\s+)?answer\s*(?:is|:|-)\s*\**\s*(?:diagram\s+)?(a|b|neither)\b",
            r"(?:diagram\s+)?(a|b|neither)\s*$",
        ):
            match = re.search(pattern, actual)
            if match is not None:
                return match.group(1) == expected_normalized
        return False

    target_upper = expected_value.strip().upper()
    if actual.upper() == target_upper:
        return True
    explicit = re.search(
        r"(?:final\s+)?answer\s*(?:is|:|-)\s*\**\s*([A-Za-z][A-Za-z0-9_-]*)\b",
        raw_text,
        flags=re.IGNORECASE,
    )
    if explicit is not None:
        return explicit.group(1).upper() == target_upper
    return False


@dataclass(frozen=True)
class EvaluationSummary:
    answer_accuracy: float | None
    active_path_component_accuracy: float | None
    fault_localization_accuracy: float | None
    counterfactual_consistency: float | None
    evaluated_tasks: int
    layout_invariance: float | None = None

    def as_dict(self) -> dict[str, float | int | None]:
        return {
            "answer_accuracy": self.answer_accuracy,
            "active_path_component_accuracy": self.active_path_component_accuracy,
            "fault_localization_accuracy": self.fault_localization_accuracy,
            "counterfactual_consistency": self.counterfactual_consistency,
            "layout_invariance": self.layout_invariance,
            "evaluated_tasks": self.evaluated_tasks,
        }


def _ratio(correct: int, total: int) -> float | None:
    return correct / total if total else None


def score_predictions(
    tasks: list[BenchmarkTask],
    predictions: dict[str, Any],
    *,
    layout_variant_predictions: dict[str, Any] | None = None,
) -> EvaluationSummary:
    """Score only predictions provided by an adapter; missing outputs are excluded."""
    scored = [task for task in tasks if task.task_id in predictions]
    if not scored:
        return EvaluationSummary(None, None, None, None, 0, None)
    correct = sum(answer_is_correct(task.reference_answer, predictions[task.task_id]) for task in scored)

    path_correct = 0
    path_total = 0
    for task in scored:
        prediction = coerce_prediction(predictions[task.task_id])
        if not isinstance(prediction, dict) or "active_path_components" not in prediction:
            continue
        raw_components = prediction["active_path_components"]
        if not isinstance(raw_components, list):
            continue
        expected = set(task.scenario.solution.energized_components)
        actual = {str(item).strip() for item in raw_components}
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

    invariance_score: float | None = None
    if layout_variant_predictions:
        paired = [
            task
            for task in scored
            if task.task_id in layout_variant_predictions and task.paired_scenario is None
        ]
        if paired:
            consistent = sum(
                answer_is_correct(task.reference_answer, predictions[task.task_id])
                == answer_is_correct(task.reference_answer, layout_variant_predictions[task.task_id])
                and _extract_answer(predictions[task.task_id]).casefold()
                == _extract_answer(layout_variant_predictions[task.task_id]).casefold()
                for task in paired
            )
            invariance_score = _ratio(consistent, len(paired))

    return EvaluationSummary(
        answer_accuracy=_ratio(correct, len(scored)),
        active_path_component_accuracy=_ratio(path_correct, path_total),
        fault_localization_accuracy=_ratio(fault_correct, len(fault_tasks)),
        counterfactual_consistency=_ratio(
            counterfactual_correct, len(counterfactual_tasks)
        ),
        evaluated_tasks=len(scored),
        layout_invariance=invariance_score,
    )
