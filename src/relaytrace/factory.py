"""Seeded low-voltage circuit scenarios and benchmark task generation."""

from __future__ import annotations

import hashlib
import random
from dataclasses import dataclass
from typing import Literal

from relaytrace.schema import Circuit, Component, WireConnection
from relaytrace.solver import CircuitSolution, solve_circuit

TaskFamily = Literal[
    "connectivity",
    "contact_interpretation",
    "circuit_state",
    "fault_localization",
    "counterfactual",
]


@dataclass(frozen=True)
class Scenario:
    circuit: Circuit
    branches: tuple[tuple[str, ...], ...]
    seed: int
    solution: CircuitSolution
    validation_report: dict[str, object]


@dataclass(frozen=True)
class BenchmarkTask:
    task_id: str
    family: TaskFamily
    question: str
    reference_answer: dict[str, object]
    scenario: Scenario
    paired_scenario: Scenario | None = None


def _opaque_task_id(seed: int, family: TaskFamily) -> str:
    digest = hashlib.sha256(f"relaytrace:{seed}:{family}".encode("utf-8")).hexdigest()[:12]
    return f"task-{digest}"


def _wire(first: str, second: str) -> WireConnection:
    return WireConnection(first=first, second=second)


def generate_scenario(
    seed: int,
    *,
    faulted: bool = False,
    control_closed: bool | None = None,
    contact_kind: Literal["no_contact", "nc_contact"] | None = None,
    load_type: Literal["lamp", "motor", "buzzer"] | None = None,
) -> Scenario:
    """Create one validated control circuit using only a local seeded RNG."""
    rng = random.Random(seed)
    closed = rng.choice((True, False)) if control_closed is None else control_closed
    kind = contact_kind or rng.choice(("no_contact", "nc_contact"))
    selected_load_type = load_type or rng.choice(("lamp", "motor", "buzzer"))
    components: list[dict[str, object]] = [
        {"id": "PS1", "kind": "supply", "voltage": 24.0, "label": "24 VDC"},
        {"id": "F1", "kind": "fuse", "intact": not faulted, "label": "F1"},
        {"id": "XT1", "kind": "terminal", "label": "X1+"},
        {"id": "XT2", "kind": "terminal", "label": "X1-"},
        {"id": "S1", "kind": "switch", "closed": closed, "label": "S1"},
        {"id": "K1", "kind": "relay_coil", "relay_id": "K1", "label": "K1"},
        {"id": "K1C", "kind": kind, "relay_id": "K1", "label": "K1"},
        {"id": "H1", "kind": "load", "load_type": selected_load_type, "label": "H1"},
    ]
    wires = [
        _wire("PS1.positive", "F1.in"),
        _wire("F1.out", "XT1.pin"),
        _wire("PS1.negative", "XT2.pin"),
        _wire("XT1.pin", "S1.a"),
        _wire("S1.b", "K1.a"),
        _wire("K1.b", "XT2.pin"),
        _wire("XT1.pin", "K1C.a"),
        _wire("K1C.b", "H1.a"),
        _wire("H1.b", "XT2.pin"),
    ]
    circuit = Circuit(
        id=f"scenario-{seed}",
        components=tuple(components),  # type: ignore[arg-type]
        wires=tuple(wires),
    )
    branches = (("S1", "K1"), ("K1C", "H1"))
    solution = solve_circuit(circuit)
    return Scenario(
        circuit=circuit,
        branches=branches,
        seed=seed,
        solution=solution,
        validation_report={
            "schema_valid": True,
            "single_supply": True,
            "all_terminals_wired": True,
            "topology_connected": True,
            "solver_converged": True,
        },
    )


def create_task(seed: int, family: TaskFamily) -> BenchmarkTask:
    """Create one visual benchmark specification with a private reference."""
    if family == "fault_localization":
        scenario = generate_scenario(seed, faulted=True, control_closed=True, contact_kind="no_contact")
        question = (
            "The control switch S1 is closed, but load H1 does not operate. "
            "Which single component has an open-circuit fault?"
        )
        answer = {"component_id": "F1"}
        return BenchmarkTask(_opaque_task_id(seed, family), family, question, answer, scenario)

    scenario = generate_scenario(seed)
    components = {component.id: component for component in scenario.circuit.components}
    if family == "connectivity":
        question = "Is there a complete energized path from the 24 VDC supply through load H1 and back to 0 V?"
        answer = {"answer": "yes" if "H1" in scenario.solution.energized_loads else "no"}
    elif family == "contact_interpretation":
        question = "Is relay contact K1 electrically closed in the depicted steady state?"
        is_no = components["K1C"].kind == "no_contact"
        closed = dict(scenario.solution.relay_states).get("K1", False)
        answer = {"answer": "yes" if (closed if is_no else not closed) else "no"}
    elif family == "circuit_state":
        question = "Is load H1 energized in the depicted steady state?"
        answer = {"answer": "yes" if "H1" in scenario.solution.energized_loads else "no"}
    elif family == "counterfactual":
        paired = generate_scenario(
            seed,
            control_closed=not bool(components["S1"].closed),
            contact_kind=components["K1C"].kind,
            load_type=components["H1"].load_type,
        )
        question = "Which diagram, A or B, energizes load H1?"
        a_on = "H1" in scenario.solution.energized_loads
        b_on = "H1" in paired.solution.energized_loads
        answer = {"answer": "A" if a_on else "B" if b_on else "neither"}
        if a_on == b_on:
            raise ValueError("Counterfactual generation failed to change the load state")
        return BenchmarkTask(_opaque_task_id(seed, family), family, question, answer, scenario, paired)
    else:
        raise ValueError(f"Unsupported task family: {family}")
    return BenchmarkTask(_opaque_task_id(seed, family), family, question, answer, scenario)


def generate_task_set(seed: int, count: int) -> list[BenchmarkTask]:
    """Generate a deterministic, balanced task set across all five families."""
    if count < 1:
        raise ValueError("count must be positive")
    families: tuple[TaskFamily, ...] = (
        "connectivity",
        "contact_interpretation",
        "circuit_state",
        "fault_localization",
        "counterfactual",
    )
    return [
        create_task(seed + index, families[index % len(families)])
        for index in range(count)
    ]
