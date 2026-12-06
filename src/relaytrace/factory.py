"""Seeded low-voltage circuit scenarios and benchmark task generation."""

from __future__ import annotations

import hashlib
import random
from dataclasses import dataclass
from typing import Literal

from relaytrace.renderer import Layout
from relaytrace.schema import Circuit, WireConnection
from relaytrace.solver import CircuitSolution, solve_circuit, validate_circuit

TaskFamily = Literal[
    "connectivity",
    "contact_interpretation",
    "circuit_state",
    "fault_localization",
    "counterfactual",
]

Archetype = Literal[
    "relay_control",
    "series_interlock",
    "parallel_override",
    "two_relay_cascade",
    "crossed_tap",
]

CounterfactualEdit = Literal[
    "switch_state",
    "contact_kind",
    "fuse_intact",
    "crossing_vs_junction",
]

_ARCHETYPES: tuple[Archetype, ...] = (
    "relay_control",
    "series_interlock",
    "parallel_override",
    "two_relay_cascade",
    "crossed_tap",
)

_CF_EDITS: tuple[CounterfactualEdit, ...] = (
    "switch_state",
    "contact_kind",
    "fuse_intact",
    "crossing_vs_junction",
)


@dataclass(frozen=True)
class Scenario:
    circuit: Circuit
    branches: tuple[tuple[str, ...], ...]
    seed: int
    solution: CircuitSolution
    validation_report: dict[str, bool]
    archetype: Archetype = "relay_control"


@dataclass(frozen=True)
class BenchmarkTask:
    task_id: str
    family: TaskFamily
    question: str
    reference_answer: dict[str, object]
    scenario: Scenario
    paired_scenario: Scenario | None = None
    counterfactual_edit: str | None = None
    layout_variant_pair: tuple[Layout, Layout] | None = None


def _opaque_task_id(seed: int, family: TaskFamily) -> str:
    digest = hashlib.sha256(f"relaytrace:v2:{seed}:{family}".encode("utf-8")).hexdigest()[:12]
    return f"task-{digest}"


def _wire(first: str, second: str) -> WireConnection:
    return WireConnection(first=first, second=second)


def _build_relay_control(
    rng: random.Random,
    seed: int,
    *,
    faulted: bool = False,
    control_closed: bool | None = None,
    contact_kind: Literal["no_contact", "nc_contact"] | None = None,
    load_type: Literal["lamp", "motor", "buzzer"] | None = None,
) -> tuple[Circuit, tuple[tuple[str, ...], ...]]:
    closed = rng.choice((True, False)) if control_closed is None else control_closed
    kind = contact_kind or rng.choice(("no_contact", "nc_contact"))
    selected_load = load_type or rng.choice(("lamp", "motor", "buzzer"))
    components: list[dict[str, object]] = [
        {"id": "PS1", "kind": "supply", "voltage": 24.0, "label": "24 VDC"},
        {"id": "F1", "kind": "fuse", "intact": not faulted, "label": "F1"},
        {"id": "XT1", "kind": "terminal", "label": "X1+"},
        {"id": "XT2", "kind": "terminal", "label": "X1-"},
        {"id": "S1", "kind": "switch", "closed": closed, "label": "S1"},
        {"id": "K1", "kind": "relay_coil", "relay_id": "K1", "label": "K1"},
        {"id": "K1C", "kind": kind, "relay_id": "K1", "label": "K1"},
        {"id": "H1", "kind": "load", "load_type": selected_load, "label": "H1"},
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
    circuit = Circuit(id=f"scenario-{seed}", components=tuple(components), wires=tuple(wires))  # type: ignore[arg-type]
    return circuit, (("S1", "K1"), ("K1C", "H1"))


def _build_series_interlock(
    rng: random.Random,
    seed: int,
    *,
    s1_closed: bool | None = None,
    s2_closed: bool | None = None,
    s3_closed: bool | None = None,
    contact_kind: Literal["no_contact", "nc_contact"] | None = None,
    fuse_intact: bool = True,
) -> tuple[Circuit, tuple[tuple[str, ...], ...]]:
    c1 = rng.choice((True, False)) if s1_closed is None else s1_closed
    c2 = rng.choice((True, False)) if s2_closed is None else s2_closed
    c3 = rng.choice((True, False)) if s3_closed is None else s3_closed
    kind = contact_kind or rng.choice(("no_contact", "nc_contact"))
    l1 = rng.choice(("lamp", "motor"))
    l2 = rng.choice(("lamp", "buzzer"))
    components: list[dict[str, object]] = [
        {"id": "PS1", "kind": "supply", "voltage": 24.0, "label": "24 VDC"},
        {"id": "F1", "kind": "fuse", "intact": fuse_intact, "label": "F1"},
        {"id": "XT1", "kind": "terminal", "label": "X1+"},
        {"id": "XT2", "kind": "terminal", "label": "X1-"},
        {"id": "S1", "kind": "switch", "closed": c1, "label": "S1"},
        {"id": "S2", "kind": "switch", "closed": c2, "label": "S2"},
        {"id": "K1", "kind": "relay_coil", "relay_id": "K1", "label": "K1"},
        {"id": "K1C", "kind": kind, "relay_id": "K1", "label": "K1"},
        {"id": "H1", "kind": "load", "load_type": l1, "label": "H1"},
        {"id": "S3", "kind": "switch", "closed": c3, "label": "S3"},
        {"id": "H2", "kind": "load", "load_type": l2, "label": "H2"},
    ]
    wires = [
        _wire("PS1.positive", "F1.in"),
        _wire("F1.out", "XT1.pin"),
        _wire("PS1.negative", "XT2.pin"),
        _wire("XT1.pin", "S1.a"),
        _wire("S1.b", "S2.a"),
        _wire("S2.b", "K1.a"),
        _wire("K1.b", "XT2.pin"),
        _wire("XT1.pin", "K1C.a"),
        _wire("K1C.b", "H1.a"),
        _wire("H1.b", "XT2.pin"),
        _wire("XT1.pin", "S3.a"),
        _wire("S3.b", "H2.a"),
        _wire("H2.b", "XT2.pin"),
    ]
    circuit = Circuit(id=f"scenario-{seed}", components=tuple(components), wires=tuple(wires))  # type: ignore[arg-type]
    return circuit, (("S1", "S2", "K1"), ("K1C", "H1"), ("S3", "H2"))


def _build_parallel_override(
    rng: random.Random,
    seed: int,
    *,
    s1_closed: bool | None = None,
    s2_closed: bool | None = None,
    contact1_kind: Literal["no_contact", "nc_contact"] | None = None,
    contact2_kind: Literal["no_contact", "nc_contact"] | None = None,
    f2_intact: bool = True,
) -> tuple[Circuit, tuple[tuple[str, ...], ...]]:
    c1 = rng.choice((True, False)) if s1_closed is None else s1_closed
    c2 = rng.choice((True, False)) if s2_closed is None else s2_closed
    k1 = contact1_kind or rng.choice(("no_contact", "nc_contact"))
    k2 = contact2_kind or rng.choice(("no_contact", "nc_contact"))
    components: list[dict[str, object]] = [
        {"id": "PS1", "kind": "supply", "voltage": 24.0, "label": "24 VDC"},
        {"id": "F1", "kind": "fuse", "intact": True, "label": "F1"},
        {"id": "XT1", "kind": "terminal", "label": "X1+"},
        {"id": "XT2", "kind": "terminal", "label": "X1-"},
        {"id": "S1", "kind": "switch", "closed": c1, "label": "S1"},
        {"id": "S2", "kind": "switch", "closed": c2, "label": "S2"},
        {"id": "K1", "kind": "relay_coil", "relay_id": "K1", "label": "K1"},
        {"id": "F2", "kind": "fuse", "intact": f2_intact, "label": "F2"},
        {"id": "K1C1", "kind": k1, "relay_id": "K1", "label": "K1-1"},
        {"id": "H1", "kind": "load", "load_type": "motor", "label": "H1"},
        {"id": "K1C2", "kind": k2, "relay_id": "K1", "label": "K1-2"},
        {"id": "H2", "kind": "load", "load_type": "lamp", "label": "H2"},
    ]
    wires = [
        _wire("PS1.positive", "F1.in"),
        _wire("F1.out", "XT1.pin"),
        _wire("PS1.negative", "XT2.pin"),
        _wire("XT1.pin", "S1.a"),
        _wire("XT1.pin", "S2.a"),
        _wire("S1.b", "S2.b"),
        _wire("S1.b", "K1.a"),
        _wire("K1.b", "XT2.pin"),
        _wire("XT1.pin", "F2.in"),
        _wire("F2.out", "K1C1.a"),
        _wire("K1C1.b", "H1.a"),
        _wire("H1.b", "XT2.pin"),
        _wire("XT1.pin", "K1C2.a"),
        _wire("K1C2.b", "H2.a"),
        _wire("H2.b", "XT2.pin"),
    ]
    circuit = Circuit(id=f"scenario-{seed}", components=tuple(components), wires=tuple(wires))  # type: ignore[arg-type]
    return circuit, (("S1", "S2", "K1"), ("F2", "K1C1", "H1"), ("K1C2", "H2"))


def _build_two_relay_cascade(
    rng: random.Random,
    seed: int,
    *,
    s1_closed: bool | None = None,
    k1_kind: Literal["no_contact", "nc_contact"] | None = None,
    k2_kind: Literal["no_contact", "nc_contact"] | None = None,
    f1_intact: bool = True,
) -> tuple[Circuit, tuple[tuple[str, ...], ...]]:
    closed = rng.choice((True, False)) if s1_closed is None else s1_closed
    c1 = k1_kind or rng.choice(("no_contact", "nc_contact"))
    c2 = k2_kind or rng.choice(("no_contact", "nc_contact"))
    load_t = rng.choice(("lamp", "motor", "buzzer"))
    components: list[dict[str, object]] = [
        {"id": "PS1", "kind": "supply", "voltage": 24.0, "label": "24 VDC"},
        {"id": "F1", "kind": "fuse", "intact": f1_intact, "label": "F1"},
        {"id": "XT1", "kind": "terminal", "label": "X1+"},
        {"id": "XT2", "kind": "terminal", "label": "X1-"},
        {"id": "S1", "kind": "switch", "closed": closed, "label": "S1"},
        {"id": "K1", "kind": "relay_coil", "relay_id": "K1", "label": "K1"},
        {"id": "K1C", "kind": c1, "relay_id": "K1", "label": "K1"},
        {"id": "K2", "kind": "relay_coil", "relay_id": "K2", "label": "K2"},
        {"id": "K2C", "kind": c2, "relay_id": "K2", "label": "K2"},
        {"id": "H1", "kind": "load", "load_type": load_t, "label": "H1"},
    ]
    wires = [
        _wire("PS1.positive", "F1.in"),
        _wire("F1.out", "XT1.pin"),
        _wire("PS1.negative", "XT2.pin"),
        _wire("XT1.pin", "S1.a"),
        _wire("S1.b", "K1.a"),
        _wire("K1.b", "XT2.pin"),
        _wire("XT1.pin", "K1C.a"),
        _wire("K1C.b", "K2.a"),
        _wire("K2.b", "XT2.pin"),
        _wire("XT1.pin", "K2C.a"),
        _wire("K2C.b", "H1.a"),
        _wire("H1.b", "XT2.pin"),
    ]
    circuit = Circuit(id=f"scenario-{seed}", components=tuple(components), wires=tuple(wires))  # type: ignore[arg-type]
    return circuit, (("S1", "K1"), ("K1C", "K2"), ("K2C", "H1"))


def _build_crossed_tap(
    rng: random.Random,
    seed: int,
    *,
    s1_closed: bool | None = None,
    s2_closed: bool | None = None,
    joined: bool | None = None,
) -> tuple[Circuit, tuple[tuple[str, ...], ...]]:
    """3-rung circuit where Rung 3 taps Rung 1 across Rung 2 (crossing arc vs junction dot)."""
    c1 = rng.choice((True, False)) if s1_closed is None else s1_closed
    c2 = rng.choice((True, False)) if s2_closed is None else s2_closed
    is_joined = rng.choice((True, False)) if joined is None else joined
    components: list[dict[str, object]] = [
        {"id": "PS1", "kind": "supply", "voltage": 24.0, "label": "24 VDC"},
        {"id": "F1", "kind": "fuse", "intact": True, "label": "F1"},
        {"id": "XT1", "kind": "terminal", "label": "X1+"},
        {"id": "XT2", "kind": "terminal", "label": "X1-"},
        {"id": "S1", "kind": "switch", "closed": c1, "label": "S1"},
        {"id": "K1", "kind": "relay_coil", "relay_id": "K1", "label": "K1"},
        {"id": "S2", "kind": "switch", "closed": c2, "label": "S2"},
        {"id": "H1", "kind": "load", "load_type": "lamp", "label": "H1"},
        {"id": "H2", "kind": "load", "load_type": "buzzer", "label": "H2"},
    ]
    wires = [
        _wire("PS1.positive", "F1.in"),
        _wire("F1.out", "XT1.pin"),
        _wire("PS1.negative", "XT2.pin"),
        _wire("XT1.pin", "S1.a"),
        _wire("S1.b", "K1.a"),
        _wire("K1.b", "XT2.pin"),
        _wire("XT1.pin", "S2.a"),
        _wire("S2.b", "H1.a"),
        _wire("H1.b", "XT2.pin"),
        # Vertical tap from mid-point of Rung 1 down to Rung 3 across Rung 2
        _wire("S1.b", "H2.a"),
        _wire("H2.b", "XT2.pin"),
    ]
    if is_joined:
        wires.append(_wire("S1.b", "S2.b"))
    circuit = Circuit(id=f"scenario-{seed}", components=tuple(components), wires=tuple(wires))  # type: ignore[arg-type]
    return circuit, (("S1", "K1"), ("S2", "H1"), ("H2",))


def _build_subbus_fault_circuit(
    seed: int,
    *,
    variant: Literal["subfuse", "relay_common"] = "subfuse",
) -> tuple[Circuit, tuple[tuple[str, ...], ...], str]:
    """Build a multi-load circuit where a single internal open fault is uniquely identifiable."""
    if variant == "subfuse":
        # PS1 -> XT1 -> [R1: H3 (power indicator)], [R2: F2 -> H1], [R3: F2 -> H2]
        # Wait: F2 sits on a sub-rail feeding both H1 and H2 while H3 stays on main rail!
        components: list[dict[str, object]] = [
            {"id": "PS1", "kind": "supply", "voltage": 24.0, "label": "24 VDC"},
            {"id": "F1", "kind": "fuse", "intact": True, "label": "F1"},
            {"id": "XT1", "kind": "terminal", "label": "X1+"},
            {"id": "XT2", "kind": "terminal", "label": "X1-"},
            {"id": "S1", "kind": "switch", "closed": True, "label": "S1"},
            {"id": "H3", "kind": "load", "load_type": "lamp", "label": "H3"},
            {"id": "F2", "kind": "fuse", "intact": True, "label": "F2"},
            {"id": "H1", "kind": "load", "load_type": "motor", "label": "H1"},
            {"id": "H2", "kind": "load", "load_type": "buzzer", "label": "H2"},
        ]
        wires = [
            _wire("PS1.positive", "F1.in"),
            _wire("F1.out", "XT1.pin"),
            _wire("PS1.negative", "XT2.pin"),
            _wire("XT1.pin", "S1.a"),
            _wire("S1.b", "H3.a"),
            _wire("H3.b", "XT2.pin"),
            _wire("XT1.pin", "F2.in"),
            _wire("F2.out", "H1.a"),
            _wire("H1.b", "XT2.pin"),
            _wire("F2.out", "H2.a"),
            _wire("H2.b", "XT2.pin"),
        ]
        circuit = Circuit(id=f"scenario-{seed}", components=tuple(components), wires=tuple(wires))  # type: ignore[arg-type]
        return circuit, (("S1", "H3"), ("F2", "H1"), ("H2",)), "F2"

    # Relay-common variant: R1: S1 -> H3 (power indicator), R2: K1 across bus, R3: K1C1 -> H1, R4: K1C2 -> H2
    # Wait: K1 is directly across XT1/XT2, so K1 is the ONLY component whose open fault turns off H1 & H2 while H3 stays ON!
    components = [
        {"id": "PS1", "kind": "supply", "voltage": 24.0, "label": "24 VDC"},
        {"id": "F1", "kind": "fuse", "intact": True, "label": "F1"},
        {"id": "XT1", "kind": "terminal", "label": "X1+"},
        {"id": "XT2", "kind": "terminal", "label": "X1-"},
        {"id": "H3", "kind": "load", "load_type": "lamp", "label": "H3"},
        {"id": "K1", "kind": "relay_coil", "relay_id": "K1", "label": "K1"},
        {"id": "K1C1", "kind": "no_contact", "relay_id": "K1", "label": "K1-1"},
        {"id": "H1", "kind": "load", "load_type": "motor", "label": "H1"},
        {"id": "K1C2", "kind": "no_contact", "relay_id": "K1", "label": "K1-2"},
        {"id": "H2", "kind": "load", "load_type": "buzzer", "label": "H2"},
    ]
    wires = [
        _wire("PS1.positive", "F1.in"),
        _wire("F1.out", "XT1.pin"),
        _wire("PS1.negative", "XT2.pin"),
        _wire("XT1.pin", "H3.a"),
        _wire("H3.b", "XT2.pin"),
        _wire("XT1.pin", "K1.a"),
        _wire("K1.b", "XT2.pin"),
        _wire("XT1.pin", "K1C1.a"),
        _wire("K1C1.b", "H1.a"),
        _wire("H1.b", "XT2.pin"),
        _wire("XT1.pin", "K1C2.a"),
        _wire("K1C2.b", "H2.a"),
        _wire("H2.b", "XT2.pin"),
    ]
    circuit = Circuit(id=f"scenario-{seed}", components=tuple(components), wires=tuple(wires))  # type: ignore[arg-type]
    return circuit, (("H3",), ("K1",), ("K1C1", "H1"), ("K1C2", "H2")), "K1"


def generate_scenario(
    seed: int,
    *,
    faulted: bool = False,
    control_closed: bool | None = None,
    contact_kind: Literal["no_contact", "nc_contact"] | None = None,
    load_type: Literal["lamp", "motor", "buzzer"] | None = None,
    archetype: Archetype | None = None,
) -> Scenario:
    """Create one validated control circuit using only a local seeded RNG."""
    rng = random.Random(seed)
    if (
        archetype is None
        and (faulted or control_closed is not None or contact_kind is not None or load_type is not None)
    ):
        selected_archetype: Archetype = "relay_control"
    else:
        selected_archetype = archetype or rng.choice(_ARCHETYPES)

    if selected_archetype == "relay_control":
        circuit, branches = _build_relay_control(
            rng,
            seed,
            faulted=faulted,
            control_closed=control_closed,
            contact_kind=contact_kind,
            load_type=load_type,
        )
    elif selected_archetype == "series_interlock":
        circuit, branches = _build_series_interlock(rng, seed)
    elif selected_archetype == "parallel_override":
        circuit, branches = _build_parallel_override(rng, seed)
    elif selected_archetype == "two_relay_cascade":
        circuit, branches = _build_two_relay_cascade(rng, seed)
    elif selected_archetype == "crossed_tap":
        circuit, branches = _build_crossed_tap(rng, seed)
    else:
        raise ValueError(f"Unknown archetype: {selected_archetype}")

    report = validate_circuit(circuit)
    if not report["solver_converged"]:
        raise ValueError(f"Generated circuit {circuit.id} failed validation: {report}")
    solution = solve_circuit(circuit)
    return Scenario(
        circuit=circuit,
        branches=branches,
        seed=seed,
        solution=solution,
        validation_report=report,
        archetype=selected_archetype,
    )


def _create_counterfactual_pair(seed: int) -> tuple[Scenario, Scenario, str, CounterfactualEdit]:
    """Create paired circuits A and B differing by one electrically meaningful edit."""
    rng = random.Random(seed)
    edit_kind = _CF_EDITS[seed % len(_CF_EDITS)]

    if edit_kind == "switch_state":
        arch = rng.choice(("relay_control", "series_interlock", "two_relay_cascade"))
        if arch == "series_interlock":
            s1 = rng.choice((True, False))
            k = rng.choice(("no_contact", "nc_contact"))
            c_a, b_a = _build_series_interlock(rng, seed, s1_closed=s1, s2_closed=True, s3_closed=False, contact_kind=k)
            c_b, b_b = _build_series_interlock(random.Random(seed), seed, s1_closed=not s1, s2_closed=True, s3_closed=False, contact_kind=k)
            target_load = "H1"
        elif arch == "two_relay_cascade":
            s1 = rng.choice((True, False))
            c1 = rng.choice(("no_contact", "nc_contact"))
            c2 = rng.choice(("no_contact", "nc_contact"))
            c_a, b_a = _build_two_relay_cascade(rng, seed, s1_closed=s1, k1_kind=c1, k2_kind=c2)
            c_b, b_b = _build_two_relay_cascade(random.Random(seed), seed, s1_closed=not s1, k1_kind=c1, k2_kind=c2)
            target_load = "H1"
        else:
            s1 = rng.choice((True, False))
            k = rng.choice(("no_contact", "nc_contact"))
            lt = rng.choice(("lamp", "motor", "buzzer"))
            c_a, b_a = _build_relay_control(rng, seed, control_closed=s1, contact_kind=k, load_type=lt)
            c_b, b_b = _build_relay_control(random.Random(seed), seed, control_closed=not s1, contact_kind=k, load_type=lt)
            target_load = "H1"

    elif edit_kind == "contact_kind":
        closed = rng.choice((True, False))
        lt = rng.choice(("lamp", "motor", "buzzer"))
        kind_a: Literal["no_contact", "nc_contact"] = rng.choice(("no_contact", "nc_contact"))
        kind_b: Literal["no_contact", "nc_contact"] = "nc_contact" if kind_a == "no_contact" else "no_contact"
        c_a, b_a = _build_relay_control(rng, seed, control_closed=closed, contact_kind=kind_a, load_type=lt)
        c_b, b_b = _build_relay_control(random.Random(seed), seed, control_closed=closed, contact_kind=kind_b, load_type=lt)
        target_load = "H1"

    elif edit_kind == "fuse_intact":
        intact_a = rng.choice((True, False))
        c_a, b_a = _build_parallel_override(
            rng, seed, s1_closed=True, s2_closed=False, contact1_kind="no_contact", contact2_kind="no_contact", f2_intact=intact_a
        )
        c_b, b_b = _build_parallel_override(
            random.Random(seed), seed, s1_closed=True, s2_closed=False, contact1_kind="no_contact", contact2_kind="no_contact", f2_intact=not intact_a
        )
        target_load = "H1"

    else:  # crossing_vs_junction
        joined_a = rng.choice((True, False))
        c_a, b_a = _build_crossed_tap(rng, seed, s1_closed=True, s2_closed=False, joined=joined_a)
        c_b, b_b = _build_crossed_tap(random.Random(seed), seed, s1_closed=True, s2_closed=False, joined=not joined_a)
        target_load = "H1"

    sol_a = solve_circuit(c_a)
    sol_b = solve_circuit(c_b)
    rep_a = validate_circuit(c_a)
    rep_b = validate_circuit(c_b)
    arch_name: Archetype = "crossed_tap" if edit_kind == "crossing_vs_junction" else (
        "parallel_override" if edit_kind == "fuse_intact" else "relay_control"
    )
    scen_a = Scenario(c_a, b_a, seed, sol_a, rep_a, arch_name)
    scen_b = Scenario(c_b, b_b, seed, sol_b, rep_b, arch_name)
    return scen_a, scen_b, target_load, edit_kind


def create_task(seed: int, family: TaskFamily) -> BenchmarkTask:
    """Create one visual benchmark specification with a private reference."""
    rng = random.Random(seed)
    layouts: tuple[Layout, ...] = ("ladder", "ladder_reversed", "horizontal_bus")

    if family == "fault_localization":
        # Alternate between logical symptom-based fault localization (no visual fuse break)
        # and visual multi-fuse fault localization.
        if seed % 2 == 0:
            variant: Literal["subfuse", "relay_common"] = "subfuse" if (seed // 2) % 2 == 0 else "relay_common"
            circuit, branches, target_fault = _build_subbus_fault_circuit(seed, variant=variant)
            report = validate_circuit(circuit)
            solution = solve_circuit(circuit)
            scenario = Scenario(circuit, branches, seed, solution, report, "parallel_override")
            # Verify via solver fault_effects that target_fault uniquely disables ("H1", "H2")
            matching = [
                eff.component_id
                for eff in solution.fault_effects
                if eff.disabled_loads == ("H1", "H2")
            ]
            if matching != [target_fault]:
                raise ValueError(f"Expected unique fault {target_fault}, got {matching}")
            question = (
                "All switches shown closed are actuated and all fuses appear intact. "
                "Indicator lamp H3 operates normally, while loads H1 and H2 both fail to operate. "
                "Which single component has an internal open-circuit fault?"
            )
            answer = {"component_id": target_fault}
            return BenchmarkTask(_opaque_task_id(seed, family), family, question, answer, scenario)

        # Visual multi-fuse fault: either F1 (all loads off) or F2 (only H1 off while H2 on)
        blow_f2 = rng.choice((True, False))
        c_fault, b_fault = _build_parallel_override(
            rng,
            seed,
            s1_closed=True,
            s2_closed=False,
            contact1_kind="no_contact",
            contact2_kind="no_contact",
            f2_intact=not blow_f2,
        )
        if not blow_f2:
            # Blow F1 instead
            comps = list(c_fault.model_dump(mode="json")["components"])
            for comp in comps:
                if comp["id"] == "F1":
                    comp["intact"] = False
            c_fault = Circuit.model_validate(
                {"id": c_fault.id, "components": comps, "wires": c_fault.model_dump(mode="json")["wires"]}
            )
            target_fault = "F1"
            question = (
                "Switch S1 is closed, but neither load H1 nor load H2 operates. "
                "Which single component has an open-circuit fault?"
            )
        else:
            target_fault = "F2"
            question = (
                "Switch S1 is closed and load H2 operates normally, but load H1 does not operate. "
                "Which single component has an open-circuit fault?"
            )
        report = validate_circuit(c_fault)
        solution = solve_circuit(c_fault)
        scenario = Scenario(c_fault, b_fault, seed, solution, report, "parallel_override")
        return BenchmarkTask(
            _opaque_task_id(seed, family),
            family,
            question,
            {"component_id": target_fault},
            scenario,
        )

    if family == "counterfactual":
        scen_a, scen_b, target_load, edit_kind = _create_counterfactual_pair(seed)
        a_on = target_load in scen_a.solution.energized_loads
        b_on = target_load in scen_b.solution.energized_loads
        if a_on == b_on:
            raise ValueError("Counterfactual generation failed to change the load state")
        question = f"Which diagram, A or B, energizes load {target_load}?"
        answer = {"answer": "A" if a_on else "B"}
        return BenchmarkTask(
            _opaque_task_id(seed, family),
            family,
            question,
            answer,
            scen_a,
            paired_scenario=scen_b,
            counterfactual_edit=edit_kind,
        )

    # Connectivity, Contact Interpretation, Circuit State across diverse archetypes
    scenario = generate_scenario(seed)
    components = {c.id: c for c in scenario.circuit.components}
    loads = sorted(c.id for c in scenario.circuit.components if c.kind == "load")
    target_load = rng.choice(loads)

    if family == "connectivity":
        question = (
            f"Is there a complete energized path from the 24 VDC supply through load {target_load} and back to 0 V?"
        )
        answer = {"answer": "yes" if target_load in scenario.solution.energized_loads else "no"}
    elif family == "contact_interpretation":
        contacts = [c for c in scenario.circuit.components if c.kind in ("no_contact", "nc_contact")]
        if not contacts:
            # Fallback to relay_control if crossed_tap has no contact
            scenario = generate_scenario(seed, archetype="relay_control")
            contacts = [c for c in scenario.circuit.components if c.kind in ("no_contact", "nc_contact")]
        target_contact = rng.choice(contacts)
        is_no = target_contact.kind == "no_contact"
        relay_on = dict(scenario.solution.relay_states).get(target_contact.relay_id, False)
        electrically_closed = relay_on if is_no else not relay_on
        contact_label = target_contact.label or target_contact.id
        question = f"Is relay contact {contact_label} electrically closed in the depicted steady state?"
        answer = {"answer": "yes" if electrically_closed else "no"}
    elif family == "circuit_state":
        question = f"Is load {target_load} energized in the depicted steady state?"
        answer = {"answer": "yes" if target_load in scenario.solution.energized_loads else "no"}
    else:
        raise ValueError(f"Unsupported task family: {family}")

    layout_pair = (layouts[seed % len(layouts)], layouts[(seed + 1) % len(layouts)])
    return BenchmarkTask(
        _opaque_task_id(seed, family),
        family,
        question,
        answer,
        scenario,
        layout_variant_pair=layout_pair,
    )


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
