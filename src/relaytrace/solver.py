"""Deterministic graph-based reference solver; no learned components."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Iterable

from relaytrace.schema import (
    Circuit,
    Component,
    Fuse,
    Load,
    NormallyClosedContact,
    NormallyOpenContact,
    RelayCoil,
    Supply,
    Switch,
    Terminal,
)


@dataclass(frozen=True)
class FaultEffect:
    component_id: str
    fault: str
    disabled_loads: tuple[str, ...]


@dataclass(frozen=True)
class CircuitSolution:
    energized_components: tuple[str, ...]
    energized_loads: tuple[str, ...]
    active_paths: tuple[tuple[str, ...], ...]
    relay_states: tuple[tuple[str, bool], ...]
    fault_effects: tuple[FaultEffect, ...]

    def as_reference(self) -> dict[str, object]:
        return {
            "energized_components": list(self.energized_components),
            "energized_loads": list(self.energized_loads),
            "active_paths": [list(path) for path in self.active_paths],
            "relay_states": dict(self.relay_states),
            "fault_effects": [
                {
                    "component_id": effect.component_id,
                    "fault": effect.fault,
                    "disabled_loads": list(effect.disabled_loads),
                }
                for effect in self.fault_effects
            ],
        }


@dataclass(frozen=True)
class _Edge:
    first: str
    second: str
    component_id: str | None


def _terminal(component: Component, name: str) -> str:
    return f"{component.id}.{name}"


def _conducting(component: Component, relay_states: dict[str, bool]) -> bool:
    if isinstance(component, Fuse):
        return component.intact
    if isinstance(component, Switch):
        return component.closed
    if isinstance(component, NormallyOpenContact):
        return relay_states.get(component.relay_id, False)
    if isinstance(component, NormallyClosedContact):
        return not relay_states.get(component.relay_id, False)
    return True


def _build_edges(circuit: Circuit, relay_states: dict[str, bool]) -> list[_Edge]:
    edges = [_Edge(wire.first, wire.second, None) for wire in circuit.wires]
    for component in circuit.components:
        if (
            len(component.terminals) == 2
            and not isinstance(component, Supply)
            and _conducting(component, relay_states)
        ):
            edges.append(
                _Edge(
                    _terminal(component, component.terminals[0]),
                    _terminal(component, component.terminals[1]),
                    component.id,
                )
            )
    return edges


def _find_path(
    edges: Iterable[_Edge],
    start: str,
    target: str,
    excluded_component: str | None = None,
) -> list[_Edge] | None:
    adjacency: dict[str, list[tuple[str, _Edge]]] = {}
    for edge in edges:
        if excluded_component is not None and edge.component_id == excluded_component:
            continue
        adjacency.setdefault(edge.first, []).append((edge.second, edge))
        adjacency.setdefault(edge.second, []).append((edge.first, edge))
    for neighbors in adjacency.values():
        neighbors.sort(key=lambda item: (item[0], item[1].component_id or ""))

    queue = deque([start])
    previous: dict[str, tuple[str, _Edge] | None] = {start: None}
    while queue:
        node = queue.popleft()
        if node == target:
            break
        for neighbor, edge in adjacency.get(node, ()):
            if neighbor not in previous:
                previous[neighbor] = (node, edge)
                queue.append(neighbor)
    if target not in previous:
        return None

    path: list[_Edge] = []
    node = target
    while previous[node] is not None:
        parent, edge = previous[node]  # type: ignore[misc]
        path.append(edge)
        node = parent
    path.reverse()
    return path


def _active_component_ids(edges: list[_Edge], positive: str, negative: str) -> set[str]:
    if _find_path(edges, positive, negative) is None:
        return set()
    active: set[str] = set()
    for edge in edges:
        component_id = edge.component_id
        if component_id is None:
            continue
        # An edge belongs to an active source-return route if either orientation
        # can be completed without reusing that edge.
        if (
            _find_path(edges, positive, edge.first, component_id) is not None
            and _find_path(edges, edge.second, negative, component_id) is not None
        ) or (
            _find_path(edges, positive, edge.second, component_id) is not None
            and _find_path(edges, edge.first, negative, component_id) is not None
        ):
            active.add(component_id)
    return active


def _active_paths(
    edges: list[_Edge],
    positive: str,
    negative: str,
    components: list[Component],
    active: set[str],
) -> list[tuple[str, ...]]:
    paths: set[tuple[str, ...]] = set()
    for component in components:
        if component.id not in active or not isinstance(component, (Load, RelayCoil)):
            continue
        first = _terminal(component, component.terminals[0])
        second = _terminal(component, component.terminals[1])
        before = _find_path(edges, positive, first, component.id)
        after = _find_path(edges, second, negative, component.id)
        if before is None or after is None:
            before = _find_path(edges, positive, second, component.id)
            after = _find_path(edges, first, negative, component.id)
        if before is None or after is None:
            continue
        path_component_ids = tuple(
            item.component_id
            for item in [*before, _Edge(first, second, component.id), *after]
            if item.component_id is not None
        )
        if path_component_ids:
            paths.add(path_component_ids)
    return sorted(paths)


def _solve_base(
    circuit: Circuit,
    failed_component: str | None = None,
) -> tuple[set[str], dict[str, bool], list[tuple[str, ...]]]:
    relays = {
        component.relay_id: False
        for component in circuit.components
        if isinstance(component, RelayCoil)
    }
    if failed_component == circuit.supply.id:
        return set(), relays, []
    previous_states: tuple[tuple[str, bool], ...] | None = None
    seen: set[tuple[tuple[str, bool], ...]] = set()
    for _ in range(len(relays) + 2):
        edges = _build_edges(circuit, relays)
        if failed_component is not None:
            edges = [edge for edge in edges if edge.component_id != failed_component]
            failed = next(
                component
                for component in circuit.components
                if component.id == failed_component
            )
            if isinstance(failed, Terminal):
                terminal = _terminal(failed, failed.pin)
                edges = [
                    edge
                    for edge in edges
                    if edge.first != terminal and edge.second != terminal
                ]
        active = _active_component_ids(
            edges,
            _terminal(circuit.supply, circuit.supply.positive),
            _terminal(circuit.supply, circuit.supply.negative),
        )
        new_states = {
            component.relay_id: component.id in active
            for component in circuit.components
            if isinstance(component, RelayCoil)
        }
        state_key = tuple(sorted(new_states.items()))
        if state_key == previous_states:
            paths = _active_paths(
                edges,
                _terminal(circuit.supply, circuit.supply.positive),
                _terminal(circuit.supply, circuit.supply.negative),
                list(circuit.components),
                active,
            )
            return active, relays, paths
        if state_key in seen:
            raise ValueError("Relay logic oscillates; circuit state is ambiguous")
        seen.add(state_key)
        previous_states = state_key
        relays = new_states
    raise ValueError("Relay logic did not converge; circuit state is ambiguous")


def solve_circuit(circuit: Circuit) -> CircuitSolution:
    """Solve steady-state continuity, active paths, relay state, and open faults."""
    active, relay_states, paths = _solve_base(circuit)
    components = {component.id: component for component in circuit.components}
    loads = tuple(
        sorted(
            component_id
            for component_id in active
            if isinstance(components[component_id], Load)
        )
    )
    faults: list[FaultEffect] = []
    for component in circuit.components:
        fault_active, _, _ = _solve_base(circuit, failed_component=component.id)
        fault_loads = {
            component_id
            for component_id in fault_active
            if isinstance(components[component_id], Load)
        }
        disabled = tuple(sorted(set(loads) - fault_loads))
        faults.append(FaultEffect(component.id, "open", disabled))

    return CircuitSolution(
        energized_components=tuple(sorted(active)),
        energized_loads=loads,
        active_paths=tuple(paths),
        relay_states=tuple(sorted(relay_states.items())),
        fault_effects=tuple(faults),
    )

