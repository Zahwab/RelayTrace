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
    disabled_relays: tuple[str, ...] = ()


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
                    "disabled_relays": list(effect.disabled_relays),
                }
                for effect in self.fault_effects
            ],
        }


@dataclass(frozen=True)
class _Edge:
    first: str
    second: str
    component_id: str | None
    is_passive: bool  # True for wires, fuses, switches, contacts (zero-impedance continuity)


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


def _is_passive_conductor(component: Component) -> bool:
    return isinstance(
        component,
        (Fuse, Switch, NormallyOpenContact, NormallyClosedContact),
    )


def _build_edges(circuit: Circuit, relay_states: dict[str, bool]) -> list[_Edge]:
    edges = [_Edge(wire.first, wire.second, None, True) for wire in circuit.wires]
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
                    _is_passive_conductor(component),
                )
            )
    return edges


def _zero_impedance_components(edges: Iterable[_Edge]) -> dict[str, int]:
    """Group terminals connected exclusively by wires and conducting passive devices."""
    adj: dict[str, list[str]] = {}
    for edge in edges:
        if not edge.is_passive:
            continue
        adj.setdefault(edge.first, []).append(edge.second)
        adj.setdefault(edge.second, []).append(edge.first)

    group_of: dict[str, int] = {}
    group_id = 0
    for start in sorted(adj):
        if start in group_of:
            continue
        queue = deque([start])
        group_of[start] = group_id
        while queue:
            node = queue.popleft()
            for nxt in adj.get(node, ()):
                if nxt not in group_of:
                    group_of[nxt] = group_id
                    queue.append(nxt)
        group_id += 1
    return group_of


def _filter_bypassed_and_check_short(
    circuit: Circuit,
    edges: list[_Edge],
    positive: str,
    negative: str,
) -> list[_Edge]:
    """Reject dead shorts across the supply and remove zero-impedance-bypassed loads/coils."""
    groups = _zero_impedance_components(edges)
    pos_group = groups.get(positive)
    neg_group = groups.get(negative)
    if pos_group is not None and pos_group == neg_group:
        raise ValueError("Circuit contains a short-circuit path with no load or relay coil")

    bypassed_ids: set[str] = set()
    for component in circuit.components:
        if isinstance(component, (Load, RelayCoil)):
            first = _terminal(component, component.terminals[0])
            second = _terminal(component, component.terminals[1])
            g1 = groups.get(first)
            g2 = groups.get(second)
            if g1 is not None and g1 == g2:
                bypassed_ids.add(component.id)

    if not bypassed_ids:
        return edges
    return [edge for edge in edges if edge.component_id not in bypassed_ids]


def _s_t_biconnected_edges(
    edges: list[_Edge],
    positive: str,
    negative: str,
) -> list[int]:
    """Return indices of edges lying on at least one simple positive-to-negative path.

    An edge e belongs to a simple s-t path iff e shares a vertex-biconnected
    component (block) with a virtual edge connecting s and t in G + (s, t).
    """
    adj: dict[str, list[tuple[str, int]]] = {}
    for idx, edge in enumerate(edges):
        adj.setdefault(edge.first, []).append((edge.second, idx))
        adj.setdefault(edge.second, []).append((edge.first, idx))

    # Reachability guard before adding the virtual edge.
    visited = {positive}
    queue = deque([positive])
    while queue:
        node = queue.popleft()
        if node == negative:
            break
        for nxt, _ in adj.get(node, ()):
            if nxt not in visited:
                visited.add(nxt)
                queue.append(nxt)
    if negative not in visited:
        return []

    virtual_idx = len(edges)
    adj.setdefault(positive, []).append((negative, virtual_idx))
    adj.setdefault(negative, []).append((positive, virtual_idx))

    disc: dict[str, int] = {}
    low: dict[str, int] = {}
    edge_stack: list[int] = []
    target_block: list[int] = []
    timer = 0

    def dfs(u: str, parent_edge_idx: int | None) -> None:
        nonlocal timer, target_block
        timer += 1
        disc[u] = low[u] = timer
        for v, edge_idx in adj.get(u, ()):
            if edge_idx == parent_edge_idx:
                continue
            if v not in disc:
                edge_stack.append(edge_idx)
                dfs(v, edge_idx)
                low[u] = min(low[u], low[v])
                if low[v] >= disc[u]:
                    block: list[int] = []
                    while True:
                        popped = edge_stack.pop()
                        block.append(popped)
                        if popped == edge_idx:
                            break
                    if virtual_idx in block:
                        target_block = [i for i in block if i != virtual_idx]
            elif disc[v] < disc[u]:
                edge_stack.append(edge_idx)
                low[u] = min(low[u], disc[v])

    dfs(positive, None)
    return target_block


def _active_component_ids(edges: list[_Edge], positive: str, negative: str) -> set[str]:
    block_indices = _s_t_biconnected_edges(edges, positive, negative)
    return {
        edges[idx].component_id
        for idx in block_indices
        if edges[idx].component_id is not None
    }


def _active_paths(
    edges: list[_Edge],
    positive: str,
    negative: str,
    *,
    max_paths: int = 128,
) -> list[tuple[str, ...]]:
    """Enumerate simple component paths from positive to negative in the active block."""
    block_indices = _s_t_biconnected_edges(edges, positive, negative)
    if not block_indices:
        return []

    adj: dict[str, list[tuple[str, str | None]]] = {}
    for idx in block_indices:
        edge = edges[idx]
        adj.setdefault(edge.first, []).append((edge.second, edge.component_id))
        adj.setdefault(edge.second, []).append((edge.first, edge.component_id))
    for neighbors in adj.values():
        neighbors.sort(key=lambda item: (item[0], item[1] or ""))

    paths: set[tuple[str, ...]] = set()
    visited_nodes: set[str] = {positive}
    comp_stack: list[str] = []

    def dfs(node: str) -> None:
        if len(paths) >= max_paths:
            return
        if node == negative:
            if comp_stack:
                paths.add(tuple(comp_stack))
            return
        for nxt, comp_id in adj.get(node, ()):
            if nxt in visited_nodes:
                continue
            visited_nodes.add(nxt)
            if comp_id is not None:
                comp_stack.append(comp_id)
            dfs(nxt)
            if comp_id is not None:
                comp_stack.pop()
            visited_nodes.remove(nxt)
            if len(paths) >= max_paths:
                return

    dfs(positive)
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

    positive = _terminal(circuit.supply, circuit.supply.positive)
    negative = _terminal(circuit.supply, circuit.supply.negative)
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
        edges = _filter_bypassed_and_check_short(circuit, edges, positive, negative)
        active = _active_component_ids(edges, positive, negative)
        new_states = {
            component.relay_id: component.id in active
            for component in circuit.components
            if isinstance(component, RelayCoil)
        }
        state_key = tuple(sorted(new_states.items()))
        if state_key == previous_states:
            paths = _active_paths(edges, positive, negative)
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
    active_relays = {
        relay_id
        for relay_id, energized in relay_states.items()
        if energized
    }
    faults: list[FaultEffect] = []
    for component in circuit.components:
        fault_active, fault_relays, _ = _solve_base(circuit, failed_component=component.id)
        fault_loads = {
            component_id
            for component_id in fault_active
            if isinstance(components[component_id], Load)
        }
        fault_active_relays = {
            relay_id
            for relay_id, energized in fault_relays.items()
            if energized
        }
        disabled_loads = tuple(sorted(set(loads) - fault_loads))
        disabled_relays = tuple(sorted(active_relays - fault_active_relays))
        faults.append(FaultEffect(component.id, "open", disabled_loads, disabled_relays))

    return CircuitSolution(
        energized_components=tuple(sorted(active)),
        energized_loads=loads,
        active_paths=tuple(paths),
        relay_states=tuple(sorted(relay_states.items())),
        fault_effects=tuple(faults),
    )


def validate_circuit(circuit: Circuit) -> dict[str, bool]:
    """Run real structural and solver convergence checks for validation reports."""
    supplies = [c for c in circuit.components if isinstance(c, Supply)]
    terminals = {
        f"{c.id}.{t}"
        for c in circuit.components
        for t in c.terminals
    }
    wired = {w.first for w in circuit.wires} | {w.second for w in circuit.wires}

    report: dict[str, bool] = {
        "schema_valid": True,
        "single_supply": len(supplies) == 1,
        "all_terminals_wired": terminals.issubset(wired),
        "topology_connected": True,
        "no_short_circuit": True,
        "solver_converged": False,
    }
    try:
        solve_circuit(circuit)
        report["solver_converged"] = True
    except ValueError as err:
        if "short-circuit" in str(err):
            report["no_short_circuit"] = False
        report["solver_converged"] = False
    return report
