"""Deterministic engineering-style SVG and PNG schematic renderer."""

from __future__ import annotations

import io
import random
import xml.etree.ElementTree as ET
from collections import deque
from dataclasses import dataclass
from typing import Literal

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

Layout = Literal["ladder", "ladder_reversed", "horizontal_bus"]
SymbolStyle = Literal["iec", "nema"]

_INK = "#152333"
_MUTED = "#475467"


@dataclass(frozen=True)
class RenderOptions:
    layout: Layout = "ladder"
    symbol_style: SymbolStyle = "iec"
    scan_artifacts: bool = False
    seed: int = 0
    width: int = 1160
    row_height: int = 155


def _svg_text(
    x: float,
    y: float,
    text: str,
    size: int = 16,
    anchor: str = "middle",
    color: str = _INK,
    weight: str = "normal",
) -> str:
    escaped = (
        text.replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
        .replace('"', "&quot;")
    )
    return (
        f'<text x="{x:.1f}" y="{y:.1f}" font-family="Arial, sans-serif" '
        f'font-size="{size}" font-weight="{weight}" text-anchor="{anchor}" fill="{color}">{escaped}</text>'
    )


def _component_label(component: object) -> str:
    if isinstance(component, Supply):
        voltage = int(component.voltage) if float(component.voltage).is_integer() else component.voltage
        return f"{voltage} VDC"
    label = getattr(component, "label", None)
    return label or getattr(component, "id", "")


def _component_symbol(
    component: Component,
    x: float,
    y: float,
    style: SymbolStyle,
    *,
    vertical: bool = False,
) -> str:
    """Render an authentic IEC or NEMA schematic symbol centered at (x, y).

    When vertical=True, wire-axis geometry is rotated 90 degrees while text
    annotations remain upright for readability.
    """
    if not vertical:
        return _component_symbol_horizontal(component, x, y, style)

    if isinstance(component, RelayCoil):
        tag = component.relay_id
        if style == "iec":
            return (
                f'<rect x="{x-20:.1f}" y="{y-28:.1f}" width="40" height="56" rx="4" '
                f'fill="white" stroke="{_INK}" stroke-width="2.8"/>'
                + _svg_text(x, y + 6, tag, 15, weight="bold")
            )
        return (
            f'<circle cx="{x:.1f}" cy="{y:.1f}" r="22" fill="white" stroke="{_INK}" stroke-width="2.8"/>'
            + _svg_text(x, y + 6, tag, 15, weight="bold")
        )

    if isinstance(component, Load) and component.load_type in ("motor", "buzzer", "generic"):
        return _component_symbol_horizontal(component, x, y, style)

    inner = _component_symbol_horizontal(component, x, y, style)
    if not inner:
        return inner
    return f'<g transform="rotate(90 {x:.1f} {y:.1f})">{inner}</g>'


def _component_symbol_horizontal(
    component: Component,
    x: float,
    y: float,
    style: SymbolStyle,
) -> str:
    if isinstance(component, Fuse):
        if style == "iec":
            body = (
                f'<rect x="{x-26:.1f}" y="{y-13:.1f}" width="52" height="26" '
                f'fill="white" stroke="{_INK}" stroke-width="2.8"/>'
            )
            if component.intact:
                body += f'<path d="M{x-34:.1f} {y:.1f} L{x+34:.1f} {y:.1f}" stroke="{_INK}" stroke-width="2.6" fill="none"/>'
            else:
                # Realistic blown fuse: broken filament stubs with an open gap (no color giveaway)
                body += (
                    f'<path d="M{x-34:.1f} {y:.1f} L{x-10:.1f} {y:.1f} L{x-6:.1f} {y-6:.1f} '
                    f'M{x+6:.1f} {y+6:.1f} L{x+10:.1f} {y:.1f} L{x+34:.1f} {y:.1f}" '
                    f'stroke="{_INK}" stroke-width="2.6" fill="none"/>'
                )
            return body
        # NEMA S-curve fuse
        dots = (
            f'<circle cx="{x-26:.1f}" cy="{y:.1f}" r="3.5" fill="white" stroke="{_INK}" stroke-width="2.2"/>'
            f'<circle cx="{x+26:.1f}" cy="{y:.1f}" r="3.5" fill="white" stroke="{_INK}" stroke-width="2.2"/>'
        )
        if component.intact:
            curve = (
                f'<path d="M{x-23:.1f} {y:.1f} C{x-13:.1f} {y-16:.1f}, {x-3:.1f} {y-16:.1f}, {x:.1f} {y:.1f} '
                f'C{x+3:.1f} {y+16:.1f}, {x+13:.1f} {y+16:.1f}, {x+23:.1f} {y:.1f}" '
                f'stroke="{_INK}" stroke-width="2.8" fill="none"/>'
            )
        else:
            curve = (
                f'<path d="M{x-23:.1f} {y:.1f} Q{x-14:.1f} {y-13:.1f} {x-7:.1f} {y-5:.1f} '
                f'M{x+7:.1f} {y+5:.1f} Q{x+14:.1f} {y+13:.1f} {x+23:.1f} {y:.1f}" '
                f'stroke="{_INK}" stroke-width="2.8" fill="none"/>'
            )
        return curve + dots

    if isinstance(component, Switch):
        dots = (
            f'<circle cx="{x-26:.1f}" cy="{y:.1f}" r="4" fill="white" stroke="{_INK}" stroke-width="2.4"/>'
            f'<circle cx="{x+26:.1f}" cy="{y:.1f}" r="4" fill="white" stroke="{_INK}" stroke-width="2.4"/>'
        )
        if component.closed:
            blade = f'<path d="M{x-22:.1f} {y:.1f} L{x+22:.1f} {y:.1f}" stroke="{_INK}" stroke-width="3"/>'
            if style == "nema":
                blade += (
                    f'<path d="M{x:.1f} {y:.1f} L{x:.1f} {y-16:.1f} M{x-10:.1f} {y-16:.1f} L{x+10:.1f} {y-16:.1f}" '
                    f'stroke="{_INK}" stroke-width="2.2"/>'
                )
            else:
                blade += f'<path d="M{x+16:.1f} {y-6:.1f} L{x+22:.1f} {y:.1f}" stroke="{_INK}" stroke-width="2.2"/>'
        else:
            blade = f'<path d="M{x-22:.1f} {y:.1f} L{x+18:.1f} {y-21:.1f}" stroke="{_INK}" stroke-width="3"/>'
            if style == "nema":
                blade += (
                    f'<path d="M{x-2:.1f} {y-11:.1f} L{x-2:.1f} {y-24:.1f} M{x-12:.1f} {y-24:.1f} L{x+8:.1f} {y-24:.1f}" '
                    f'stroke="{_INK}" stroke-width="2.2"/>'
                )
        return blade + dots

    if isinstance(component, NormallyOpenContact):
        # Standard NO contact: two parallel vertical plates with an open air gap |   |
        gap = 10 if style == "iec" else 12
        return (
            f'<path d="M{x-34:.1f} {y:.1f} L{x-gap:.1f} {y:.1f} '
            f'M{x+gap:.1f} {y:.1f} L{x+34:.1f} {y:.1f}" stroke="{_INK}" stroke-width="2.8"/>'
            f'<path d="M{x-gap:.1f} {y-18:.1f} L{x-gap:.1f} {y+18:.1f} '
            f'M{x+gap:.1f} {y-18:.1f} L{x+gap:.1f} {y+18:.1f}" stroke="{_INK}" stroke-width="3.2"/>'
        )

    if isinstance(component, NormallyClosedContact):
        # Standard NC contact: two parallel vertical plates crossed by a clear diagonal slash |/|
        gap = 10 if style == "iec" else 12
        return (
            f'<path d="M{x-34:.1f} {y:.1f} L{x-gap:.1f} {y:.1f} '
            f'M{x+gap:.1f} {y:.1f} L{x+34:.1f} {y:.1f}" stroke="{_INK}" stroke-width="2.8"/>'
            f'<path d="M{x-gap:.1f} {y-18:.1f} L{x-gap:.1f} {y+18:.1f} '
            f'M{x+gap:.1f} {y-18:.1f} L{x+gap:.1f} {y+18:.1f}" stroke="{_INK}" stroke-width="3.2"/>'
            f'<path d="M{x-gap-8:.1f} {y+16:.1f} L{x+gap+8:.1f} {y-16:.1f}" stroke="{_INK}" stroke-width="2.8"/>'
        )

    if isinstance(component, RelayCoil):
        tag = component.relay_id
        if style == "iec":
            return (
                f'<rect x="{x-30:.1f}" y="{y-18:.1f}" width="60" height="36" rx="4" '
                f'fill="white" stroke="{_INK}" stroke-width="2.8"/>'
                + _svg_text(x, y + 6, tag, 15, weight="bold")
            )
        return (
            f'<circle cx="{x:.1f}" cy="{y:.1f}" r="22" fill="white" stroke="{_INK}" stroke-width="2.8"/>'
            + _svg_text(x, y + 6, tag, 15, weight="bold")
        )

    if isinstance(component, Load):
        if component.load_type == "lamp":
            glyph = (
                f'<circle cx="{x:.1f}" cy="{y:.1f}" r="22" fill="white" stroke="{_INK}" stroke-width="2.8"/>'
                f'<path d="M{x-14:.1f} {y-14:.1f} L{x+14:.1f} {y+14:.1f} '
                f'M{x-14:.1f} {y+14:.1f} L{x+14:.1f} {y-14:.1f}" stroke="{_INK}" stroke-width="2.2"/>'
            )
            if style == "nema":
                glyph += (
                    f'<path d="M{x-28:.1f} {y-18:.1f} L{x-22:.1f} {y-13:.1f} '
                    f'M{x+28:.1f} {y-18:.1f} L{x+22:.1f} {y-13:.1f} '
                    f'M{x:.1f} {y-31:.1f} L{x:.1f} {y-25:.1f}" stroke="{_INK}" stroke-width="2"/>'
                )
            return glyph
        if component.load_type == "motor":
            label = "M" if style == "iec" else "MOT"
            size = 17 if style == "iec" else 13
            return (
                f'<circle cx="{x:.1f}" cy="{y:.1f}" r="23" fill="white" stroke="{_INK}" stroke-width="2.8"/>'
                + _svg_text(x, y + 6, label, size, weight="bold")
            )
        if component.load_type == "buzzer":
            if style == "iec":
                return (
                    f'<path d="M{x-20:.1f} {y+10:.1f} A20 20 0 0 1 {x+20:.1f} {y+10:.1f} Z" '
                    f'fill="white" stroke="{_INK}" stroke-width="2.8"/>'
                    f'<path d="M{x-34:.1f} {y:.1f} L{x-18:.1f} {y:.1f} M{x+18:.1f} {y:.1f} L{x+34:.1f} {y:.1f}" '
                    f'stroke="{_INK}" stroke-width="2.6"/>'
                    + _svg_text(x, y + 6, "BZ", 11, weight="bold")
                )
            return (
                f'<circle cx="{x:.1f}" cy="{y:.1f}" r="22" fill="white" stroke="{_INK}" stroke-width="2.8"/>'
                + _svg_text(x, y + 6, "BZ", 14, weight="bold")
            )
        return (
            f'<rect x="{x-24:.1f}" y="{y-16:.1f}" width="48" height="32" fill="white" stroke="{_INK}" stroke-width="2.8"/>'
            + _svg_text(x, y + 5, "LD", 13, weight="bold")
        )

    if isinstance(component, Terminal):
        return f'<circle cx="{x:.1f}" cy="{y:.1f}" r="7" fill="white" stroke="{_INK}" stroke-width="2.5"/>'

    return ""


def _wire_nets(circuit: Circuit) -> dict[str, int]:
    """Compute electrical net IDs from wire connections only."""
    adj: dict[str, list[str]] = {}
    for component in circuit.components:
        for terminal in component.terminals:
            adj[f"{component.id}.{terminal}"] = []
    for wire in circuit.wires:
        adj[wire.first].append(wire.second)
        adj[wire.second].append(wire.first)

    net_of: dict[str, int] = {}
    net_id = 0
    for node in sorted(adj):
        if node in net_of:
            continue
        queue = deque([node])
        net_of[node] = net_id
        while queue:
            cur = queue.popleft()
            for nxt in adj[cur]:
                if nxt not in net_of:
                    net_of[nxt] = net_id
                    queue.append(nxt)
        net_id += 1
    return net_of


@dataclass(frozen=True)
class _ParsedLayout:
    pos_feeders: tuple[str, ...]
    neg_feeders: tuple[str, ...]
    pos_rail_net: int
    neg_rail_net: int
    rungs: tuple[tuple[str | tuple[str, ...], ...], ...]
    rung_start_nets: tuple[int, ...]
    net_of: dict[str, int]


def _extract_layout(
    circuit: Circuit,
    branches: tuple[tuple[str, ...], ...] | None = None,
) -> _ParsedLayout:
    """Decompose an arbitrary validated Circuit into supply feeders, rungs, and tap nets."""
    by_id = {c.id: c for c in circuit.components}
    net_of = _wire_nets(circuit)
    supply = circuit.supply
    pos_net = net_of[f"{supply.id}.{supply.positive}"]
    neg_net = net_of[f"{supply.id}.{supply.negative}"]

    # Map each net to incident 2-terminal non-supply components (component, other_terminal_net)
    net_comps: dict[int, list[tuple[Component, int]]] = {}
    comp_nets: dict[str, tuple[int, int]] = {}
    for c in circuit.components:
        if len(c.terminals) == 2 and not isinstance(c, Supply):
            n1 = net_of[f"{c.id}.{c.terminals[0]}"]
            n2 = net_of[f"{c.id}.{c.terminals[1]}"]
            comp_nets[c.id] = (n1, n2)
            net_comps.setdefault(n1, []).append((c, n2))
            net_comps.setdefault(n2, []).append((c, n1))

    branch_comp_ids: set[str] = set()
    if branches:
        for branch in branches:
            branch_comp_ids.update(branch)

    # Walk single-chain feeders from positive/negative supply terminals (terminals or supply fuses)
    pos_feeders: list[str] = []
    used_feeders: set[str] = set()
    cur_net = pos_net
    while True:
        # Terminal sitting on cur_net? Include terminal pins attached to cur_net if single chain
        candidates = [
            (c, other)
            for c, other in net_comps.get(cur_net, ())
            if c.id not in used_feeders and c.id not in branch_comp_ids
        ]
        if len(candidates) == 1 and isinstance(candidates[0][0], Fuse):
            comp, nxt_net = candidates[0]
            pos_feeders.append(comp.id)
            used_feeders.add(comp.id)
            cur_net = nxt_net
        else:
            break
    pos_rail_net = cur_net

    neg_feeders: list[str] = []
    cur_net = neg_net
    while True:
        candidates = [
            (c, other)
            for c, other in net_comps.get(cur_net, ())
            if c.id not in used_feeders and c.id not in branch_comp_ids
        ]
        if len(candidates) == 1 and isinstance(candidates[0][0], Fuse):
            comp, nxt_net = candidates[0]
            neg_feeders.append(comp.id)
            used_feeders.add(comp.id)
            cur_net = nxt_net
        else:
            break
    neg_rail_net = cur_net

    # Identify any Terminal components sitting on pos_rail_net or neg_rail_net
    for c in circuit.components:
        if isinstance(c, Terminal):
            t_net = net_of[f"{c.id}.{c.pin}"]
            if t_net == pos_rail_net and c.id not in branch_comp_ids:
                pos_feeders.append(c.id)
            elif t_net == neg_rail_net and c.id not in branch_comp_ids:
                neg_feeders.append(c.id)

    # Build rungs from provided branches or automatic graph decomposition
    raw_rungs: list[tuple[str, ...]] = []
    if branches:
        raw_rungs = [tuple(b) for b in branches if b]
    else:
        raw_rungs = _auto_decompose_rungs(
            circuit,
            pos_rail_net,
            neg_rail_net,
            used_feeders,
            comp_nets,
        )

    # Collapse parallel component pairs inside a rung (same pair of nets) into parallel sub-tuples
    formatted_rungs: list[tuple[str | tuple[str, ...], ...]] = []
    rung_start_nets: list[int] = []
    for rung in raw_rungs:
        items: list[str | tuple[str, ...]] = []
        skip: set[str] = set()
        # Determine start_net of this rung accurately even when initial components are parallel
        first_c = by_id[rung[0]]
        n_a, n_b = comp_nets[first_c.id]
        if n_a == pos_rail_net or n_b == pos_rail_net:
            start_net = pos_rail_net
        elif n_a == neg_rail_net or n_b == neg_rail_net:
            start_net = n_b if n_a == neg_rail_net else n_a
        else:
            # Find first downstream component with a different net pair
            start_net = n_a
            for later_id in rung[1:]:
                if set(comp_nets[later_id]) != {n_a, n_b}:
                    later_nets = set(comp_nets[later_id])
                    start_net = n_b if n_a in later_nets else n_a
                    break
        rung_start_nets.append(start_net)

        cur = start_net
        idx = 0
        while idx < len(rung):
            cid = rung[idx]
            if cid in skip:
                idx += 1
                continue
            c_n1, c_n2 = comp_nets[cid]
            other = c_n2 if c_n1 == cur else c_n1
            # Check if the immediately following components in the rung share the exact same (cur, other) nets
            group = [cid]
            j = idx + 1
            while j < len(rung):
                nxt_id = rung[j]
                if set(comp_nets[nxt_id]) == {c_n1, c_n2}:
                    group.append(nxt_id)
                    skip.add(nxt_id)
                    j += 1
                else:
                    break
            if len(group) > 1:
                items.append(tuple(group))
            else:
                items.append(cid)
            cur = other
            idx = j
        formatted_rungs.append(tuple(items))

    return _ParsedLayout(
        pos_feeders=tuple(pos_feeders),
        neg_feeders=tuple(neg_feeders),
        pos_rail_net=pos_rail_net,
        neg_rail_net=neg_rail_net,
        rungs=tuple(formatted_rungs),
        rung_start_nets=tuple(rung_start_nets),
        net_of=net_of,
    )


def _auto_decompose_rungs(
    circuit: Circuit,
    pos_rail_net: int,
    neg_rail_net: int,
    excluded_ids: set[str],
    comp_nets: dict[str, tuple[int, int]],
) -> list[tuple[str, ...]]:
    """Fallback decomposition for arbitrary Circuits without branch hints."""
    adj: dict[int, list[tuple[str, int]]] = {}
    remaining: list[str] = []
    for c in circuit.components:
        if len(c.terminals) != 2 or isinstance(c, Supply) or c.id in excluded_ids:
            continue
        remaining.append(c.id)
        n1, n2 = comp_nets[c.id]
        adj.setdefault(n1, []).append((c.id, n2))
        adj.setdefault(n2, []).append((c.id, n1))

    rungs: list[tuple[str, ...]] = []
    placed: set[str] = set()
    # Trace simple paths starting from pos_rail_net to neg_rail_net
    for start_cid, nxt_net in adj.get(pos_rail_net, ()):
        if start_cid in placed:
            continue
        path = [start_cid]
        placed.add(start_cid)
        cur = nxt_net
        seen_nets = {pos_rail_net, cur}
        while cur != neg_rail_net:
            next_edges = [
                (cid, dst)
                for cid, dst in adj.get(cur, ())
                if cid not in placed and dst not in seen_nets
            ]
            if not next_edges:
                break
            cid, dst = next_edges[0]
            path.append(cid)
            placed.add(cid)
            cur = dst
            seen_nets.add(cur)
        rungs.append(tuple(path))

    # Any remaining unplaced 2-terminal components form additional rungs
    for cid in remaining:
        if cid not in placed:
            rungs.append((cid,))
            placed.add(cid)
    return rungs


def _render_legend(svg: list[str], width: int, legend_y: float) -> None:
    crossing_x = width / 2 - 250
    svg.append(
        f'<path d="M{crossing_x:.1f} {legend_y-6:.1f} L{crossing_x+46:.1f} {legend_y-6:.1f} '
        f'M{crossing_x+23:.1f} {legend_y-20:.1f} L{crossing_x+23:.1f} {legend_y-14:.1f} '
        f'A8 8 0 0 1 {crossing_x+23:.1f} {legend_y+2:.1f} L{crossing_x+23:.1f} {legend_y+8:.1f}" '
        f'stroke="{_INK}" stroke-width="2.4" fill="none"/>'
    )
    svg.append(_svg_text(crossing_x + 58, legend_y - 2, "crossing: no connection", 12, "start", _MUTED))

    junction_x = width / 2 + 65
    svg.append(
        f'<path d="M{junction_x:.1f} {legend_y-6:.1f} L{junction_x+46:.1f} {legend_y-6:.1f} '
        f'M{junction_x+23:.1f} {legend_y-20:.1f} L{junction_x+23:.1f} {legend_y+8:.1f}" '
        f'stroke="{_INK}" stroke-width="2.4" fill="none"/>'
    )
    svg.append(f'<circle cx="{junction_x+23:.1f}" cy="{legend_y-6:.1f}" r="4.5" fill="{_INK}"/>')
    svg.append(_svg_text(junction_x + 58, legend_y - 2, "junction: connected", 12, "start", _MUTED))


def _render_supply_header(
    svg: list[str],
    circuit: Circuit,
    left_x: float,
    right_x: float,
    header_y: float,
    style: SymbolStyle,
    *,
    swapped: bool = False,
) -> None:
    supply = circuit.supply
    mid = (left_x + right_x) / 2
    svg.append(
        f'<path d="M{left_x:.1f} {header_y:.1f} L{mid-18:.1f} {header_y:.1f} '
        f'M{mid+18:.1f} {header_y:.1f} L{right_x:.1f} {header_y:.1f}" stroke="{_INK}" stroke-width="2.8" fill="none"/>'
    )
    if not swapped:
        # Left side is +, right side is -
        svg.append(
            f'<path d="M{mid-9:.1f} {header_y-14:.1f} L{mid-9:.1f} {header_y+14:.1f}" stroke="{_INK}" stroke-width="2.6"/>'
            f'<path d="M{mid+9:.1f} {header_y-8:.1f} L{mid+9:.1f} {header_y+8:.1f}" stroke="{_INK}" stroke-width="4.2"/>'
        )
        svg.append(_svg_text(mid - 22, header_y - 10, "+", 13, "end", _INK, "bold"))
        svg.append(_svg_text(mid + 22, header_y - 10, "−", 13, "start", _INK, "bold"))
    else:
        svg.append(
            f'<path d="M{mid-9:.1f} {header_y-8:.1f} L{mid-9:.1f} {header_y+8:.1f}" stroke="{_INK}" stroke-width="4.2"/>'
            f'<path d="M{mid+9:.1f} {header_y-14:.1f} L{mid+9:.1f} {header_y+14:.1f}" stroke="{_INK}" stroke-width="2.6"/>'
        )
        svg.append(_svg_text(mid - 22, header_y - 10, "−", 13, "end", _INK, "bold"))
        svg.append(_svg_text(mid + 22, header_y - 10, "+", 13, "start", _INK, "bold"))
    if style == "nema":
        svg.append(
            f'<circle cx="{mid:.1f}" cy="{header_y:.1f}" r="21" fill="none" stroke="{_INK}" stroke-width="2"/>'
        )
    svg.append(_svg_text(mid, header_y + 34, f"{supply.id} ({_component_label(supply)})", 13))


def render_svg(scenario: object, options: RenderOptions | None = None) -> str:
    """Render any validated Scenario (or Circuit) to a deterministic engineering SVG."""
    circuit: Circuit = scenario.circuit if hasattr(scenario, "circuit") else scenario  # type: ignore[assignment]
    branches = getattr(scenario, "branches", None)
    seed = getattr(scenario, "seed", 0)
    options = options or RenderOptions(seed=seed)

    by_id = {c.id: c for c in circuit.components}
    parsed = _extract_layout(circuit, branches)

    if options.layout == "horizontal_bus":
        return _render_horizontal_bus(circuit, by_id, parsed, options)

    swapped = options.layout == "ladder_reversed"
    rungs = list(parsed.rungs)
    rung_start_nets = list(parsed.rung_start_nets)
    if swapped:
        rungs = list(reversed(rungs))
        rung_start_nets = list(reversed(rung_start_nets))

    n_rungs = max(len(rungs), 1)
    has_parallel = any(isinstance(item, tuple) for rung in rungs for item in rung)
    has_feeders = bool(parsed.pos_feeders or parsed.neg_feeders)
    row_step = max(options.row_height, 165 if has_parallel else 145)
    top_y = 185.0 if has_feeders else 145.0
    bottom_y = top_y + (n_rungs - 1) * row_step
    height = int(max(390, bottom_y + 115))
    width = options.width

    pos_x = float(width - 130) if swapped else 150.0
    neg_x = 150.0 if swapped else float(width - 130)
    rail_left = min(pos_x, neg_x)
    rail_right = max(pos_x, neg_x)
    header_y = 68.0

    # Stop the positive vertical rail at the last rung connected directly to pos_rail_net
    pos_rail_rows = [i for i, sn in enumerate(rung_start_nets) if sn == parsed.pos_rail_net]
    pos_bottom_y = (top_y + max(pos_rail_rows) * row_step) if pos_rail_rows else bottom_y

    svg: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="#ffffff"/>',
        _svg_text(width / 2, 32, "LOW-VOLTAGE CONTROL CIRCUIT", 19, weight="bold"),
    ]

    _render_supply_header(svg, circuit, rail_left, rail_right, header_y, options.symbol_style, swapped=swapped)

    # Supply bus labels
    voltage = int(circuit.supply.voltage) if float(circuit.supply.voltage).is_integer() else circuit.supply.voltage
    svg.append(_svg_text(pos_x + (18 if swapped else -18), header_y + 4, f"+{voltage} V", 14, "start" if swapped else "end", _INK, "bold"))
    svg.append(_svg_text(neg_x + (-18 if swapped else 18), header_y + 4, "0 V", 14, "end" if swapped else "start", _INK, "bold"))

    # Draw vertical rails from header_y down to last connected rung on each side
    svg.append(
        f'<path d="M{pos_x:.1f} {header_y:.1f} L{pos_x:.1f} {pos_bottom_y:.1f} '
        f'M{neg_x:.1f} {header_y:.1f} L{neg_x:.1f} {bottom_y:.1f}" '
        f'stroke="{_INK}" stroke-width="2.8" fill="none"/>'
    )

    # Place positive & negative feeder fuses / terminals cleanly separated along the top rail drop
    pos_fuses = [cid for cid in parsed.pos_feeders if isinstance(by_id[cid], Fuse)]
    pos_terms = [cid for cid in parsed.pos_feeders if isinstance(by_id[cid], Terminal)]
    neg_fuses = [cid for cid in parsed.neg_feeders if isinstance(by_id[cid], Fuse)]
    neg_terms = [cid for cid in parsed.neg_feeders if isinstance(by_id[cid], Terminal)]

    for idx, cid in enumerate(pos_fuses):
        fy = header_y + 38 + idx * 44
        svg.append(f'<rect x="{pos_x-16:.1f}" y="{fy-28:.1f}" width="32" height="56" fill="white"/>')
        svg.append(_component_symbol(by_id[cid], pos_x, fy, options.symbol_style, vertical=True))
        svg.append(_svg_text(pos_x + (24 if swapped else -24), fy + 5, _component_label(by_id[cid]), 13, "start" if swapped else "end"))

    for idx, cid in enumerate(pos_terms):
        ty = top_y - 26 - idx * 20
        svg.append(_component_symbol(by_id[cid], pos_x, ty, options.symbol_style))
        svg.append(_svg_text(pos_x + (16 if swapped else -16), ty + 4, _component_label(by_id[cid]), 12, "start" if swapped else "end"))

    for idx, cid in enumerate(neg_fuses):
        fy = header_y + 38 + idx * 44
        svg.append(f'<rect x="{neg_x-16:.1f}" y="{fy-28:.1f}" width="32" height="56" fill="white"/>')
        svg.append(_component_symbol(by_id[cid], neg_x, fy, options.symbol_style, vertical=True))
        svg.append(_svg_text(neg_x + (-24 if swapped else 24), fy + 5, _component_label(by_id[cid]), 13, "end" if swapped else "start"))

    for idx, cid in enumerate(neg_terms):
        ty = top_y - 26 - idx * 20
        svg.append(_component_symbol(by_id[cid], neg_x, ty, options.symbol_style))
        svg.append(_svg_text(neg_x + (-16 if swapped else 16), ty + 4, _component_label(by_id[cid]), 12, "end" if swapped else "start"))

    # Precompute start_x and component x-positions in topological dependency order
    # so cross-rung taps work even when rungs are reversed (ladder_reversed).
    row_ys = [top_y + i * row_step for i in range(len(rungs))]
    net_anchors: dict[int, tuple[float, float, int]] = {}  # net_id -> (x, y, row_index)
    rung_wire_nets: dict[int, list[tuple[float, float, int]]] = {}  # row_index -> [(x_start, x_end, net_id)]
    row_layouts: dict[int, tuple[float, list[float], tuple[float, float, int] | None]] = {}

    direction = -1.0 if swapped else 1.0
    end_x = neg_x

    remaining_rows = list(range(len(rungs)))
    for _ in range(len(rungs) + 1):
        if not remaining_rows:
            break
        progressed = False
        next_remaining: list[int] = []
        for row_idx in remaining_rows:
            rung = rungs[row_idx]
            start_net = rung_start_nets[row_idx]
            y = row_ys[row_idx]
            if start_net == parsed.pos_rail_net:
                start_x = pos_x
                tap_origin = None
            elif start_net in net_anchors:
                ax, ay, a_row = net_anchors[start_net]
                start_x = ax
                tap_origin = (ax, ay, a_row)
            else:
                next_remaining.append(row_idx)
                continue

            n_items = max(len(rung), 1)
            xs = [start_x + (end_x - start_x) * (k + 0.5) / n_items for k in range(len(rung))]
            row_layouts[row_idx] = (start_x, xs, tap_origin)
            cur_net = start_net
            prev_x = start_x
            for k, (item, cx) in enumerate(zip(rung, xs)):
                if isinstance(item, tuple):
                    c0 = by_id[item[0]]
                    n1 = parsed.net_of[f"{c0.id}.{c0.terminals[0]}"]
                    n2 = parsed.net_of[f"{c0.id}.{c0.terminals[1]}"]
                    cur_net = n2 if n1 == cur_net else n1
                    prev_x = cx + direction * 52.0
                else:
                    comp = by_id[item]
                    n1 = parsed.net_of[f"{comp.id}.{comp.terminals[0]}"]
                    n2 = parsed.net_of[f"{comp.id}.{comp.terminals[1]}"]
                    next_net = n2 if n1 == cur_net else n1
                    rung_wire_nets.setdefault(row_idx, []).append((prev_x, cx - direction * 36.0, cur_net))
                    if k < len(rung) - 1:
                        mid_x = (cx + xs[k + 1]) / 2
                        net_anchors.setdefault(next_net, (mid_x, y, row_idx))
                    cur_net = next_net
                    prev_x = cx + direction * 36.0
            rung_wire_nets.setdefault(row_idx, []).append((prev_x, end_x, cur_net))
            progressed = True
        remaining_rows = next_remaining
        if not progressed:
            break

    for row_idx in remaining_rows:
        rung = rungs[row_idx]
        n_items = max(len(rung), 1)
        xs = [pos_x + (end_x - pos_x) * (k + 0.5) / n_items for k in range(len(rung))]
        row_layouts[row_idx] = (pos_x, xs, None)

    for row_idx, (rung, start_net, y) in enumerate(zip(rungs, rung_start_nets, row_ys)):
        start_x, xs, tap_origin = row_layouts[row_idx]

        # Draw horizontal backbone segments for this rung
        svg.append(
            f'<path d="M{start_x:.1f} {y:.1f} L{end_x:.1f} {y:.1f}" stroke="{_INK}" stroke-width="2.8" fill="none"/>'
        )
        if start_net == parsed.pos_rail_net:
            svg.append(f'<circle cx="{pos_x:.1f}" cy="{y:.1f}" r="4.8" fill="{_INK}"/>')
        svg.append(f'<circle cx="{neg_x:.1f}" cy="{y:.1f}" r="4.8" fill="{_INK}"/>')

        for item, cx in zip(rung, xs):
            if isinstance(item, tuple):
                offsets = [-36.0 + 72.0 * idx / max(len(item) - 1, 1) for idx in range(len(item))]
                split_x = cx - direction * 52.0
                merge_x = cx + direction * 52.0
                x_lo, x_hi = min(split_x, merge_x), max(split_x, merge_x)
                svg.append(f'<rect x="{x_lo:.1f}" y="{y-4:.1f}" width="{x_hi-x_lo:.1f}" height="8" fill="white"/>')
                svg.append(f'<circle cx="{split_x:.1f}" cy="{y:.1f}" r="4.5" fill="{_INK}"/>')
                svg.append(f'<circle cx="{merge_x:.1f}" cy="{y:.1f}" r="4.5" fill="{_INK}"/>')
                for sub_id, dy in zip(item, offsets):
                    sub_y = y + dy
                    svg.append(
                        f'<path d="M{split_x:.1f} {y:.1f} L{split_x:.1f} {sub_y:.1f} '
                        f'L{merge_x:.1f} {sub_y:.1f} L{merge_x:.1f} {y:.1f}" '
                        f'stroke="{_INK}" stroke-width="2.6" fill="none"/>'
                    )
                    svg.append(f'<rect x="{cx-36:.1f}" y="{sub_y-22:.1f}" width="72" height="44" fill="white"/>')
                    comp = by_id[sub_id]
                    svg.append(_component_symbol(comp, cx, sub_y, options.symbol_style))
                    label_y = sub_y - 26 if dy < 0 else sub_y + 38
                    svg.append(_svg_text(cx, label_y, _component_label(comp), 13))
            else:
                comp = by_id[item]
                svg.append(f'<rect x="{cx-36:.1f}" y="{y-28:.1f}" width="72" height="56" fill="white"/>')
                svg.append(_component_symbol(comp, cx, y, options.symbol_style))
                svg.append(_svg_text(cx, y + 40, _component_label(comp), 14))

        svg.append(_svg_text(36, y + 5, f"R{row_idx + 1}", 14, "start", _MUTED, "bold"))

        # Second part of pass: draw vertical tap wire if this rung originates from an anchor on an earlier rung
        if tap_origin is not None:
            tx, ty, origin_row = tap_origin
            step_dir = 1 if row_idx > origin_row else -1
            # Dot at origin anchor
            svg.append(f'<circle cx="{tx:.1f}" cy="{ty:.1f}" r="4.8" fill="{_INK}"/>')
            # Draw vertical segments from ty to y, checking every intermediate row for crossing vs junction!
            crossed_rows = range(origin_row + step_dir, row_idx, step_dir)
            cross_ys: list[tuple[float, bool]] = []
            for mid_row in crossed_rows:
                mid_y = row_ys[mid_row]
                # Determine which net runs at tx on mid_row
                is_junction = False
                for seg_a, seg_b, seg_net in rung_wire_nets.get(mid_row, ()):
                    lo, hi = min(seg_a, seg_b), max(seg_a, seg_b)
                    if lo - 2.0 <= tx <= hi + 2.0 and seg_net == start_net:
                        is_junction = True
                        break
                cross_ys.append((mid_y, is_junction))

            cross_ys.sort(key=lambda pair: pair[0], reverse=(step_dir < 0))
            cur_y = ty
            for mid_y, is_junction in cross_ys:
                if is_junction:
                    svg.append(
                        f'<path d="M{tx:.1f} {cur_y:.1f} L{tx:.1f} {mid_y:.1f}" stroke="{_INK}" stroke-width="2.8"/>'
                    )
                    svg.append(f'<circle cx="{tx:.1f}" cy="{mid_y:.1f}" r="4.8" fill="{_INK}"/>')
                    cur_y = mid_y
                else:
                    # Hop arc around horizontal wire at mid_y!
                    gap_r = 9.0
                    y_enter = mid_y - step_dir * gap_r
                    y_exit = mid_y + step_dir * gap_r
                    sweep = 1 if step_dir > 0 else 0
                    svg.append(
                        f'<path d="M{tx:.1f} {cur_y:.1f} L{tx:.1f} {y_enter:.1f} '
                        f'A{gap_r:.1f} {gap_r:.1f} 0 0 {sweep} {tx:.1f} {y_exit:.1f}" '
                        f'stroke="{_INK}" stroke-width="2.8" fill="none"/>'
                    )
                    cur_y = y_exit
            svg.append(
                f'<path d="M{tx:.1f} {cur_y:.1f} L{tx:.1f} {y:.1f}" stroke="{_INK}" stroke-width="2.8"/>'
            )

    _render_legend(svg, width, height - 22)
    svg.append("</svg>")
    return "\n".join(svg)


def _render_horizontal_bus(
    circuit: Circuit,
    by_id: dict[str, Component],
    parsed: _ParsedLayout,
    options: RenderOptions,
) -> str:
    """Render an orientation-invariant horizontal bus (+24V top, 0V bottom) schematic."""
    rungs = list(parsed.rungs)
    n_branches = max(len(rungs), 1)
    width = max(options.width, 260 + n_branches * 240)
    height = 640
    top_y = 130.0
    bottom_y = float(height - 95)
    left_x = 135.0
    right_x = float(width - 90)
    supply_x = 70.0
    branch_xs = [left_x + 115 + (right_x - left_x - 160) * (i + 0.5) / n_branches for i in range(n_branches)]
    pos_cols = [i for i, sn in enumerate(parsed.rung_start_nets) if sn == parsed.pos_rail_net]
    top_bus_end = branch_xs[max(pos_cols)] if pos_cols else branch_xs[-1]
    bot_bus_end = branch_xs[-1]

    svg: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="#ffffff"/>',
        _svg_text(width / 2, 32, "LOW-VOLTAGE CONTROL CIRCUIT (BUS LAYOUT)", 19, weight="bold"),
    ]

    # Top +24V and Bottom 0V horizontal buses
    svg.append(
        f'<path d="M{supply_x:.1f} {top_y:.1f} L{top_bus_end:.1f} {top_y:.1f} '
        f'M{supply_x:.1f} {bottom_y:.1f} L{bot_bus_end:.1f} {bottom_y:.1f}" '
        f'stroke="{_INK}" stroke-width="2.8" fill="none"/>'
    )
    # Supply vertical column on the left
    mid_y = (top_y + bottom_y) / 2
    svg.append(
        f'<path d="M{supply_x:.1f} {top_y:.1f} L{supply_x:.1f} {mid_y-18:.1f} '
        f'M{supply_x:.1f} {mid_y+18:.1f} L{supply_x:.1f} {bottom_y:.1f}" '
        f'stroke="{_INK}" stroke-width="2.8" fill="none"/>'
    )
    svg.append(
        f'<path d="M{supply_x-14:.1f} {mid_y-9:.1f} L{supply_x+14:.1f} {mid_y-9:.1f}" stroke="{_INK}" stroke-width="2.6"/>'
        f'<path d="M{supply_x-8:.1f} {mid_y+9:.1f} L{supply_x+8:.1f} {mid_y+9:.1f}" stroke="{_INK}" stroke-width="4.2"/>'
    )
    voltage = int(circuit.supply.voltage) if float(circuit.supply.voltage).is_integer() else circuit.supply.voltage
    svg.append(_svg_text(supply_x - 16, mid_y + 5, circuit.supply.id, 13, "end"))
    svg.append(_svg_text(supply_x - 12, top_y + 5, f"+{voltage} V", 13, "end", _INK, "bold"))
    svg.append(_svg_text(supply_x - 12, bottom_y + 5, "0 V", 13, "end", _INK, "bold"))

    # Positive & negative feeders along the horizontal buses before first branch
    for idx, cid in enumerate([c for c in parsed.pos_feeders if isinstance(by_id[c], Fuse)]):
        fx = supply_x + 48 + idx * 70
        svg.append(f'<rect x="{fx-28:.1f}" y="{top_y-16:.1f}" width="56" height="32" fill="white"/>')
        svg.append(_component_symbol(by_id[cid], fx, top_y, options.symbol_style))
        svg.append(_svg_text(fx, top_y - 22, _component_label(by_id[cid]), 12))

    for idx, cid in enumerate([c for c in parsed.pos_feeders if isinstance(by_id[c], Terminal)]):
        tx = left_x + 35 + idx * 24
        svg.append(_component_symbol(by_id[cid], tx, top_y, options.symbol_style))
        svg.append(_svg_text(tx, top_y - 14, _component_label(by_id[cid]), 12))

    for idx, cid in enumerate([c for c in parsed.neg_feeders if isinstance(by_id[c], Terminal)]):
        tx = left_x + 35 + idx * 24
        svg.append(_component_symbol(by_id[cid], tx, bottom_y, options.symbol_style))
        svg.append(_svg_text(tx, bottom_y + 22, _component_label(by_id[cid]), 12))

    net_anchors: dict[int, tuple[float, float, int]] = {}
    branch_wire_nets: dict[int, list[tuple[float, float, int]]] = {}

    for col_idx, (rung, start_net, x) in enumerate(zip(rungs, parsed.rung_start_nets, branch_xs)):
        if start_net == parsed.pos_rail_net or start_net not in net_anchors:
            start_y = top_y
            tap_origin = None
        else:
            ax, ay, a_col = net_anchors[start_net]
            start_y = ay
            tap_origin = (ax, ay, a_col)

        svg.append(
            f'<path d="M{x:.1f} {start_y:.1f} L{x:.1f} {bottom_y:.1f}" stroke="{_INK}" stroke-width="2.8" fill="none"/>'
        )
        if start_net == parsed.pos_rail_net:
            svg.append(f'<circle cx="{x:.1f}" cy="{top_y:.1f}" r="4.8" fill="{_INK}"/>')
        svg.append(f'<circle cx="{x:.1f}" cy="{bottom_y:.1f}" r="4.8" fill="{_INK}"/>')

        n_items = len(rung)
        ys = [start_y + (bottom_y - start_y) * (k + 0.5) / n_items for k in range(n_items)]
        cur_net = start_net
        prev_y = start_y

        for k, (item, cy) in enumerate(zip(rung, ys)):
            if isinstance(item, tuple):
                offsets = [-46.0 + 92.0 * idx / max(len(item) - 1, 1) for idx in range(len(item))]
                split_y = cy - 48.0
                merge_y = cy + 48.0
                svg.append(f'<rect x="{x-4:.1f}" y="{split_y:.1f}" width="8" height="{merge_y-split_y:.1f}" fill="white"/>')
                svg.append(f'<circle cx="{x:.1f}" cy="{split_y:.1f}" r="4.5" fill="{_INK}"/>')
                svg.append(f'<circle cx="{x:.1f}" cy="{merge_y:.1f}" r="4.5" fill="{_INK}"/>')
                for sub_id, dx in zip(item, offsets):
                    sub_x = x + dx
                    svg.append(
                        f'<path d="M{x:.1f} {split_y:.1f} L{sub_x:.1f} {split_y:.1f} '
                        f'L{sub_x:.1f} {merge_y:.1f} L{x:.1f} {merge_y:.1f}" '
                        f'stroke="{_INK}" stroke-width="2.6" fill="none"/>'
                    )
                    svg.append(f'<rect x="{sub_x-22:.1f}" y="{cy-34:.1f}" width="44" height="68" fill="white"/>')
                    comp = by_id[sub_id]
                    svg.append(_component_symbol(comp, sub_x, cy, options.symbol_style, vertical=True))
                    label_x = sub_x - 32 if dx < 0 else sub_x + 34
                    anchor = "end" if dx < 0 else "start"
                    svg.append(_svg_text(label_x, cy + 5, _component_label(comp), 13, anchor))
                c0 = by_id[item[0]]
                n1 = parsed.net_of[f"{c0.id}.{c0.terminals[0]}"]
                n2 = parsed.net_of[f"{c0.id}.{c0.terminals[1]}"]
                cur_net = n2 if n1 == cur_net else n1
                prev_y = merge_y
            else:
                comp = by_id[item]
                svg.append(f'<rect x="{x-28:.1f}" y="{cy-36:.1f}" width="56" height="72" fill="white"/>')
                svg.append(_component_symbol(comp, x, cy, options.symbol_style, vertical=True))
                svg.append(_svg_text(x + 32, cy + 5, _component_label(comp), 14, "start"))
                n1 = parsed.net_of[f"{comp.id}.{comp.terminals[0]}"]
                n2 = parsed.net_of[f"{comp.id}.{comp.terminals[1]}"]
                next_net = n2 if n1 == cur_net else n1
                branch_wire_nets.setdefault(col_idx, []).append((prev_y, cy - 36.0, cur_net))
                if k < len(rung) - 1:
                    mid_y_anchor = (cy + ys[k + 1]) / 2
                    net_anchors.setdefault(next_net, (x, mid_y_anchor, col_idx))
                cur_net = next_net
                prev_y = cy + 36.0

        branch_wire_nets.setdefault(col_idx, []).append((prev_y, bottom_y, cur_net))
        svg.append(_svg_text(x, top_y - 42, f"B{col_idx + 1}", 13, "middle", _MUTED, "bold"))

        if tap_origin is not None:
            tx, ty, origin_col = tap_origin
            svg.append(f'<circle cx="{tx:.1f}" cy="{ty:.1f}" r="4.8" fill="{_INK}"/>')
            cur_x = tx
            for mid_col in range(origin_col + 1, col_idx):
                mid_x = branch_xs[mid_col]
                is_junction = any(
                    seg_a - 2.0 <= ty <= seg_b + 2.0 and seg_net == start_net
                    for seg_a, seg_b, seg_net in branch_wire_nets.get(mid_col, ())
                )
                if is_junction:
                    svg.append(f'<path d="M{cur_x:.1f} {ty:.1f} L{mid_x:.1f} {ty:.1f}" stroke="{_INK}" stroke-width="2.8"/>')
                    svg.append(f'<circle cx="{mid_x:.1f}" cy="{ty:.1f}" r="4.8" fill="{_INK}"/>')
                    cur_x = mid_x
                else:
                    gap_r = 9.0
                    svg.append(
                        f'<path d="M{cur_x:.1f} {ty:.1f} L{mid_x-gap_r:.1f} {ty:.1f} '
                        f'A{gap_r:.1f} {gap_r:.1f} 0 0 1 {mid_x+gap_r:.1f} {ty:.1f}" '
                        f'stroke="{_INK}" stroke-width="2.8" fill="none"/>'
                    )
                    cur_x = mid_x + gap_r
            svg.append(f'<path d="M{cur_x:.1f} {ty:.1f} L{x:.1f} {ty:.1f}" stroke="{_INK}" stroke-width="2.8"/>')

    _render_legend(svg, width, height - 22)
    svg.append("</svg>")
    return "\n".join(svg)


def render_png(scenario: object, options: RenderOptions | None = None) -> bytes:
    """Rasterize deterministic SVG; optional scan artifacts are seed-controlled."""
    try:
        from affine import Affine
        from PIL import Image, ImageChops, ImageEnhance, ImageFilter
        from resvg import render, usvg
    except ImportError as error:
        raise RuntimeError("PNG rendering requires the 'app' dependencies; install relaytrace[app]") from error

    seed = getattr(scenario, "seed", 0)
    options = options or RenderOptions(seed=seed)
    svg = render_svg(scenario, options)
    render_options = usvg.Options.default()
    render_options.font_family = "Arial"
    render_options.load_system_fonts()
    tree = usvg.Tree.from_str(svg, render_options)
    png = bytes(render(tree, Affine.identity()[0:6]))
    if not options.scan_artifacts:
        return png

    with Image.open(io.BytesIO(png)) as source:
        image = ImageEnhance.Contrast(source.convert("L")).enhance(0.90)
        image = image.filter(ImageFilter.GaussianBlur(radius=0.35))
        rng = random.Random(options.seed)
        angle = rng.uniform(-0.45, 0.45)
        image = image.rotate(angle, resample=Image.Resampling.BILINEAR, fillcolor=248)

        # Fast deterministic paper grain using a seeded 128x128 noise tile
        tile_size = 128
        tile_bytes = bytes(
            max(0, min(255, 128 + (rng.choice((-10, -4, 0, 4, 10)) if rng.random() < 0.18 else 0)))
            for _ in range(tile_size * tile_size)
        )
        tile = Image.frombytes("L", (tile_size, tile_size), tile_bytes)
        noise = Image.new("L", image.size)
        for ty in range(0, image.height, tile_size):
            for tx in range(0, image.width, tile_size):
                noise.paste(tile, (tx, ty))
        image = ImageChops.add(image, noise, scale=1, offset=-128)

        output = io.BytesIO()
        image.save(output, format="PNG", optimize=False)
        return output.getvalue()


def validate_svg(svg: str) -> bool:
    """Check that the renderer output is well-formed SVG with a root element."""
    try:
        root = ET.fromstring(svg)
    except ET.ParseError:
        return False
    return root.tag == "{http://www.w3.org/2000/svg}svg"
