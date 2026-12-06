"""Validated executable circuit representation."""

from __future__ import annotations

import re
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class ComponentBase(StrictModel):
    id: str = Field(pattern=r"^[A-Za-z][A-Za-z0-9_-]*$")
    label: str | None = None

    @model_validator(mode="after")
    def validate_terminal_names(self) -> "ComponentBase":
        terminal_names = self.terminals
        if len(set(terminal_names)) != len(terminal_names):
            raise ValueError(f"Component {self.id} has duplicate terminal names")
        if any(re.fullmatch(r"[A-Za-z][A-Za-z0-9_-]*", name) is None for name in terminal_names):
            raise ValueError(f"Component {self.id} has an invalid terminal name")
        return self


class Supply(ComponentBase):
    kind: Literal["supply"] = "supply"
    positive: str = "positive"
    negative: str = "negative"
    voltage: float = Field(default=24.0, gt=0)

    @property
    def terminals(self) -> tuple[str, ...]:
        return (self.positive, self.negative)


class Fuse(ComponentBase):
    kind: Literal["fuse"] = "fuse"
    input: str = "in"
    output: str = "out"
    intact: bool = True

    @property
    def terminals(self) -> tuple[str, ...]:
        return (self.input, self.output)


class Switch(ComponentBase):
    kind: Literal["switch"] = "switch"
    first: str = "a"
    second: str = "b"
    closed: bool = False

    @property
    def terminals(self) -> tuple[str, ...]:
        return (self.first, self.second)


class ContactBase(ComponentBase):
    relay_id: str = Field(pattern=r"^[A-Za-z][A-Za-z0-9_-]*$")
    first: str = "a"
    second: str = "b"

    @property
    def terminals(self) -> tuple[str, ...]:
        return (self.first, self.second)


class NormallyOpenContact(ContactBase):
    kind: Literal["no_contact"] = "no_contact"


class NormallyClosedContact(ContactBase):
    kind: Literal["nc_contact"] = "nc_contact"


class RelayCoil(ComponentBase):
    kind: Literal["relay_coil"] = "relay_coil"
    first: str = "a"
    second: str = "b"
    relay_id: str = Field(pattern=r"^[A-Za-z][A-Za-z0-9_-]*$")

    @property
    def terminals(self) -> tuple[str, ...]:
        return (self.first, self.second)


class Load(ComponentBase):
    kind: Literal["load"] = "load"
    first: str = "a"
    second: str = "b"
    load_type: Literal["lamp", "motor", "buzzer", "generic"] = "lamp"

    @property
    def terminals(self) -> tuple[str, ...]:
        return (self.first, self.second)


class Terminal(ComponentBase):
    kind: Literal["terminal"] = "terminal"
    pin: str = "pin"

    @property
    def terminals(self) -> tuple[str, ...]:
        return (self.pin,)


Component = Annotated[
    Supply | Fuse | Switch | NormallyOpenContact | NormallyClosedContact | RelayCoil | Load | Terminal,
    Field(discriminator="kind"),
]


class WireConnection(StrictModel):
    first: str = Field(pattern=r"^[A-Za-z][A-Za-z0-9_-]*\.[A-Za-z][A-Za-z0-9_-]*$")
    second: str = Field(pattern=r"^[A-Za-z][A-Za-z0-9_-]*\.[A-Za-z][A-Za-z0-9_-]*$")

    @model_validator(mode="after")
    def distinct_endpoints(self) -> "WireConnection":
        if self.first == self.second:
            raise ValueError("A wire must connect two distinct terminals")
        return self


class Circuit(StrictModel):
    id: str = Field(pattern=r"^[A-Za-z][A-Za-z0-9_-]*$")
    components: tuple[Component, ...] = Field(min_length=2)
    wires: tuple[WireConnection, ...] = Field(min_length=1)

    @model_validator(mode="after")
    def validate_topology(self) -> "Circuit":
        ids = [component.id for component in self.components]
        if len(set(ids)) != len(ids):
            raise ValueError("Component identifiers must be unique")

        supplies = [component for component in self.components if isinstance(component, Supply)]
        if len(supplies) != 1:
            raise ValueError("A circuit must contain exactly one supply")

        terminals = {
            f"{component.id}.{terminal}"
            for component in self.components
            for terminal in component.terminals
        }
        connected: set[str] = set()
        wire_pairs: set[frozenset[str]] = set()
        for wire in self.wires:
            if wire.first not in terminals or wire.second not in terminals:
                raise ValueError(f"Wire references an unknown terminal: {wire}")
            pair = frozenset((wire.first, wire.second))
            if pair in wire_pairs:
                raise ValueError(f"Duplicate wire connection: {wire}")
            wire_pairs.add(pair)
            connected.update((wire.first, wire.second))

        wire_adjacency: dict[str, set[str]] = {terminal: set() for terminal in terminals}
        for wire in self.wires:
            wire_adjacency[wire.first].add(wire.second)
            wire_adjacency[wire.second].add(wire.first)
        supply = supplies[0]
        positive = f"{supply.id}.{supply.positive}"
        negative = f"{supply.id}.{supply.negative}"
        wire_frontier = [positive]
        wire_reachable = {positive}
        while wire_frontier:
            current = wire_frontier.pop()
            for neighbor in wire_adjacency[current] - wire_reachable:
                wire_reachable.add(neighbor)
                wire_frontier.append(neighbor)
        if negative in wire_reachable:
            raise ValueError("Supply terminals are shorted by wire connections")

        for component in self.components:
            if isinstance(component, (Load, RelayCoil)):
                first_t = f"{component.id}.{component.terminals[0]}"
                second_t = f"{component.id}.{component.terminals[1]}"
                seen_wire = {first_t}
                queue = [first_t]
                while queue:
                    node = queue.pop()
                    for nxt in wire_adjacency[node] - seen_wire:
                        seen_wire.add(nxt)
                        queue.append(nxt)
                if second_t in seen_wire:
                    raise ValueError(
                        f"Component {component.id} terminals are shorted by wire connections"
                    )

        unconnected = sorted(terminals - connected)
        if unconnected:
            raise ValueError(f"Every terminal must be wired; unconnected: {', '.join(unconnected)}")

        relay_ids = {
            component.relay_id
            for component in self.components
            if isinstance(component, RelayCoil)
        }
        if len(relay_ids) != sum(
            isinstance(component, RelayCoil) for component in self.components
        ):
            raise ValueError("Relay identifiers must be unique")
        for component in self.components:
            if isinstance(component, (NormallyOpenContact, NormallyClosedContact)):
                if component.relay_id not in relay_ids:
                    raise ValueError(
                        f"Contact {component.id} references unknown relay {component.relay_id}"
                    )

        # With all contacts treated as potentially closed, the physical circuit
        # must form one connected network. State-dependent openings are valid.
        adjacency: dict[str, set[str]] = {terminal: set() for terminal in terminals}
        for wire in self.wires:
            adjacency[wire.first].add(wire.second)
            adjacency[wire.second].add(wire.first)
        for component in self.components:
            if len(component.terminals) == 2 and not isinstance(component, Supply):
                first = f"{component.id}.{component.terminals[0]}"
                second = f"{component.id}.{component.terminals[1]}"
                adjacency[first].add(second)
                adjacency[second].add(first)
        start = next(iter(terminals))
        visited = {start}
        frontier = [start]
        while frontier:
            current = frontier.pop()
            for neighbor in adjacency[current] - visited:
                visited.add(neighbor)
                frontier.append(neighbor)
        if visited != terminals:
            raise ValueError("Circuit topology contains disconnected components")

        return self

    @property
    def supply(self) -> Supply:
        return next(component for component in self.components if isinstance(component, Supply))
