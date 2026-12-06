import pytest
from pydantic import ValidationError

from relaytrace.schema import Circuit
from relaytrace.solver import solve_circuit, validate_circuit


def basic_circuit(*, closed: bool = True) -> Circuit:
    return Circuit.model_validate(
        {
            "id": "basic",
            "components": [
                {"id": "supply", "kind": "supply"},
                {"id": "fuse", "kind": "fuse"},
                {"id": "switch", "kind": "switch", "closed": closed},
                {"id": "lamp", "kind": "load"},
            ],
            "wires": [
                {"first": "supply.positive", "second": "fuse.in"},
                {"first": "fuse.out", "second": "switch.a"},
                {"first": "switch.b", "second": "lamp.a"},
                {"first": "lamp.b", "second": "supply.negative"},
            ],
        }
    )


def test_closed_loop_energizes_load_and_lists_path():
    solution = solve_circuit(basic_circuit())
    assert solution.energized_loads == ("lamp",)
    assert solution.active_paths == (("fuse", "switch", "lamp"),)
    assert solution.energized_components == ("fuse", "lamp", "switch")


def test_open_switch_prevents_load_energization():
    solution = solve_circuit(basic_circuit(closed=False))
    assert solution.energized_loads == ()
    assert solution.active_paths == ()


def test_open_fault_effect_identifies_disabled_load():
    solution = solve_circuit(basic_circuit())
    effects = {effect.component_id: effect.disabled_loads for effect in solution.fault_effects}
    assert effects["fuse"] == ("lamp",)
    assert effects["lamp"] == ("lamp",)
    assert effects["supply"] == ("lamp",)
    assert effects["fuse"] == ("lamp",)


def test_parallel_branch_keeps_load_active_when_other_branch_fails():
    circuit = Circuit.model_validate(
        {
            "id": "parallel",
            "components": [
                {"id": "supply", "kind": "supply"},
                {"id": "fuse1", "kind": "fuse"},
                {"id": "lamp1", "kind": "load"},
                {"id": "fuse2", "kind": "fuse"},
                {"id": "lamp2", "kind": "load"},
            ],
            "wires": [
                {"first": "supply.positive", "second": "fuse1.in"},
                {"first": "fuse1.out", "second": "lamp1.a"},
                {"first": "lamp1.b", "second": "supply.negative"},
                {"first": "supply.positive", "second": "fuse2.in"},
                {"first": "fuse2.out", "second": "lamp2.a"},
                {"first": "lamp2.b", "second": "supply.negative"},
            ],
        }
    )
    solution = solve_circuit(circuit)
    assert solution.energized_loads == ("lamp1", "lamp2")
    assert solution.active_paths == (
        ("fuse1", "lamp1"),
        ("fuse2", "lamp2"),
    )
    effects = {effect.component_id: effect.disabled_loads for effect in solution.fault_effects}
    assert effects["fuse1"] == ("lamp1",)
    assert effects["fuse2"] == ("lamp2",)


def test_relay_contact_state_is_derived_from_coil_continuity():
    circuit = Circuit.model_validate(
        {
            "id": "relay",
            "components": [
                {"id": "supply", "kind": "supply"},
                {"id": "coil", "kind": "relay_coil", "relay_id": "K1"},
                {"id": "contact", "kind": "no_contact", "relay_id": "K1"},
                {"id": "lamp", "kind": "load"},
            ],
            "wires": [
                {"first": "supply.positive", "second": "coil.a"},
                {"first": "coil.b", "second": "supply.negative"},
                {"first": "supply.positive", "second": "contact.a"},
                {"first": "contact.b", "second": "lamp.a"},
                {"first": "lamp.b", "second": "supply.negative"},
            ],
        }
    )
    solution = solve_circuit(circuit)
    assert dict(solution.relay_states) == {"K1": True}
    assert solution.energized_loads == ("lamp",)


def test_normally_closed_contact_opens_when_its_relay_is_energized():
    from relaytrace.factory import generate_scenario

    energized = generate_scenario(21, control_closed=True, contact_kind="nc_contact")
    deenergized = generate_scenario(21, control_closed=False, contact_kind="nc_contact")
    assert dict(energized.solution.relay_states) == {"K1": True}
    assert energized.solution.energized_loads == ()
    assert dict(deenergized.solution.relay_states) == {"K1": False}
    assert deenergized.solution.energized_loads == ("H1",)


def test_terminal_open_fault_disconnects_downstream_loads():
    from relaytrace.factory import generate_scenario

    scenario = generate_scenario(21, control_closed=True, contact_kind="no_contact")
    effects = {effect.component_id: effect.disabled_loads for effect in scenario.solution.fault_effects}
    assert effects["XT1"] == ("H1",)


def test_relay_logic_oscillation_is_rejected_as_ambiguous():
    circuit = Circuit.model_validate(
        {
            "id": "oscillating",
            "components": [
                {"id": "supply", "kind": "supply"},
                {"id": "contact", "kind": "nc_contact", "relay_id": "K1"},
                {"id": "coil", "kind": "relay_coil", "relay_id": "K1"},
            ],
            "wires": [
                {"first": "supply.positive", "second": "contact.a"},
                {"first": "contact.b", "second": "coil.a"},
                {"first": "coil.b", "second": "supply.negative"},
            ],
        }
    )
    with pytest.raises(ValueError, match="oscillates"):
        solve_circuit(circuit)


def test_invalid_topology_and_unknown_relay_are_rejected():
    data = {
        "id": "bad",
        "components": [
            {"id": "supply", "kind": "supply"},
            {"id": "contact", "kind": "no_contact", "relay_id": "missing"},
        ],
        "wires": [
            {"first": "supply.positive", "second": "contact.a"},
            {"first": "supply.negative", "second": "contact.b"},
        ],
    }
    with pytest.raises(ValidationError, match="unknown relay"):
        Circuit.model_validate(data)


def test_unwired_terminal_is_rejected():
    with pytest.raises(ValidationError, match="unconnected"):
        Circuit.model_validate(
            {
                "id": "bad",
                "components": [
                    {"id": "supply", "kind": "supply"},
                    {"id": "lamp", "kind": "load"},
                ],
                "wires": [{"first": "supply.positive", "second": "lamp.a"}],
            }
        )


def test_duplicate_terminal_names_are_rejected():
    with pytest.raises(ValidationError, match="duplicate terminal names"):
        Circuit.model_validate(
            {
                "id": "bad",
                "components": [
                    {"id": "supply", "kind": "supply"},
                    {"id": "switch", "kind": "switch", "first": "same", "second": "same"},
                ],
                "wires": [
                    {"first": "supply.positive", "second": "switch.same"},
                    {"first": "supply.negative", "second": "switch.same"},
                ],
            }
        )


def test_supply_wire_short_is_rejected():
    with pytest.raises(ValidationError, match="shorted"):
        Circuit.model_validate(
            {
                "id": "short",
                "components": [
                    {"id": "supply", "kind": "supply"},
                    {"id": "lamp", "kind": "load"},
                ],
                "wires": [
                    {"first": "supply.positive", "second": "supply.negative"},
                    {"first": "supply.positive", "second": "lamp.a"},
                    {"first": "supply.negative", "second": "lamp.b"},
                ],
            }
        )


def test_dangling_loop_attached_at_single_node_is_not_energized():
    """Components in a dead-end cycle attached at one node have 0V across them."""
    circuit = Circuit.model_validate(
        {
            "id": "dangling_loop",
            "components": [
                {"id": "supply", "kind": "supply"},
                {"id": "S1", "kind": "switch", "closed": True},
                {"id": "N1", "kind": "terminal"},
                {"id": "H1", "kind": "load"},
                {"id": "S2", "kind": "switch", "closed": True},
                {"id": "H2", "kind": "load"},
            ],
            "wires": [
                {"first": "supply.positive", "second": "S1.a"},
                {"first": "S1.b", "second": "N1.pin"},
                {"first": "N1.pin", "second": "H1.a"},
                {"first": "H1.b", "second": "supply.negative"},
                # Dangling loop attached only to N1.pin
                {"first": "N1.pin", "second": "S2.a"},
                {"first": "S2.b", "second": "H2.a"},
                {"first": "H2.b", "second": "N1.pin"},
            ],
        }
    )
    solution = solve_circuit(circuit)
    assert solution.energized_loads == ("H1",)
    assert solution.energized_components == ("H1", "S1")
    assert solution.active_paths == (("S1", "H1"),)


def test_parallel_switches_enumerate_all_simple_active_paths():
    circuit = Circuit.model_validate(
        {
            "id": "parallel_switches",
            "components": [
                {"id": "supply", "kind": "supply"},
                {"id": "F1", "kind": "fuse"},
                {"id": "S1", "kind": "switch", "closed": True},
                {"id": "S2", "kind": "switch", "closed": True},
                {"id": "H1", "kind": "load"},
            ],
            "wires": [
                {"first": "supply.positive", "second": "F1.in"},
                {"first": "F1.out", "second": "S1.a"},
                {"first": "F1.out", "second": "S2.a"},
                {"first": "S1.b", "second": "H1.a"},
                {"first": "S2.b", "second": "H1.a"},
                {"first": "H1.b", "second": "supply.negative"},
            ],
        }
    )
    solution = solve_circuit(circuit)
    assert solution.energized_loads == ("H1",)
    assert solution.active_paths == (("F1", "S1", "H1"), ("F1", "S2", "H1"))


def test_two_stage_relay_cascade_converges_and_propagates_faults():
    circuit = Circuit.model_validate(
        {
            "id": "cascade",
            "components": [
                {"id": "supply", "kind": "supply"},
                {"id": "S1", "kind": "switch", "closed": True},
                {"id": "K1", "kind": "relay_coil", "relay_id": "K1"},
                {"id": "K1C", "kind": "no_contact", "relay_id": "K1"},
                {"id": "K2", "kind": "relay_coil", "relay_id": "K2"},
                {"id": "K2C", "kind": "no_contact", "relay_id": "K2"},
                {"id": "H1", "kind": "load"},
            ],
            "wires": [
                {"first": "supply.positive", "second": "S1.a"},
                {"first": "S1.b", "second": "K1.a"},
                {"first": "K1.b", "second": "supply.negative"},
                {"first": "supply.positive", "second": "K1C.a"},
                {"first": "K1C.b", "second": "K2.a"},
                {"first": "K2.b", "second": "supply.negative"},
                {"first": "supply.positive", "second": "K2C.a"},
                {"first": "K2C.b", "second": "H1.a"},
                {"first": "H1.b", "second": "supply.negative"},
            ],
        }
    )
    solution = solve_circuit(circuit)
    assert dict(solution.relay_states) == {"K1": True, "K2": True}
    assert solution.energized_loads == ("H1",)
    effects = {e.component_id: e for e in solution.fault_effects}
    assert effects["S1"].disabled_loads == ("H1",)
    assert effects["S1"].disabled_relays == ("K1", "K2")
    assert effects["K2C"].disabled_loads == ("H1",)
    assert effects["K2C"].disabled_relays == ()


def test_zero_load_short_circuit_is_rejected_by_solver_and_validator():
    circuit = Circuit.model_validate(
        {
            "id": "dead_short",
            "components": [
                {"id": "supply", "kind": "supply"},
                {"id": "F1", "kind": "fuse"},
                {"id": "S1", "kind": "switch", "closed": True},
                {"id": "H1", "kind": "load"},
            ],
            "wires": [
                {"first": "supply.positive", "second": "F1.in"},
                {"first": "F1.out", "second": "S1.a"},
                {"first": "S1.b", "second": "supply.negative"},
                {"first": "F1.out", "second": "H1.a"},
                {"first": "H1.b", "second": "supply.negative"},
            ],
        }
    )
    with pytest.raises(ValueError, match="short-circuit"):
        solve_circuit(circuit)
    report = validate_circuit(circuit)
    assert report["no_short_circuit"] is False
    assert report["solver_converged"] is False


def test_bypassed_load_is_not_energized():
    circuit = Circuit.model_validate(
        {
            "id": "bypass",
            "components": [
                {"id": "supply", "kind": "supply"},
                {"id": "H2", "kind": "load"},
                {"id": "H1", "kind": "load"},
                {"id": "S_bypass", "kind": "switch", "closed": True},
            ],
            "wires": [
                {"first": "supply.positive", "second": "H2.a"},
                {"first": "H2.b", "second": "H1.a"},
                {"first": "H2.b", "second": "S_bypass.a"},
                {"first": "H1.b", "second": "S_bypass.b"},
                {"first": "H1.b", "second": "supply.negative"},
            ],
        }
    )
    solution = solve_circuit(circuit)
    assert solution.energized_loads == ("H2",)
    assert "H1" not in solution.energized_components


def test_load_wire_short_is_rejected_by_schema():
    with pytest.raises(ValidationError, match="shorted"):
        Circuit.model_validate(
            {
                "id": "load_short",
                "components": [
                    {"id": "supply", "kind": "supply"},
                    {"id": "H1", "kind": "load"},
                ],
                "wires": [
                    {"first": "supply.positive", "second": "H1.a"},
                    {"first": "H1.a", "second": "H1.b"},
                    {"first": "H1.b", "second": "supply.negative"},
                ],
            }
        )
