import json

from relaytrace.factory import create_task, generate_scenario, generate_task_set
from relaytrace.renderer import RenderOptions, render_png, render_svg, validate_svg
from relaytrace.schema import Circuit
from relaytrace.solver import solve_circuit


def test_seeded_scenarios_and_task_sets_are_reproducible():
    first = generate_task_set(7331, 10)
    second = generate_task_set(7331, 10)
    assert [task.task_id for task in first] == [task.task_id for task in second]
    assert [
        task.scenario.circuit.model_dump(mode="json") for task in first
    ] == [
        task.scenario.circuit.model_dump(mode="json") for task in second
    ]
    assert [task.reference_answer for task in first] == [
        task.reference_answer for task in second
    ]
    assert {task.family for task in first} == {
        "connectivity",
        "contact_interpretation",
        "circuit_state",
        "fault_localization",
        "counterfactual",
    }


def test_counterfactual_pair_has_one_electrically_meaningful_change():
    task = create_task(901, "counterfactual")
    assert task.paired_scenario is not None
    first = {
        component["id"]: component
        for component in task.scenario.circuit.model_dump(mode="json")["components"]
    }
    second = {
        component["id"]: component
        for component in task.paired_scenario.circuit.model_dump(mode="json")["components"]
    }
    changes = [
        (component_id, key)
        for component_id in first
        for key in first[component_id]
        if first[component_id][key] != second[component_id][key]
    ]
    assert changes == [("S1", "closed")]
    assert task.scenario.solution.energized_loads != task.paired_scenario.solution.energized_loads
    assert task.reference_answer["answer"] in ("A", "B")


def test_layout_variants_change_drawing_not_circuit_meaning():
    scenario = generate_scenario(120)
    standard = render_svg(scenario, RenderOptions(layout="ladder"))
    alternate = render_svg(scenario, RenderOptions(layout="ladder_reversed"))
    assert standard != alternate
    assert solve_circuit(scenario.circuit) == scenario.solution
    assert validate_svg(standard)
    assert validate_svg(alternate)
    nema = render_svg(scenario, RenderOptions(symbol_style="nema"))
    assert nema != standard


def test_svg_has_crossing_and_junction_conventions_and_valid_root():
    svg = render_svg(generate_scenario(121))
    assert "crossing: no connection" in svg
    assert "junction" in svg
    assert validate_svg(svg)
    assert not validate_svg("<svg>")


def test_png_rasterization_and_seeded_scan_artifacts_are_deterministic():
    scenario = generate_scenario(122)
    options = RenderOptions(width=700, row_height=105, scan_artifacts=True, seed=992)
    first = render_png(scenario, options)
    second = render_png(scenario, options)
    assert first.startswith(b"\x89PNG\r\n\x1a\n")
    assert first == second
    clean = render_png(
        scenario,
        RenderOptions(width=700, row_height=105, scan_artifacts=False, seed=992),
    )
    assert first != clean

