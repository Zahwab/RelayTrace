from relaytrace.factory import (
    _ARCHETYPES,
    create_task,
    generate_scenario,
    generate_task_set,
)
from relaytrace.renderer import RenderOptions, render_png, render_svg, validate_svg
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


def test_all_circuit_archetypes_validate_solve_and_render_cleanly():
    for index, archetype in enumerate(_ARCHETYPES):
        scenario = generate_scenario(500 + index, archetype=archetype)
        assert scenario.validation_report["solver_converged"] is True
        assert scenario.validation_report["no_short_circuit"] is True
        for layout in ("ladder", "ladder_reversed", "horizontal_bus"):
            for style in ("iec", "nema"):
                svg = render_svg(scenario, RenderOptions(layout=layout, symbol_style=style))
                assert validate_svg(svg)
                assert "crossing: no connection" in svg
                assert "junction: connected" in svg


def test_counterfactual_pairs_cover_all_edits_with_single_meaningful_change():
    seen_edits = set()
    for offset in range(4):
        task = create_task(900 + offset, "counterfactual")
        assert task.paired_scenario is not None
        assert task.counterfactual_edit is not None
        seen_edits.add(task.counterfactual_edit)

        dump_a = task.scenario.circuit.model_dump(mode="json")
        dump_b = task.paired_scenario.circuit.model_dump(mode="json")
        first = {c["id"]: c for c in dump_a["components"]}
        second = {c["id"]: c for c in dump_b["components"]}
        comp_changes = [
            (cid, key)
            for cid in first
            for key in first[cid]
            if first[cid][key] != second[cid][key]
        ]
        wires_a = {(w["first"], w["second"]) for w in dump_a["wires"]}
        wires_b = {(w["first"], w["second"]) for w in dump_b["wires"]}
        wire_diff = wires_a.symmetric_difference(wires_b)

        assert len(comp_changes) + len(wire_diff) == 1
        assert task.scenario.solution.energized_loads != task.paired_scenario.solution.energized_loads
        assert task.reference_answer["answer"] in ("A", "B")

    assert seen_edits == {"switch_state", "contact_kind", "fuse_intact", "crossing_vs_junction"}


def test_layout_variants_change_drawing_not_circuit_meaning():
    for archetype in ("relay_control", "parallel_override", "crossed_tap"):
        scenario = generate_scenario(120, archetype=archetype)
        standard = render_svg(scenario, RenderOptions(layout="ladder"))
        reversed_svg = render_svg(scenario, RenderOptions(layout="ladder_reversed"))
        bus_svg = render_svg(scenario, RenderOptions(layout="horizontal_bus"))
        nema_svg = render_svg(scenario, RenderOptions(symbol_style="nema"))
        assert len({standard, reversed_svg, bus_svg, nema_svg}) == 4
        assert solve_circuit(scenario.circuit) == scenario.solution
        for svg in (standard, reversed_svg, bus_svg, nema_svg):
            assert validate_svg(svg)


def test_fault_localization_includes_logical_symptom_and_visual_faults():
    logical_task = create_task(2400, "fault_localization")
    visual_task = create_task(2401, "fault_localization")
    assert logical_task.reference_answer["component_id"] in ("F2", "K1")
    assert visual_task.reference_answer["component_id"] in ("F1", "F2")


def test_png_rasterization_and_seeded_scan_artifacts_are_deterministic():
    scenario = generate_scenario(122)
    options = RenderOptions(width=900, row_height=130, scan_artifacts=True, seed=992)
    first = render_png(scenario, options)
    second = render_png(scenario, options)
    assert first.startswith(b"\x89PNG\r\n\x1a\n")
    assert first == second
    clean = render_png(
        scenario,
        RenderOptions(width=900, row_height=130, scan_artifacts=False, seed=992),
    )
    assert first != clean
