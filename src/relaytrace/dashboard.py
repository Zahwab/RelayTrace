"""Streamlit workbench for generating and evaluating visual tasks."""

from __future__ import annotations

import json
from pathlib import Path

from relaytrace.adapters import MockAdapter, OpenAICompatibleVisionAdapter
from relaytrace.factory import BenchmarkTask, generate_task_set
from relaytrace.packages import save_task_package
from relaytrace.renderer import RenderOptions, render_png
from relaytrace.scoring import answer_is_correct, score_predictions

_FAMILIES = (
    "connectivity",
    "contact_interpretation",
    "circuit_state",
    "fault_localization",
    "counterfactual",
)

_DASHBOARD_CSS = """
<style>
:root {
  --canvas: #f6f8f6;
  --paper: #ffffff;
  --ink: #1b2b35;
  --muted: #60717a;
  --line: #dce4e0;
  --blue: #285db5;
  --blue-dark: #1e478e;
  --orange: #b65b35;
  --green: #2e745b;
}

.stApp {
  background:
    linear-gradient(90deg, rgba(27, 43, 53, .022) 1px, transparent 1px),
    linear-gradient(rgba(27, 43, 53, .022) 1px, transparent 1px),
    var(--canvas);
  background-size: 36px 36px;
  color: var(--ink);
  font-family: 'Bahnschrift', 'Segoe UI', sans-serif;
}
[data-testid="stHeader"] { background: transparent; }
[data-testid="stToolbar"] { right: 1.5rem; }
.block-container { max-width: 1320px; padding-top: 1.7rem; padding-bottom: 4rem; }

.rt-masthead {
  position: relative;
  display: flex;
  align-items: flex-end;
  justify-content: space-between;
  gap: 2rem;
  overflow: hidden;
  padding: 1.7rem 2rem;
  border: 1px solid var(--line);
  border-top: 3px solid var(--blue);
  border-radius: 5px;
  background: var(--paper);
  box-shadow: 0 8px 26px rgba(27, 43, 53, .045);
}
.rt-masthead:after {
  content: "";
  position: absolute;
  width: 270px;
  height: 270px;
  top: -190px;
  right: 11%;
  border: 1px solid rgba(40, 93, 181, .13);
  border-radius: 50%;
  box-shadow: 0 0 0 28px rgba(40, 93, 181, .025), 0 0 0 56px rgba(40, 93, 181, .02);
  pointer-events: none;
}
.rt-brandline, .rt-overline, .rt-stamp, .rt-step {
  font-family: 'Cascadia Code', Consolas, monospace;
  text-transform: uppercase;
  letter-spacing: .1em;
}
.rt-brandline {
  display: flex;
  align-items: center;
  gap: .6rem;
  margin-bottom: .65rem;
  color: var(--blue);
  font-size: .67rem;
}
.rt-mark {
  display: inline-block;
  width: 12px;
  height: 12px;
  border: 2px solid var(--orange);
  transform: rotate(45deg);
}
.rt-masthead h1 {
  margin: 0;
  color: var(--ink);
  font-family: 'Baskerville Old Face', 'Palatino Linotype', 'Book Antiqua', serif;
  font-size: clamp(2.4rem, 5vw, 3.8rem);
  font-weight: 500;
  letter-spacing: -.045em;
  line-height: .98;
}
.rt-deck {
  max-width: 580px;
  margin: .75rem 0 0;
  color: var(--muted);
  font-size: .94rem;
  line-height: 1.55;
}
.rt-stamp {
  z-index: 1;
  flex: none;
  color: var(--muted);
  font-size: .64rem;
  text-align: right;
  line-height: 1.9;
}
.rt-stamp strong { color: var(--green); font-weight: 500; }
.rt-safety {
  margin: 0 0 1.6rem;
  padding: .65rem 1rem;
  border: 1px solid var(--line);
  border-top: 0;
  border-radius: 0 0 4px 4px;
  background: rgba(255, 255, 255, .86);
  color: var(--muted);
  font-size: .77rem;
}
.rt-safety b { color: var(--orange); font-weight: 700; }
.rt-panel {
  padding: 1rem 1.1rem;
  border: 1px solid var(--line);
  border-radius: 4px;
  background: var(--paper);
}
.rt-step { color: var(--blue); font-size: .65rem; }
.rt-step-title { margin: .2rem 0 .35rem; font-size: 1rem; font-weight: 700; }
.rt-step-copy { margin: 0; color: var(--muted); font-size: .84rem; line-height: 1.5; }

[data-testid="stTabs"] [role="tablist"] {
  gap: .25rem;
  border-bottom: 1px solid #cbd6d1;
}
[data-testid="stTabs"] button[role="tab"] {
  height: 3.15rem;
  padding: 0 .9rem;
  color: var(--muted);
  font-family: 'Cascadia Code', Consolas, monospace;
  font-size: .7rem;
}
[data-testid="stTabs"] button[role="tab"][aria-selected="true"] {
  color: var(--blue-dark);
  border-bottom: 2px solid var(--blue);
}
[data-testid="stTabs"] button[role="tab"]:hover { color: var(--orange); }
h2, h3 {
  color: var(--ink);
  font-family: 'Baskerville Old Face', 'Palatino Linotype', 'Book Antiqua', serif !important;
  font-weight: 500 !important;
  letter-spacing: -.025em;
}
h2 { font-size: 2rem !important; }
h3 { font-size: 1.4rem !important; }
[data-testid="stWidgetLabel"] p { color: var(--ink); font-size: .84rem; font-weight: 600; }
[data-baseweb="input"], [data-baseweb="select"] > div, [data-baseweb="textarea"] {
  border-color: #c6d2cc;
  border-radius: 4px;
  background: var(--paper);
}
[data-baseweb="input"]:focus-within, [data-baseweb="select"] > div:focus-within {
  border-color: var(--blue);
  box-shadow: 0 0 0 1px var(--blue);
}
[data-testid="stNumberInput"] input { font-family: 'Cascadia Code', Consolas, monospace; }
[data-testid="stButton"] button, [data-testid="stDownloadButton"] button {
  min-height: 2.7rem;
  border: 1px solid var(--blue);
  border-radius: 3px;
  background: var(--blue);
  color: white;
  font-weight: 700;
  transition: transform .16s ease, box-shadow .16s ease, background .16s ease;
}
[data-testid="stButton"] button:hover, [data-testid="stDownloadButton"] button:hover {
  border-color: var(--blue-dark);
  background: var(--blue-dark);
  color: white;
  box-shadow: 0 5px 14px rgba(40, 93, 181, .16);
  transform: translateY(-1px);
}
[data-testid="stButton"] button:disabled {
  border-color: #c6d2cc;
  background: #e8eeea;
  color: #788781;
}
[data-testid="stMetric"] {
  padding: .9rem 1rem;
  border: 1px solid var(--line);
  border-radius: 4px;
  background: var(--paper);
}
[data-testid="stMetricLabel"] p {
  color: var(--muted);
  font-family: 'Cascadia Code', Consolas, monospace;
  font-size: .64rem;
  letter-spacing: .06em;
  text-transform: uppercase;
}
[data-testid="stMetricValue"] { color: var(--ink); }
[data-testid="stAlert"] { border-radius: 4px; background: var(--paper); }
[data-testid="stCode"] { border: 1px solid var(--line); border-radius: 4px; }
[data-testid="stDataFrame"] { border: 1px solid var(--line); border-radius: 4px; }

@media (max-width: 760px) {
  .block-container { padding: 1rem 1rem 3rem; }
  .rt-masthead { align-items: flex-start; flex-direction: column; padding: 1.35rem; }
  .rt-stamp { text-align: left; }
  [data-testid="stTabs"] button[role="tab"] { padding: 0 .38rem; font-size: .61rem; }
}
</style>
"""


def _read_model_images(task: BenchmarkTask) -> list[bytes]:
    scenarios = [task.scenario]
    if task.paired_scenario is not None:
        scenarios.append(task.paired_scenario)
    return [
        render_png(scenario, RenderOptions(seed=scenario.seed))
        for scenario in scenarios
    ]


def _generate_and_save(seed: int, count: int) -> tuple[list[BenchmarkTask], Path]:
    tasks = generate_task_set(seed, count)
    root = Path("data/generated")
    for task in tasks:
        save_task_package(task, root)
    return tasks, root


def _percent(value: float | None) -> str:
    return f"{value:.0%}" if value is not None else "—"


def run() -> None:
    import streamlit as st

    st.set_page_config(
        page_title="RelayTrace | Visual Task Factory",
        page_icon="◇",
        layout="wide",
        initial_sidebar_state="collapsed",
    )
    st.markdown(_DASHBOARD_CSS, unsafe_allow_html=True)
    tasks: list[BenchmarkTask] = st.session_state.get("tasks", [])
    predictions: dict[str, dict[str, object]] = st.session_state.get("predictions", {})

    st.markdown(
        """
        <header class="rt-masthead">
          <div>
            <div class="rt-brandline"><span class="rt-mark"></span> Visual Task Factory / Evaluation workbench</div>
            <h1>RelayTrace</h1>
            <p class="rt-deck">Build reproducible visual benchmarks, inspect model-facing schematics, and measure answers against private circuit evidence.</p>
          </div>
          <div class="rt-stamp"><strong>BENCHMARK CONSOLE</strong><br>DETERMINISTIC TASKS &nbsp;·&nbsp; PRIVATE EVIDENCE</div>
        </header>
        <div class="rt-safety"><b>SAFETY NOTE</b> &nbsp; Evaluation tooling for low-voltage control schematics. Not a certified electrical safety tool.</div>
        """,
        unsafe_allow_html=True,
    )

    tabs = st.tabs(
        [
            "01 · Task Factory",
            "02 · Visual Explorer",
            "03 · Model Arena",
            "04 · Results",
            "05 · Evidence Lab",
        ]
    )

    with tabs[0]:
        st.subheader("Build a task set")
        st.caption("Start with a ready-made demo batch or set your own seed and size.")
        with st.container(border=True):
            settings, overview = st.columns([1.1, 1])
            with settings:
                seed = st.number_input("Generation seed", value=2407, step=1)
                count = st.number_input("Number of tasks", min_value=1, max_value=100, value=10)
                custom_generate = st.button(
                    "Generate custom task set",
                    type="primary",
                    use_container_width=True,
                )
            with overview:
                st.markdown("#### What gets generated")
                st.markdown(
                    "A balanced, deterministic mix of **five task families**. Each task includes "
                    "a rendered schematic and question for the model, plus separate private "
                    "ground truth for scoring."
                )
                st.caption("Demo preset · seed 2407 · 10 tasks · 2 per family")
                demo_generate = st.button(
                    "Load 10-task demo batch",
                    use_container_width=True,
                )

        if custom_generate or demo_generate:
            selected_seed, selected_count = (2407, 10) if demo_generate else (int(seed), int(count))
            tasks, root = _generate_and_save(selected_seed, selected_count)
            st.session_state["tasks"] = tasks
            st.session_state["predictions"] = {}
            st.session_state.pop("adapter_name", None)
            st.session_state.pop("adapter_is_mock", None)
            st.success(
                f"Created {len(tasks)} tasks with seed {selected_seed}. Packages saved under {root.resolve()}."
            )

        st.markdown("#### Demo walkthrough")
        walk_col1, walk_col2, walk_col3 = st.columns(3)
        walkthrough = (
            (walk_col1, "00:00–01:00", "Generate", "Load the demo batch and review its seed, size, and family mix."),
            (walk_col2, "01:00–02:00", "Inspect", "Open a task to show the model-facing question and schematic image."),
            (walk_col3, "02:00–03:30", "Evaluate", "Run the local mock adapter, inspect the clearly labeled results, then open private evidence."),
        )
        for column, time, title, copy in walkthrough:
            with column:
                st.markdown(
                    f'<div class="rt-panel"><div class="rt-step">{time}</div>'
                    f'<div class="rt-step-title">{title}</div><p class="rt-step-copy">{copy}</p></div>',
                    unsafe_allow_html=True,
                )

        if tasks:
            st.markdown("#### Current batch")
            metric_columns = st.columns(3)
            metric_columns[0].metric("Tasks ready", len(tasks))
            metric_columns[1].metric("Scenario families", len({task.family for task in tasks}))
            metric_columns[2].metric("Predictions", len(predictions))
            family_rows = [
                {"Family": family.replace("_", " ").title(), "Tasks": sum(task.family == family for task in tasks)}
                for family in _FAMILIES
                if any(task.family == family for task in tasks)
            ]
            st.dataframe(family_rows, hide_index=True, width="stretch")
            model_manifest = [
                {"task_id": task.task_id, "family": task.family, "question": task.question}
                for task in tasks
            ]
            st.download_button(
                "Download model-facing manifest",
                data=json.dumps(model_manifest, indent=2),
                file_name="relaytrace-model-manifest.json",
                mime="application/json",
            )
            st.caption("Package storage · data/generated/<opaque-task-id>/")
        else:
            st.info("No batch loaded yet. Use the demo preset to start a guided walkthrough.")

    with tabs[1]:
        st.subheader("Visual task explorer")
        st.caption("Inspect exactly what is sent to a model: diagram image(s) and a question, without the answer key.")
        if not tasks:
            st.info("Generate a task set first in Task Factory.")
        else:
            task_by_id = {task.task_id: task for task in tasks}
            selected_id = st.selectbox(
                "Select task",
                list(task_by_id),
                format_func=lambda task_id: f"{task_by_id[task_id].family.replace('_', ' ').title()} · {task_id}",
            )
            selected = task_by_id[selected_id]
            detail, preview = st.columns([.85, 1.5])
            with detail:
                st.markdown("#### Model prompt")
                st.markdown(f'<div class="rt-panel">{selected.question}</div>', unsafe_allow_html=True)
                st.markdown("#### Task details")
                st.write(f"**Family:** {selected.family.replace('_', ' ').title()}")
                st.write(f"**Opaque task ID:** `{selected.task_id}`")
                st.write(f"**Seed:** `{selected.scenario.seed}`")
                st.caption("Reference answers and circuit specification are intentionally excluded here.")
            images = _read_model_images(selected)
            with preview:
                image_columns = st.columns(len(images))
                for index, (column, image) in enumerate(zip(image_columns, images)):
                    label = f"Diagram {chr(65 + index)}" if len(images) > 1 else "Generated circuit schematic"
                    column.image(image, caption=label, width="stretch")
                    column.download_button(
                        f"Download {chr(65 + index) if len(images) > 1 else 'schematic'}",
                        data=image,
                        file_name=f"{selected.task_id}_{chr(97 + index)}.png" if len(images) > 1 else f"{selected.task_id}.png",
                        mime="image/png",
                        key=f"download_{selected.task_id}_{index}",
                    )

    with tabs[2]:
        st.subheader("Model arena")
        st.caption("Adapters receive diagram PNG bytes and the task question only.")
        adapter_choice = st.radio(
            "Choose an adapter",
            ["Mock (local demo)", "Configured vision API"],
            horizontal=True,
        )
        if adapter_choice == "Mock (local demo)":
            st.warning("The mock adapter demonstrates the evaluation pipeline only. Its output is not benchmark evidence.")
        else:
            st.info("The configured adapter uses RELAYTRACE_API_URL, RELAYTRACE_API_KEY, and RELAYTRACE_MODEL from the deployment environment.")
            st.warning("Real API calls may incur provider charges. The API key is read from the server environment and is never shown here.")

        if tasks:
            st.markdown(f"Ready to evaluate **{len(tasks)} tasks** using the selected adapter.")
        else:
            st.info("Generate a task set before running an adapter.")
        run_adapter = st.button("Run adapter across batch", type="primary", disabled=not tasks)

        if run_adapter:
            try:
                from streamlit.errors import StreamlitSecretNotFoundError

                if adapter_choice == "Mock (local demo)":
                    adapter = MockAdapter()
                else:
                    try:
                        secret_names = (
                            "RELAYTRACE_API_URL",
                            "RELAYTRACE_API_KEY",
                            "RELAYTRACE_MODEL",
                        )
                        secrets = {
                            name: st.secrets[name]
                            for name in secret_names
                            if name in st.secrets
                        }
                    except StreamlitSecretNotFoundError:
                        secrets = {}
                    adapter = OpenAICompatibleVisionAdapter.from_env(secrets)
                current: dict[str, dict[str, object]] = {}
                progress = st.progress(0)
                for index, task in enumerate(tasks):
                    current[task.task_id] = adapter.predict(_read_model_images(task), task.question)
                    progress.progress((index + 1) / len(tasks))
            except (OSError, RuntimeError, ValueError) as error:
                st.error(f"Adapter run failed: {error}")
            else:
                st.session_state["predictions"] = current
                st.session_state["adapter_name"] = adapter.name
                st.session_state["adapter_is_mock"] = adapter.is_mock
                st.success(f"Completed {len(current)} calls using {adapter.name}.")

    with tabs[3]:
        st.subheader("Evaluation results")
        if predictions and tasks:
            summary = score_predictions(tasks, predictions)
            is_mock = st.session_state.get("adapter_is_mock", False)
            if is_mock:
                st.warning("Development-only mock output. Do not report these metrics as model benchmark results.")
            st.caption(
                f"Adapter · {st.session_state.get('adapter_name', 'unknown')} "
                f"· Evaluated tasks · {summary.evaluated_tasks}"
            )
            metric_columns = st.columns(4)
            metric_columns[0].metric("Answer accuracy", _percent(summary.answer_accuracy))
            metric_columns[1].metric("Active-path accuracy", _percent(summary.active_path_component_accuracy))
            metric_columns[2].metric("Fault localization", _percent(summary.fault_localization_accuracy))
            metric_columns[3].metric("Counterfactual consistency", _percent(summary.counterfactual_consistency))

            family_results = []
            result_rows = []
            for family in _FAMILIES:
                family_tasks = [task for task in tasks if task.family == family and task.task_id in predictions]
                if family_tasks:
                    correct = sum(answer_is_correct(task.reference_answer, predictions[task.task_id]) for task in family_tasks)
                    family_results.append(
                        {
                            "Family": family.replace("_", " ").title(),
                            "Correct": correct,
                            "Evaluated": len(family_tasks),
                            "Accuracy": _percent(correct / len(family_tasks)),
                        }
                    )
            for task in tasks:
                prediction = predictions.get(task.task_id)
                if prediction is None:
                    continue
                answer = prediction.get("answer", str(prediction)) if isinstance(prediction, dict) else str(prediction)
                result_rows.append(
                    {
                        "Task ID": task.task_id,
                        "Family": task.family.replace("_", " ").title(),
                        "Model response": str(answer),
                        "Status": "Correct" if answer_is_correct(task.reference_answer, prediction) else "Incorrect",
                    }
                )
            st.markdown("#### Accuracy by task family")
            st.dataframe(family_results, hide_index=True, width="stretch")
            st.markdown("#### Individual responses")
            st.dataframe(result_rows, hide_index=True, width="stretch")
        else:
            st.info("No predictions have been evaluated. Run an adapter after generating a batch.")
            st.caption("Results are never fabricated; metrics appear only after adapter predictions are available.")

    with tabs[4]:
        st.subheader("Private evidence lab")
        st.warning("This tab contains answer keys and circuit specifications. Evidence is not sent to model adapters.")
        if not tasks:
            st.info("Generate a task set first.")
        else:
            task_by_id = {task.task_id: task for task in tasks}
            selected_id = st.selectbox(
                "Choose evidence task",
                list(task_by_id),
                key="evidence_task",
                format_func=lambda task_id: f"{task_by_id[task_id].family.replace('_', ' ').title()} · {task_id}",
            )
            selected = task_by_id[selected_id]
            st.markdown("#### Reference answer")
            st.json(selected.reference_answer)
            st.markdown("#### Circuit specification")
            st.code(
                json.dumps(selected.scenario.circuit.model_dump(mode="json"), indent=2),
                language="json",
            )
            st.markdown("#### Solver reference")
            st.json(selected.scenario.solution.as_reference())
            st.markdown("#### Validation report")
            st.json(selected.scenario.validation_report)
            if selected.paired_scenario is not None:
                with st.expander("Counterfactual diagram B evidence"):
                    st.code(
                        json.dumps(selected.paired_scenario.circuit.model_dump(mode="json"), indent=2),
                        language="json",
                    )
                    st.json(selected.paired_scenario.solution.as_reference())
                    st.json(selected.paired_scenario.validation_report)
