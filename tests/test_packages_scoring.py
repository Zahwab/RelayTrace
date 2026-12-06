import json
from pathlib import Path

from PIL import Image

from relaytrace.adapters import MockAdapter, OpenAICompatibleVisionAdapter
from relaytrace.factory import create_task, generate_task_set
from relaytrace.packages import save_task_package
from relaytrace.scoring import answer_is_correct, score_predictions


def test_package_separates_model_inputs_from_private_answers(tmp_path: Path):
    task = create_task(345, "counterfactual")
    package = save_task_package(task, tmp_path)
    model_dir = package / "model_input"
    private_dir = package / "private"
    model_task = json.loads((model_dir / "task.json").read_text(encoding="utf-8"))
    private_answer = json.loads((private_dir / "answer.json").read_text(encoding="utf-8"))

    assert set(model_task) == {"task_id", "question", "image_files"}
    assert model_task["image_files"] == ["image_a.png", "image_b.png"]
    assert private_answer["reference_answer"] == task.reference_answer
    assert not any("answer" in path.name or "seed" in path.name for path in model_dir.iterdir())
    assert not any("answer" in path.name or "seed" in path.name for path in model_dir.rglob("*"))
    for filename in model_task["image_files"]:
        with Image.open(model_dir / filename) as image:
            assert image.format == "PNG"
            assert not image.info
    generation = json.loads((private_dir / "generation.json").read_text(encoding="utf-8"))
    assert generation["seed"] == 345
    assert generation["validation_report_A"]["schema_valid"] is True
    report = json.loads((private_dir / "validation_report.json").read_text(encoding="utf-8"))
    assert report["A"]["topology_connected"] is True


def test_scoring_handles_exact_answers_and_reports_family_metrics():
    tasks = generate_task_set(77, 10)
    predictions = {
        task.task_id: {
            "answer": task.reference_answer.get(
                "answer", task.reference_answer.get("component_id")
            )
        }
        for task in tasks
    }
    summary = score_predictions(tasks, predictions)
    assert summary.answer_accuracy == 1.0
    assert summary.fault_localization_accuracy == 1.0
    assert summary.counterfactual_consistency == 1.0
    path_predictions = {
        task.task_id: {
            "answer": task.reference_answer.get(
                "answer", task.reference_answer.get("component_id")
            ),
            "active_path_components": list(task.scenario.solution.energized_components),
        }
        for task in tasks
    }
    path_summary = score_predictions(tasks, path_predictions)
    assert path_summary.active_path_component_accuracy == 1.0
    assert summary.evaluated_tasks == 10


def test_answer_validation_rejects_wrong_and_accepts_normalized_values():
    assert answer_is_correct({"answer": "yes"}, "Yes, H1 is energized.")
    assert answer_is_correct({"component_id": "F1"}, {"component_id": "f1"})
    assert answer_is_correct({"answer": "B"}, "B")
    assert not answer_is_correct({"answer": "no"}, "yes")
    assert not answer_is_correct({"component_id": "F1"}, "S1")


def test_mock_adapter_is_explicitly_not_a_benchmark_result():
    result = MockAdapter().predict([b"png"], "What is shown?")
    assert result["status"] == "not a benchmark result"
    assert result["answer"] == "mock response"


def test_vision_adapter_reads_streamlit_style_secret_mapping(monkeypatch):
    for name in ("RELAYTRACE_API_URL", "RELAYTRACE_API_KEY", "RELAYTRACE_MODEL"):
        monkeypatch.delenv(name, raising=False)

    class Response:
        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return None

        def read(self):
            return b'{"choices":[{"message":{"content":"yes"}}]}'

    def fake_urlopen(request, timeout):
        assert request.full_url == "https://vision.example/v1/chat/completions"
        assert request.get_header("Authorization") == "Bearer test-secret"
        assert timeout == 60
        assert json.loads(request.data)["model"] == "test-model"
        return Response()

    monkeypatch.setattr("relaytrace.adapters.urlopen", fake_urlopen)
    adapter = OpenAICompatibleVisionAdapter.from_env(
        {
            "RELAYTRACE_API_URL": "https://vision.example/v1/chat/completions",
            "RELAYTRACE_API_KEY": "test-secret",
            "RELAYTRACE_MODEL": "test-model",
        }
    )

    assert adapter.predict([b"png"], "Is the circuit energized?") == {
        "answer": "yes",
        "status": "real model response",
    }
