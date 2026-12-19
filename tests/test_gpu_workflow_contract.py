"""Contract tests for the portable GPU Integration Tests workflow (issue #311)."""

from pathlib import Path

import yaml


WORKFLOW = Path(__file__).resolve().parents[1] / ".github" / "workflows" / "gpu-tests.yml"


def _workflow_text() -> str:
    return WORKFLOW.read_text(encoding="utf-8")


def _gpu_job() -> dict:
    document = yaml.safe_load(_workflow_text())
    return document["jobs"]["gpu-tests"]


def test_gpu_workflow_has_no_host_home_or_activation_literals():
    text = _workflow_text()

    assert "/home/" not in text
    assert "bin/activate" not in text
    assert "$GITHUB_WORKSPACE" in text
    assert "vars.OELALA_GPU_VENV" in text


def test_gpu_workflow_resolves_runner_python_and_skips_with_missing_prerequisites():
    steps = {step.get("id") or step.get("name"): step for step in _gpu_job()["steps"]}
    script = steps["prereqs"]["run"]

    assert "command -v python3" in script
    assert "OELALA_GPU_VENV" in script
    assert "import torch" in script
    assert "pytest" in script
    assert "COMFYUI_URL" in script
    assert "BACKEND_URL" in script
    assert "::notice::" in script
    assert "ready=false" in script
    assert "ready=true" in script


def test_gpu_test_steps_require_ready_prerequisites():
    gated = {
        "Check GPU availability",
        "Check ComfyUI status",
        "Check Backend API",
        "Setup Python",
        "Run smoke tests",
        "Run workflow validation tests",
        "Run full integration tests",
    }

    for step in _gpu_job()["steps"]:
        if step.get("name") in gated:
            assert "steps.prereqs.outputs.ready == 'true'" in step.get("if", ""), step.get("name")


def test_gpu_preflight_checks_imports_used_by_the_gpu_tests():
    steps = {step.get("id") or step.get("name"): step for step in _gpu_job()["steps"]}
    script = steps["prereqs"]["run"]

    assert "import requests, yaml" in script


def test_gpu_tests_read_configured_endpoint_overrides():
    gpu_test = (Path(__file__).resolve().parents[1] / "tests" / "gpu" / "test_integration.py").read_text(
        encoding="utf-8"
    )

    assert 'os.environ.get("BACKEND_URL", "http://localhost:7998")' in gpu_test
    assert 'os.environ.get("COMFYUI_URL", "http://localhost:8188")' in gpu_test
