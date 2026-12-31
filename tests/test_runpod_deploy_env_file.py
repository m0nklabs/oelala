"""Regression tests for ``OELALA_ENV_FILE`` in the RunPod deploy scripts.

Both ``deploy/runpod-minimax-h3/deploy.sh`` and ``scripts/apply_runpod_endpoint_defaults.py``
used to hardcode ``<checkout>/.env`` even though the backend resolves its env file through
``OELALA_ENV_FILE`` first (``app.py:resolve_env_file``). A deploy from a checkout whose env file
is a sibling failed immediately, and the endpoint-defaults step did not inherit the key loaded
by ``deploy.sh``.

Hermetic: temp env files and stub ``docker``/``python3`` binaries only. No network, no Docker,
and no real credential is read or printed.
"""

from __future__ import annotations

import importlib.util
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
DEPLOY_SCRIPT = ROOT / "deploy" / "runpod-minimax-h3" / "deploy.sh"
ENDPOINT_SCRIPT = ROOT / "scripts" / "apply_runpod_endpoint_defaults.py"

# Obviously fake value: never a real credential.
FAKE_KEY = "test-runpod-key-not-real"
CREDENTIAL_ENV_VARS = ("RUNPOD_API_KEY", "HF_LORA_TOKEN", "CIVITAI_TOKEN")


def _endpoint_module():
    spec = importlib.util.spec_from_file_location(
        "apply_runpod_endpoint_defaults_under_test", ENDPOINT_SCRIPT
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _clean_env(**overrides: str) -> dict[str, str]:
    env = {
        key: value
        for key, value in os.environ.items()
        if key not in (*CREDENTIAL_ENV_VARS, "OELALA_ENV_FILE")
        and not key.startswith("RUNPOD_")
    }
    env.update(overrides)
    return env


def _write_env(path: Path, **values: str) -> Path:
    path.write_text(
        "".join(f"{key}={value}\n" for key, value in values.items()), encoding="utf-8"
    )
    return path


def _install_deploy_script(checkout: Path) -> Path:
    target = checkout / "deploy" / "runpod-minimax-h3" / "deploy.sh"
    target.parent.mkdir(parents=True)
    shutil.copy2(DEPLOY_SCRIPT, target)
    return target


def _run_deploy(
    script: Path, *args: str, env: dict[str, str]
) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["bash", str(script), *args],
        capture_output=True,
        text=True,
        env=env,
        timeout=60,
    )


def _run_endpoint_script(
    *args: str, env: dict[str, str]
) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, str(ENDPOINT_SCRIPT), *args],
        capture_output=True,
        text=True,
        env=env,
        timeout=60,
    )


# ---------------------------------------------------------------------------
# scripts/apply_runpod_endpoint_defaults.py
# ---------------------------------------------------------------------------


def test_endpoint_defaults_resolves_checkout_root_without_override(monkeypatch):
    module = _endpoint_module()
    monkeypatch.delenv("OELALA_ENV_FILE", raising=False)
    assert module.resolve_env_file() == ROOT / ".env"


def test_endpoint_defaults_resolution_matches_backend_precedence(monkeypatch, tmp_path):
    module = _endpoint_module()
    override = tmp_path / "sibling.env"
    monkeypatch.setenv("OELALA_ENV_FILE", str(override))
    assert module.resolve_env_file() == override


def test_endpoint_defaults_expands_home_relative_override(monkeypatch):
    module = _endpoint_module()
    monkeypatch.setenv("OELALA_ENV_FILE", "~/somewhere.env")
    assert module.resolve_env_file() == Path("~/somewhere.env").expanduser()


def test_endpoint_defaults_main_loads_checkout_root_env_on_dry_run(
    monkeypatch, tmp_path, capsys
):
    module = _endpoint_module()
    checkout = tmp_path / "checkout"
    checkout.mkdir()
    env_file = _write_env(checkout / ".env", RUNPOD_API_KEY=FAKE_KEY)
    monkeypatch.setattr(module, "ROOT", checkout)
    monkeypatch.delenv("OELALA_ENV_FILE", raising=False)
    monkeypatch.delenv("RUNPOD_API_KEY", raising=False)
    monkeypatch.setattr(
        sys,
        "argv",
        ["apply_runpod_endpoint_defaults.py", "--dry-run", "--profile", "minimax_h3"],
    )
    assert env_file.is_file()
    assert module.main() == 0
    assert os.environ.get("RUNPOD_API_KEY") == FAKE_KEY
    captured = capsys.readouterr()
    assert captured.out.count(FAKE_KEY) == 0
    assert captured.err.count(FAKE_KEY) == 0
    assert "workersMin" in captured.out


def test_endpoint_defaults_main_loads_override_env_on_dry_run(
    monkeypatch, tmp_path, capsys
):
    module = _endpoint_module()
    env_file = _write_env(tmp_path / "sibling.env", RUNPOD_API_KEY=FAKE_KEY)
    monkeypatch.setenv("OELALA_ENV_FILE", str(env_file))
    monkeypatch.delenv("RUNPOD_API_KEY", raising=False)
    monkeypatch.setattr(
        sys,
        "argv",
        ["apply_runpod_endpoint_defaults.py", "--dry-run", "--profile", "minimax_h3"],
    )
    assert module.main() == 0
    assert os.environ.get("RUNPOD_API_KEY") == FAKE_KEY
    captured = capsys.readouterr()
    assert captured.out.count(FAKE_KEY) == 0
    assert captured.err.count(FAKE_KEY) == 0


def test_endpoint_defaults_cli_missing_override_fails_clearly(tmp_path):
    missing = tmp_path / "missing.env"
    result = _run_endpoint_script(
        "--dry-run",
        "--profile",
        "minimax_h3",
        env=_clean_env(OELALA_ENV_FILE=str(missing), RUNPOD_API_KEY=FAKE_KEY),
    )
    combined = result.stdout + result.stderr
    assert result.returncode == 1
    assert "OELALA_ENV_FILE points to a missing file:" in combined
    assert str(missing) in combined
    assert "workersMin" not in result.stdout


def test_endpoint_defaults_cli_missing_key_fails_clearly(tmp_path):
    env_file = _write_env(tmp_path / "empty.env", SOME_OTHER_KEY="value")
    result = _run_endpoint_script(
        "--profile",
        "minimax_h3",
        env=_clean_env(OELALA_ENV_FILE=str(env_file)),
    )
    assert result.returncode == 1
    assert "RUNPOD_API_KEY is not configured" in result.stderr


# ---------------------------------------------------------------------------
# deploy/runpod-minimax-h3/deploy.sh
# ---------------------------------------------------------------------------


def test_deploy_script_parses():
    result = subprocess.run(
        ["bash", "-n", str(DEPLOY_SCRIPT)], capture_output=True, text=True, timeout=60
    )
    assert result.returncode == 0, result.stderr


def test_deploy_dry_run_uses_checkout_root_env_by_default(tmp_path):
    checkout = tmp_path / "checkout"
    script = _install_deploy_script(checkout)
    _write_env(checkout / ".env", RUNPOD_API_KEY=FAKE_KEY)
    result = _run_deploy(script, "--dry-run", env=_clean_env())
    combined = result.stdout + result.stderr
    assert result.returncode == 0, combined
    assert "Dry run complete" in result.stdout
    assert combined.count(FAKE_KEY) == 0


def test_deploy_dry_run_uses_env_file_override(tmp_path):
    checkout = tmp_path / "checkout"
    script = _install_deploy_script(checkout)
    env_file = _write_env(tmp_path / "sibling.env", RUNPOD_API_KEY=FAKE_KEY)
    result = _run_deploy(
        script, "--dry-run", env=_clean_env(OELALA_ENV_FILE=str(env_file))
    )
    combined = result.stdout + result.stderr
    assert result.returncode == 0, combined
    assert "Dry run complete" in result.stdout
    assert combined.count(FAKE_KEY) == 0


def test_deploy_expands_home_relative_override(tmp_path):
    checkout = tmp_path / "checkout"
    script = _install_deploy_script(checkout)
    home = tmp_path / "home"
    home.mkdir()
    _write_env(home / "shared.env", RUNPOD_API_KEY=FAKE_KEY)
    result = _run_deploy(
        script,
        "--dry-run",
        env=_clean_env(HOME=str(home), OELALA_ENV_FILE="~/shared.env"),
    )
    combined = result.stdout + result.stderr
    assert result.returncode == 0, combined
    assert "Dry run complete" in result.stdout


def test_deploy_expands_tilde_user_override_like_backend(tmp_path):
    pwd = pytest.importorskip("pwd")
    checkout = tmp_path / "checkout"
    script = _install_deploy_script(checkout)
    try:
        user = pwd.getpwuid(os.getuid()).pw_name
    except KeyError:
        pytest.skip("current uid has no passwd entry")
    raw = f"~{user}/oelala-env-file-missing-{tmp_path.name}.env"
    expanded = Path(raw).expanduser()
    assert expanded != Path(raw)
    assert not expanded.exists()

    result = _run_deploy(script, "--dry-run", env=_clean_env(OELALA_ENV_FILE=raw))
    combined = result.stdout + result.stderr
    assert result.returncode != 0
    assert "OELALA_ENV_FILE points to a missing file:" in combined
    assert str(expanded) in combined
    assert f"~{user}" not in combined


def test_deploy_missing_env_file_override_fails_clearly(tmp_path):
    checkout = tmp_path / "checkout"
    script = _install_deploy_script(checkout)
    missing = tmp_path / "missing.env"
    result = _run_deploy(
        script,
        "--dry-run",
        env=_clean_env(OELALA_ENV_FILE=str(missing), RUNPOD_API_KEY=FAKE_KEY),
    )
    combined = result.stdout + result.stderr
    assert result.returncode != 0
    assert "OELALA_ENV_FILE points to a missing file:" in combined
    assert str(missing) in combined
    assert "Dry run complete" not in combined


def test_deploy_missing_api_key_fails_clearly(tmp_path):
    checkout = tmp_path / "checkout"
    script = _install_deploy_script(checkout)
    _write_env(checkout / ".env", SOME_OTHER_KEY="value")
    result = _run_deploy(script, "--dry-run", env=_clean_env())
    combined = result.stdout + result.stderr
    assert result.returncode != 0
    assert "RUNPOD_API_KEY not found in environment or" in combined
    assert str(checkout / ".env") in combined


def _write_stubs(bin_dir: Path) -> None:
    """Stub docker and python3: record invocations, never touch the network.

    The python stub compares the inherited key against ``EXPECTED_RUNPOD_KEY`` and logs only
    match/mismatch, so no credential value reaches stdout, stderr or the log.
    """
    bin_dir.mkdir()
    docker = bin_dir / "docker"
    docker.write_text(
        "#!/bin/sh\n"
        'printf \'docker:%s\\n\' "${1:-}" >> "$STUB_LOG"\n'
        "exit 0\n",
        encoding="utf-8",
    )
    docker.chmod(0o755)
    python3 = bin_dir / "python3"
    python3.write_text(
        "#!/bin/sh\n"
        'if [ "${1:-}" = "-c" ]; then\n'
        '  case "${2:-}" in\n'
        '    *expanduser*)\n'
        '      printf \'%s\\n\' "${OELALA_ENV_FILE:-}"\n'
        "      exit 0\n"
        "      ;;\n"
        "  esac\n"
        "fi\n"
        'if [ "${1:-}" = "-c" ]; then mode=inline; else mode=script; fi\n'
        'printf \'python:%s\\n\' "$mode" >> "$STUB_LOG"\n'
        'if [ "${RUNPOD_API_KEY:-}" = "${EXPECTED_RUNPOD_KEY:-__unset__}" ]; then\n'
        "  printf 'key-match\\n' >> \"$STUB_LOG\"\n"
        "else\n"
        "  printf 'key-mismatch\\n' >> \"$STUB_LOG\"\n"
        "fi\n"
        'if [ -n "${OELALA_ENV_FILE:-}" ]; then\n'
        "  printf 'envfile-present\\n' >> \"$STUB_LOG\"\n"
        "else\n"
        "  printf 'envfile-absent\\n' >> \"$STUB_LOG\"\n"
        "fi\n"
        'if [ "$mode" = "inline" ]; then\n'
        "  echo 'Template updated: test-template -> test-image'\n"
        "else\n"
        '  printf \'arg:%s\\n\' "${1:-}" >> "$STUB_LOG"\n'
        "fi\n"
        "exit 0\n",
        encoding="utf-8",
    )
    python3.chmod(0o755)


@pytest.mark.parametrize("use_override", [False, True], ids=["default", "override"])
def test_deploy_endpoint_defaults_step_inherits_resolved_key(tmp_path, use_override):
    checkout = tmp_path / "checkout"
    script = _install_deploy_script(checkout)
    endpoint_placeholder = checkout / "scripts" / "apply_runpod_endpoint_defaults.py"
    endpoint_placeholder.parent.mkdir(parents=True)
    endpoint_placeholder.write_text("# placeholder for the stub python3\n", encoding="utf-8")

    extra_env: dict[str, str] = {}
    if use_override:
        env_file = _write_env(tmp_path / "sibling.env", RUNPOD_API_KEY=FAKE_KEY)
        extra_env["OELALA_ENV_FILE"] = str(env_file)
    else:
        _write_env(checkout / ".env", RUNPOD_API_KEY=FAKE_KEY)

    stub_log = tmp_path / "stub.log"
    bin_dir = tmp_path / "bin"
    _write_stubs(bin_dir)
    env = _clean_env(
        EXPECTED_RUNPOD_KEY=FAKE_KEY,
        STUB_LOG=str(stub_log),
        PATH=f"{bin_dir}{os.pathsep}{os.environ.get('PATH', '')}",
        **extra_env,
    )

    result = _run_deploy(script, "--skip-build", env=env)
    combined = result.stdout + result.stderr
    assert result.returncode == 0, combined
    assert "Step 6/6" in result.stdout
    assert "Deploy complete" in result.stdout
    assert combined.count(FAKE_KEY) == 0

    lines = stub_log.read_text(encoding="utf-8").splitlines()
    assert lines.count("key-match") == 2, lines
    assert "python:inline" in lines
    assert "python:script" in lines
    assert f"arg:{endpoint_placeholder}" in lines
    assert lines.count("docker:push") == 2
    assert "docker:tag" in lines
    expectation = "envfile-present" if use_override else "envfile-absent"
    assert expectation in lines
