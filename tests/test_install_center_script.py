"""The production installer must be safe by default and idempotent by design.

``deploy/install-center.sh`` provisions the layout the clean-production epic targets
(``oelala-prd`` plus one directory per concern). The operator asked for installation
artefacts with no mistakes, so these tests run the real script against a throwaway
directory and pin the three properties that matter:

* without ``--apply`` it changes nothing at all (a first run on a live host cannot surprise);
* with ``--apply`` it creates exactly the documented directories;
* a second run reports the existing ones instead of doing anything twice.
"""

import subprocess
from pathlib import Path

import pytest

SCRIPT = Path(__file__).parent.parent / "deploy" / "install-center.sh"
CONCERNS = [
    "oelala-prd",
    "oelala-comfy",
    "oelala-data",
    "oelala-minio",
    "oelala-supabase",
    "oelala-gpuvenv",
]

#: Everything off that needs network, a package manager or a live virtualenv.
OFFLINE = ("--skip-code", "--skip-backend", "--skip-frontend")


def run(*args, cwd=None):
    return subprocess.run(
        ["bash", str(SCRIPT), *args],
        capture_output=True,
        text=True,
        cwd=cwd,
        timeout=120,
    )


pytestmark = pytest.mark.skipif(
    not SCRIPT.is_file(), reason="installer script missing"
)


def test_script_parses():
    """`bash -n` catches the syntax error that would otherwise surface on a live host."""
    result = subprocess.run(["bash", "-n", str(SCRIPT)], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr


def test_help_is_self_describing():
    result = run("--help")
    assert result.returncode == 0
    for flag in ("--center", "--venv", "--apply", "--skip-code"):
        assert flag in result.stdout


def test_unknown_option_is_a_usage_error():
    result = run("--definitely-not-a-flag")
    assert result.returncode == 2
    assert "unknown option" in result.stderr


def test_dry_run_changes_nothing(tmp_path):
    center = tmp_path / "center"
    result = run("--center", str(center), *OFFLINE)
    assert result.returncode == 0, result.stderr
    assert not center.exists(), "a dry run must not create the layout"
    for concern in CONCERNS:
        assert concern in result.stdout, f"{concern} missing from the plan"
    assert "Plan only" in result.stdout


def test_apply_creates_exactly_the_documented_directories(tmp_path):
    center = tmp_path / "center"
    result = run("--center", str(center), "--apply", *OFFLINE)
    assert result.returncode == 0, result.stderr
    created = sorted(p.name for p in center.iterdir() if p.is_dir())
    assert created == sorted(CONCERNS)


def test_second_run_is_idempotent(tmp_path):
    center = tmp_path / "center"
    assert run("--center", str(center), "--apply", *OFFLINE).returncode == 0
    second = run("--center", str(center), "--apply", *OFFLINE)
    assert second.returncode == 0, second.stderr
    assert "nothing to create" in second.stdout
    for concern in CONCERNS:
        assert f"present: {concern}/" in second.stdout


def test_missing_virtualenv_fails_preflight(tmp_path):
    """A configured venv that does not exist is a mistake worth stopping for."""
    center = tmp_path / "center"
    result = run("--center", str(center), "--venv", str(tmp_path / "no-such-venv"))
    assert result.returncode == 3
    assert "no python at" in result.stderr
    assert not center.exists()
