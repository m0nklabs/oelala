"""The production installer must be safe by default and idempotent by design.

``deploy/install-center.sh`` provisions the layout the clean-production epic targets
(``oelala-prd`` plus one directory per concern). The operator asked for installation
artefacts with no mistakes, so these tests run the real script against a throwaway
directory and pin the three properties that matter:

* without ``--apply`` it changes nothing at all (a first run on a live host cannot surprise);
* with ``--apply`` it creates exactly the documented directories;
* a second run reports the existing ones instead of doing anything twice.
"""

import os
import shutil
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


pytestmark = pytest.mark.skipif(not SCRIPT.is_file(), reason="installer script missing")


def test_script_parses():
    """`bash -n` catches the syntax error that would otherwise surface on a live host."""
    result = subprocess.run(["bash", "-n", str(SCRIPT)], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr


def test_help_is_self_describing():
    result = run("--help")
    assert result.returncode == 0
    # every option the script parses, not a sample of four
    for flag in (
        "--center",
        "--repo",
        "--branch",
        "--venv",
        "--skip-code",
        "--skip-backend",
        "--skip-frontend",
        "--apply",
    ):
        assert flag in result.stdout, f"{flag} is accepted but not documented in --help"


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


# ---------------------------------------------------------------------------
# Safety claims the changelog and runbook make, which must be pinned or they rot.
# ---------------------------------------------------------------------------


def _make_source_repo(path: Path) -> Path:
    """A tiny local repository the installer can clone from (no network)."""
    path.mkdir(parents=True, exist_ok=True)
    subprocess.run(["git", "init", "-q", "-b", "main", str(path)], check=True)
    # The real repository gitignores `.env`; a fixture without that would let a test pass on a
    # clone behaviour production never sees.
    (path / ".gitignore").write_text(".env\n")
    (path / ".env.example").write_text("SUPABASE_URL=https://xxxxx.test.invalid\n")
    (path / "README.md").write_text("source repo\n")
    subprocess.run(["git", "-C", str(path), "add", "."], check=True)
    subprocess.run(
        [
            "git",
            "-C",
            str(path),
            "-c",
            "user.email=t@t.invalid",
            "-c",
            "user.name=t",
            "commit",
            "-q",
            "-m",
            "init",
        ],
        check=True,
    )
    return path


def test_center_inside_a_checkout_is_refused(tmp_path):
    """`--center <checkout>/center` is the easy mistake; it must stop in preflight."""
    legacy = tmp_path / "legacy"
    _make_source_repo(legacy)
    center = legacy / "newcenter"

    result = run("--center", str(center), "--apply", *OFFLINE)

    assert result.returncode == 3
    assert "lives inside the checkout" in result.stderr
    assert not center.exists()


def test_an_option_is_not_a_valid_value():
    """`--center --skip-code` would otherwise set the center to the literal "--skip-code"."""
    result = run("--center", "--skip-code", "--apply")
    assert result.returncode == 2, result.returncode
    assert "got the option --skip-code" in result.stderr


def test_missing_option_value_is_a_usage_error():
    result = run("--center")
    assert result.returncode == 2, result.returncode
    assert "needs a value" in result.stderr
    assert "Usage: install-center.sh" in result.stderr


def test_dirty_clone_is_refused_not_reset(tmp_path):
    """A clone with local changes stops the installer before any dependency step runs there."""
    source = _make_source_repo(tmp_path / "source")
    center = tmp_path / "center"
    first = run(
        "--center",
        str(center),
        "--repo",
        str(source),
        "--apply",
        "--skip-backend",
        "--skip-frontend",
    )
    assert first.returncode == 0, first.stderr

    clone = center / "oelala-prd"
    dirty = clone / "LOCAL-WORK.txt"
    dirty.write_text("uncommitted\n")

    fake_bin = tmp_path / "bin"
    fake_bin.mkdir()
    npm_log = tmp_path / "npm-called"
    npm = fake_bin / "npm"
    npm.write_text(f"#!/bin/sh\ntouch '{npm_log}'\nexit 0\n")
    npm.chmod(0o755)
    venv = tmp_path / "fakevenv"
    (venv / "bin").mkdir(parents=True)
    pip_log = tmp_path / "pip-called"
    pip = venv / "bin" / "pip"
    pip.write_text(f"#!/bin/sh\ntouch '{pip_log}'\nexit 0\n")
    pip.chmod(0o755)
    python = venv / "bin" / "python"
    python.write_text("#!/bin/sh\nexit 0\n")
    python.chmod(0o755)
    env = dict(os.environ)
    env["PATH"] = f"{fake_bin}:{env.get('PATH', '')}"

    second = subprocess.run(
        [
            "bash",
            str(SCRIPT),
            "--center",
            str(center),
            "--repo",
            str(source),
            "--venv",
            str(venv),
            "--apply",
        ],
        capture_output=True,
        text=True,
        timeout=120,
        env=env,
    )

    assert second.returncode == 4, second.stdout + second.stderr
    assert "has local changes" in second.stderr
    assert dirty.exists(), "the installer must not touch a dirty clone"
    assert not npm_log.exists(), "npm must not run in the refused checkout"
    assert not pip_log.exists(), "pip must not install into the refused checkout"


def test_existing_env_is_never_overwritten(tmp_path):
    """The runbook promises `.env` is seeded only when absent."""
    source = _make_source_repo(tmp_path / "source")
    center = tmp_path / "center"
    assert (
        run(
            "--center",
            str(center),
            "--repo",
            str(source),
            "--apply",
            "--skip-backend",
            "--skip-frontend",
        ).returncode
        == 0
    )

    env_file = center / "oelala-prd" / ".env"
    env_file.write_text("SUPABASE_URL=https://real.test.invalid\n")

    assert (
        run(
            "--center",
            str(center),
            "--repo",
            str(source),
            "--apply",
            "--skip-backend",
            "--skip-frontend",
        ).returncode
        == 0
    )
    assert env_file.read_text() == "SUPABASE_URL=https://real.test.invalid\n"


def test_relative_center_does_not_hang(tmp_path):
    """A relative --center from a non-checkout cwd used to spin forever in the ancestor walk.

    `dirname .` returns `.`, so the preflight loop never advanced. The run must finish; the
    timeout is the assertion.
    """
    workdir = tmp_path / "plain"
    workdir.mkdir()

    completed = subprocess.run(
        [str(SCRIPT), "--center", "rel-center"],
        capture_output=True,
        text=True,
        timeout=30,
        cwd=workdir,
    )

    assert "preflight" in completed.stdout
    assert completed.returncode in (0, 3), completed.returncode
    assert not (workdir / "rel-center").exists(), "a dry run must not create anything"


def test_a_failing_step_reports_the_documented_exit_code(tmp_path):
    """A child tool's own status (128 for git) must not leak as the script's exit code."""
    center = tmp_path / "center"
    result = run(
        "--center",
        str(center),
        "--repo",
        str(tmp_path / "does-not-exist.git"),
        "--apply",
        "--skip-backend",
        "--skip-frontend",
    )
    assert result.returncode == 4, f"expected 4, got {result.returncode}"
    assert "FAILED: a step exited" in result.stderr


def test_a_symlinked_center_cannot_hide_inside_a_checkout(tmp_path):
    """With a logical `pwd` the walk followed the link's text, not its target.

    `ln -s <checkout>/sub <center>` passed preflight and then created the whole layout inside
    the checkout — the exact layout this installer exists to prevent.
    """
    checkout = tmp_path / "checkout"
    (checkout / "sub").mkdir(parents=True)
    subprocess.run(["git", "init", "-q", str(checkout)], check=True)
    link = tmp_path / "center"
    link.symlink_to(checkout / "sub")

    result = run("--center", str(link), "--apply", *OFFLINE)

    assert result.returncode == 3, result.stdout + result.stderr
    assert "lives inside the checkout" in result.stderr


def test_a_symlinked_parent_cannot_smuggle_the_center_into_a_checkout(tmp_path):
    """`cd`+`pwd -P` only resolves what exists; a link to a *subdirectory* of a checkout bypassed it.

    The center does not exist yet, so the old fallback walked the link's *text*. With the link
    pointing at a checkout subdirectory, `.git` lives one level above the link target and the
    textual walk never visits it.
    """
    checkout = tmp_path / "real-checkout"
    (checkout / "sub").mkdir(parents=True)
    subprocess.run(["git", "init", "-q", str(checkout)], check=True)
    link = tmp_path / "link-to-sub"
    link.symlink_to(checkout / "sub")

    result = run("--center", str(link / "newcenter"))

    assert result.returncode == 3, result
    assert "lives inside the checkout" in result.stderr


def test_git_is_only_required_when_the_clone_runs(tmp_path):
    """`--skip-code` means no clone, so a host without git must not be refused."""
    # a PATH that has bash but deliberately lacks git
    fake_bin = tmp_path / "bin"
    fake_bin.mkdir()
    for name in (
        "bash",
        "sh",
        "dirname",
        "basename",
        "pwd",
        "mkdir",
        "cat",
        "grep",
        "sed",
    ):
        found = shutil.which(name)
        if found:
            (fake_bin / name).symlink_to(found)
    assert shutil.which("git", path=str(fake_bin)) is None

    result = subprocess.run(
        [
            str(fake_bin / "bash"),
            str(SCRIPT),
            "--center",
            str(tmp_path / "center"),
            "--skip-code",
            "--skip-backend",
            "--skip-frontend",
        ],
        capture_output=True,
        text=True,
        env={**os.environ, "PATH": str(fake_bin)},
        timeout=120,
    )

    assert "git is not installed" not in result.stdout + result.stderr, result.stdout[
        -400:
    ]


def test_a_symlinked_concern_directory_is_refused(tmp_path):
    """`oelala-prd -> the production checkout` would make the installer pull into that tree."""
    center = tmp_path / "center"
    center.mkdir()
    elsewhere = tmp_path / "prod-checkout"
    elsewhere.mkdir()
    subprocess.run(["git", "init", "-q", str(elsewhere)], check=True)
    (center / "oelala-prd").symlink_to(elsewhere)

    result = run("--center", str(center))

    assert result.returncode == 3, result
    assert "symlinks" in result.stderr
    assert "oelala-prd" in result.stderr


def _commit(path: Path, message: str) -> None:
    subprocess.run(["git", "-C", str(path), "add", "."], check=True)
    subprocess.run(
        [
            "git",
            "-C",
            str(path),
            "-c",
            "user.email=t@t.invalid",
            "-c",
            "user.name=t",
            "commit",
            "-q",
            "-m",
            message,
        ],
        check=True,
    )


def test_rerunning_with_another_branch_switches_the_clone(tmp_path):
    """`--branch main` on a clean feature-branch clone must switch, not leave feature deployed."""
    source = _make_source_repo(tmp_path / "source")
    subprocess.run(["git", "-C", str(source), "switch", "-q", "-c", "feature"], check=True)
    (source / "FEATURE-ONLY.txt").write_text("feature\n")
    _commit(source, "feature only")

    center = tmp_path / "center"
    first = run(
        "--center",
        str(center),
        "--repo",
        str(source),
        "--branch",
        "feature",
        "--apply",
        "--skip-backend",
        "--skip-frontend",
    )
    assert first.returncode == 0, first.stderr
    clone = center / "oelala-prd"
    assert (clone / "FEATURE-ONLY.txt").exists()

    second = run(
        "--center",
        str(center),
        "--repo",
        str(source),
        "--branch",
        "main",
        "--apply",
        "--skip-backend",
        "--skip-frontend",
    )

    assert second.returncode == 0, second.stderr
    branch = subprocess.run(
        ["git", "-C", str(clone), "rev-parse", "--abbrev-ref", "HEAD"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    assert branch == "main", branch
    assert not (clone / "FEATURE-ONLY.txt").exists()


def test_center_with_parent_traversal_is_refused(tmp_path):
    """`--center /tmp/new/../checkout/center` must not slip past the ancestor walk."""
    checkout = tmp_path / "checkout"
    _make_source_repo(checkout)
    missing = tmp_path / "new"

    result = run("--center", f"{missing}/../checkout/center", "--apply", *OFFLINE)

    assert result.returncode == 3, result.stdout + result.stderr
    assert ".." in result.stderr
    assert not (checkout / "center").exists()
    assert not missing.exists()


@pytest.mark.parametrize("extra", [[], ["--skip-backend"]])
def test_dependency_steps_skip_an_empty_checkout(tmp_path, extra):
    """`--skip-code --apply` leaves `oelala-prd` empty; deps must skip, not run npm/pip there."""
    fake_bin = tmp_path / "bin"
    fake_bin.mkdir()
    npm_log = tmp_path / "npm-called"
    npm = fake_bin / "npm"
    npm.write_text(f"#!/bin/sh\ntouch '{npm_log}'\nexit 1\n")
    npm.chmod(0o755)
    venv = tmp_path / "fakevenv"
    (venv / "bin").mkdir(parents=True)
    python = venv / "bin" / "python"
    python.write_text("#!/bin/sh\nexit 0\n")
    python.chmod(0o755)
    env = dict(os.environ)
    env["PATH"] = f"{fake_bin}:{env.get('PATH', '')}"
    center = tmp_path / "center"

    result = subprocess.run(
        [
            "bash",
            str(SCRIPT),
            "--center",
            str(center),
            "--skip-code",
            "--venv",
            str(venv),
            "--apply",
            *extra,
        ],
        capture_output=True,
        text=True,
        cwd=None,
        timeout=120,
        env=env,
    )

    assert result.returncode == 0, result.stdout + result.stderr
    assert "skipped: no clone" in result.stdout
    assert not npm_log.exists(), "npm must not run in an empty checkout"


def _extract_bash_block(markdown: str, heading: str) -> str:
    section = markdown.split(heading, 1)[1]
    start = section.index("```bash") + len("```bash")
    end = section.index("```", start)
    return section[start:end].strip("\n")


def _stub(path: Path, log: Path, exit_code: int = 0) -> None:
    path.write_text(f"#!/bin/sh\necho \"$(basename \"$0\")\" >> '{log}'\nexit {exit_code}\n")
    path.chmod(0o755)


def test_deploy_block_stops_at_the_first_failure(tmp_path):
    """A failed pull must stop before any pip/npm/restart command runs."""
    markdown = (SCRIPT.parent.parent / "docs" / "INSTALL.md").read_text()
    block = _extract_bash_block(markdown, "## Deploy runbook").replace("<CENTER>", str(tmp_path))
    calls = tmp_path / "calls"
    fake_bin = tmp_path / "bin"
    fake_bin.mkdir()
    _stub(fake_bin / "git", calls, exit_code=1)
    _stub(fake_bin / "npm", calls)
    _stub(fake_bin / "systemctl", calls)
    venv_bin = tmp_path / "oelala-gpuvenv" / "bin"
    venv_bin.mkdir(parents=True)
    _stub(venv_bin / "pip", calls)
    env = dict(os.environ)
    env["PATH"] = f"{fake_bin}:{env.get('PATH', '')}"

    result = subprocess.run(
        ["bash", "-c", block], capture_output=True, text=True, timeout=60, env=env
    )

    assert result.returncode != 0, result.stdout + result.stderr
    ran = calls.read_text().split() if calls.exists() else []
    assert ran == ["git"], f"commands ran after the failed pull: {ran}"


def test_rollback_block_stops_at_the_first_failure(tmp_path):
    """A failed dependency install must stop before the rollback restart."""
    markdown = (SCRIPT.parent.parent / "docs" / "INSTALL.md").read_text()
    block = (
        _extract_bash_block(markdown, "### Rollback")
        .replace("<CENTER>", str(tmp_path))
        .replace("<PREVIOUS_SHA>", "deadbeef")
    )
    calls = tmp_path / "calls"
    fake_bin = tmp_path / "bin"
    fake_bin.mkdir()
    _stub(fake_bin / "git", calls)
    _stub(fake_bin / "npm", calls)
    _stub(fake_bin / "systemctl", calls)
    venv_bin = tmp_path / "oelala-gpuvenv" / "bin"
    venv_bin.mkdir(parents=True)
    _stub(venv_bin / "pip", calls, exit_code=1)
    env = dict(os.environ)
    env["PATH"] = f"{fake_bin}:{env.get('PATH', '')}"

    result = subprocess.run(
        ["bash", "-c", block], capture_output=True, text=True, timeout=60, env=env
    )

    assert result.returncode != 0, result.stdout + result.stderr
    ran = calls.read_text().split() if calls.exists() else []
    assert ran == ["git", "pip"], f"commands ran after the failed pip: {ran}"


def test_dry_run_on_an_existing_clone_does_not_rewrite_the_index(tmp_path):
    """A dry run must not even refresh `.git/index` when a tracked file's mtime changed."""
    source = _make_source_repo(tmp_path / "source")
    center = tmp_path / "center"
    first = run(
        "--center", str(center), "--repo", str(source), "--apply",
        "--skip-backend", "--skip-frontend",
    )
    assert first.returncode == 0, first.stderr
    clone = center / "oelala-prd"
    readme = clone / "README.md"
    readme.touch()
    os.utime(readme, (readme.stat().st_atime, readme.stat().st_mtime + 60))
    index = clone / ".git" / "index"
    before = index.read_bytes()

    second = run(
        "--center", str(center), "--repo", str(source),
        "--skip-backend", "--skip-frontend",
    )

    assert second.returncode == 0, second.stderr
    assert index.read_bytes() == before, "a dry run refreshed and rewrote .git/index"


def test_the_runbook_requires_a_daemon_reload_before_restarting():
    """Editing a unit without `systemctl daemon-reload` leaves systemd using the cached definition."""
    markdown = (SCRIPT.parent.parent / "docs" / "INSTALL.md").read_text()
    units_section = markdown.split("## The systemd units", 1)[1].split("## Deploy runbook", 1)[0]
    deploy_block = _extract_bash_block(markdown, "## Deploy runbook")

    assert "daemon-reload" in units_section
    assert deploy_block.index("daemon-reload") < deploy_block.index("systemctl restart")
