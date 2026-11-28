"""The decommission gate must find references, and must not drown in model weights.

Before an old checkout can be deleted, something has to prove that nothing points at it: units,
cron, running processes, dotfiles, other repositories. These tests pin the three properties that
make it trustworthy — it finds what is there, it ignores what cannot matter, and its exit code is a
usable gate (0 clean, 1 references found).
"""

import subprocess
import sys
from pathlib import Path


SCRIPTS_DIR = Path(__file__).parent.parent / "scripts"
sys.path.insert(0, str(SCRIPTS_DIR))

import audit_legacy_references as audit  # noqa: E402

NEEDLE = "/srv/old-checkout"


def _write(path: Path, text: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    return path


def test_scan_file_finds_the_needle(tmp_path):
    target = _write(tmp_path / "unit.service", f"WorkingDirectory={NEEDLE}/src\n")
    hits = audit.scan_file(target, NEEDLE)
    assert len(hits) == 1
    assert hits[0]["line"] == 1


def test_scan_file_ignores_oversized_files(tmp_path, monkeypatch):
    """A 26 GB model must not be read to look for a string; the cap keeps the audit fast."""
    monkeypatch.setattr(audit, "MAX_SCAN_BYTES", 10)
    target = _write(tmp_path / "big.conf", f"{NEEDLE}\n" + "x" * 100)
    assert audit.scan_file(target, NEEDLE) == []


def test_scan_file_skips_binary(tmp_path):
    binary = tmp_path / "blob.dat"
    binary.write_bytes(b"\x00\x01" + NEEDLE.encode())
    assert audit.scan_file(binary, NEEDLE) == []


def test_scan_tree_skips_vendor_and_model_directories(tmp_path):
    _write(tmp_path / "keep" / "a.conf", NEEDLE)
    _write(tmp_path / "models" / "b.conf", NEEDLE)          # skipped by name
    _write(tmp_path / "node_modules" / "c.conf", NEEDLE)     # skipped by name
    hits = audit.scan_tree(tmp_path, NEEDLE)
    assert [Path(h["file"]).parent.name for h in hits] == ["keep"]


def test_scan_tree_excludes_the_target_itself(tmp_path):
    """The directory being deleted obviously contains the string; that is not a reference."""
    target = tmp_path / "old"
    _write(target / "inside.conf", NEEDLE)
    assert audit.scan_tree(tmp_path, NEEDLE, exclude=target) == []


def test_scan_units_covers_the_service_suffixes(tmp_path):
    _write(tmp_path / "a.service", f"ExecStart={NEEDLE}/bin/app")
    _write(tmp_path / "b.timer", f"Unit={NEEDLE}")
    _write(tmp_path / "c.txt", NEEDLE)
    hits = audit.scan_units([tmp_path], NEEDLE)
    assert {Path(h["file"]).suffix for h in hits} == {".service", ".timer"}


def test_scan_cron_covers_directories_and_the_crontab(tmp_path):
    _write(tmp_path / "cron.d" / "job", f"* * * * * cd {NEEDLE} && run\n")
    hits = audit.scan_cron([tmp_path / "cron.d"], [f"0 4 * * * {NEEDLE}/run.sh"], NEEDLE)
    assert len(hits) == 2
    assert any(h["file"] == "crontab" for h in hits)


def test_scan_processes_reads_cwd_and_cmdline(tmp_path):
    """A process started from the directory keeps it alive even after the files are gone."""
    proc = tmp_path / "proc"
    by_cwd = proc / "111"
    by_cwd.mkdir(parents=True)
    (by_cwd / "cwd").symlink_to(f"{NEEDLE}/src/backend")
    by_cmdline = proc / "222"
    by_cmdline.mkdir()
    (by_cmdline / "cmdline").write_bytes(f"python\x00{NEEDLE}/app.py\x00".encode())
    unrelated = proc / "333"
    unrelated.mkdir()
    (unrelated / "cmdline").write_bytes(b"python\x00/other/place/app.py\x00")

    hits = audit.scan_processes(proc, NEEDLE)

    assert {h["file"] for h in hits} == {f"{proc}/111/cwd", f"{proc}/222/cmdline"}


def test_scan_repos_uses_git_grep(tmp_path):
    repo = tmp_path / "repo"
    repo.mkdir()
    subprocess.run(["git", "init", "-q", str(repo)], check=True)
    _write(repo / "notes.md", f"the old tree lives at {NEEDLE}\n")
    subprocess.run(["git", "-C", str(repo), "add", "."], check=True)

    hits = audit.scan_repos(tmp_path, NEEDLE)
    assert len(hits) == 1
    assert "notes.md" in hits[0]["file"]


def _run_cli(*args):
    return subprocess.run(
        [sys.executable, str(SCRIPTS_DIR / "audit_legacy_references.py"), *args],
        capture_output=True, text=True, timeout=120,
    )


def test_cli_exits_zero_when_clean(tmp_path):
    empty = tmp_path / "empty"
    empty.mkdir()
    completed = _run_cli(
        "--path", str(tmp_path / "nothing-here"),
        "--units-dir", str(empty), "--cron-dir", str(empty),
        "--proc-root", str(empty), "--no-crontab",
    )
    assert completed.returncode == 0, completed.stdout + completed.stderr
    assert "safe to remove" in completed.stdout


def test_cli_exits_one_and_lists_the_reference(tmp_path):
    units = tmp_path / "units"
    _write(units / "svc.service", f"WorkingDirectory={tmp_path}/old/src\n")
    completed = _run_cli(
        "--path", str(tmp_path / "old"),
        "--units-dir", str(units), "--cron-dir", str(tmp_path / "none"),
        "--proc-root", str(tmp_path / "none"), "--no-crontab",
    )
    assert completed.returncode == 1
    assert "do NOT delete" in completed.stdout
    assert "svc.service" in completed.stdout


def test_cli_json_mode_is_parseable(tmp_path):
    import json as _json

    units = tmp_path / "units"
    _write(units / "svc.service", f"X={tmp_path}/old\n")
    completed = _run_cli(
        "--path", str(tmp_path / "old"),
        "--units-dir", str(units), "--cron-dir", str(tmp_path / "none"),
        "--proc-root", str(tmp_path / "none"), "--no-crontab", "--json",
    )
    payload = _json.loads(completed.stdout)
    assert payload["total"] >= 1
    assert completed.returncode == 1
