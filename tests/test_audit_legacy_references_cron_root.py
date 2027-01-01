"""Explicit --cron-dir roots that are neither a directory nor a regular file (#350).

`_bad_root()` enforced a directory only for units/dotfiles/repos/processes, so an explicit
`--cron-dir` accepted any existing path. `scan_cron()` special-cased only regular files and
otherwise fell into `scan_tree()`, which returned `[]` for a FIFO/socket/device without adding
a status note. `--cron-dir /dev/null` therefore exited 0 with `cron: []` and `notes: []`.

Unsupported roots must never be silently skipped: explicit roots are rejected by `_bad_root()`
and `scan_cron()` reports a NOT-audited status note for every existing root that is neither a
directory nor a regular file.

Ancestor roots (#356): an explicit `--cron-dir` that contains the audited path used to walk into
the tree being deleted, so every file inside it that spelled its own path was reported as a cron
reference. The cron pass now excludes the audited tree; the exclusion is boundary based, so a
same-prefix sibling is still scanned.
"""

import json
import os
import socket
import sys
from pathlib import Path

import pytest


SCRIPTS_DIR = Path(__file__).parent.parent / "scripts"
sys.path.insert(0, str(SCRIPTS_DIR))

import audit_legacy_references as audit  # noqa: E402

NEEDLE = "/srv/old-checkout-350"


def _audit_with_cron_root(tmp_path, cron_root, capsys):
    empty = tmp_path / "empty"
    empty.mkdir()
    code = audit.main(
        [
            "--path",
            NEEDLE,
            "--units-dir",
            str(empty),
            "--cron-dir",
            str(cron_root),
            "--proc-root",
            str(empty),
            "--repos-root",
            str(empty),
            "--home",
            str(empty),
            "--no-crontab",
            "--json",
        ]
    )
    payload = json.loads(capsys.readouterr().out)
    return code, payload


@pytest.mark.skipif(
    not os.path.exists("/dev/null"), reason="requires a POSIX /dev/null device"
)
def test_explicit_cron_dir_device_is_not_a_clean_audit(tmp_path, capsys):
    """`--cron-dir /dev/null` used to exit 0 with cron: [] and notes: []."""
    code, payload = _audit_with_cron_root(tmp_path, Path("/dev/null"), capsys)

    assert code == 6, payload
    assert payload["cron"] == [], payload
    assert any(
        note["file"] == "/dev/null"
        and "neither a directory nor a regular file" in note["text"]
        for note in payload["notes"]
    ), payload
    assert any(
        note["file"] == "<cron root>"
        and "not a directory or a regular file" in note["text"]
        for note in payload["notes"]
    ), payload


def test_scan_cron_reports_a_fifo_root_without_opening_it(tmp_path):
    fifo = tmp_path / "cron.fifo"
    os.mkfifo(fifo)

    hits = audit.scan_cron([str(fifo)], [], NEEDLE)

    assert any(
        hit.get("status")
        and hit["file"] == str(fifo)
        and "neither a directory nor a regular file" in hit["text"]
        for hit in hits
    ), hits


def test_explicit_cron_dir_fifo_is_not_a_clean_audit(tmp_path, capsys):
    fifo = tmp_path / "cron.fifo"
    os.mkfifo(fifo)

    code, payload = _audit_with_cron_root(tmp_path, fifo, capsys)

    assert code == 6, payload
    assert payload["cron"] == [], payload
    assert any(
        note["file"] == str(fifo)
        and "neither a directory nor a regular file" in note["text"]
        for note in payload["notes"]
    ), payload


def test_scan_cron_reports_a_socket_root_without_opening_it(tmp_path):
    if not hasattr(socket, "AF_UNIX"):
        pytest.skip("Unix sockets are not available on this platform")
    sock_path = tmp_path / "cron.sock"
    server = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    try:
        server.bind(str(sock_path))
    except OSError as exc:
        pytest.skip(f"cannot create a Unix socket at {sock_path}: {exc}")
    finally:
        server.close()

    hits = audit.scan_cron([str(sock_path)], [], NEEDLE)

    assert any(
        hit.get("status")
        and hit["file"] == str(sock_path)
        and "neither a directory nor a regular file" in hit["text"]
        for hit in hits
    ), hits


def test_explicit_cron_dir_regular_file_stays_valid(tmp_path, capsys):
    crontab = tmp_path / "crontab"
    crontab.write_text("# no jobs reference the old path\n")

    code, payload = _audit_with_cron_root(tmp_path, crontab, capsys)

    assert code == 0, payload
    assert payload["notes"] == [], payload


def test_explicit_cron_dir_follows_a_symlinked_directory(tmp_path, capsys):
    real = tmp_path / "real-cron.d"
    real.mkdir()
    (real / "job").write_text(f"* * * * * cd {NEEDLE} && run\n")
    link = tmp_path / "cron-link"
    link.symlink_to(real, target_is_directory=True)

    code, payload = _audit_with_cron_root(tmp_path, link, capsys)

    assert code == 1, payload
    assert payload["notes"] == [], payload
    assert any(Path(hit["file"]).name == "job" for hit in payload["cron"]), payload


def test_explicit_cron_dir_follows_a_symlinked_regular_file(tmp_path, capsys):
    real = tmp_path / "real-crontab"
    real.write_text(f"0 4 * * * cd {NEEDLE} && run\n")
    link = tmp_path / "crontab-link"
    link.symlink_to(real)

    code, payload = _audit_with_cron_root(tmp_path, link, capsys)

    assert code == 1, payload
    assert payload["notes"] == [], payload
    assert payload["cron"], payload


def test_explicit_cron_dir_missing_is_not_a_clean_audit(tmp_path, capsys):
    missing = tmp_path / "missing-cron"

    code, payload = _audit_with_cron_root(tmp_path, missing, capsys)

    assert code == 6, payload
    assert any(
        note["file"] == "<cron root>"
        and "missing or is not a directory or a regular file" in note["text"]
        for note in payload["notes"]
    ), payload


def test_scan_cron_still_skips_a_missing_default_root(tmp_path):
    missing = tmp_path / "absent-cron"

    assert audit.scan_cron([str(missing)], [], NEEDLE) == []


def _audit_tree_with_cron_root(tmp_path, audited, cron_root, capsys):
    empty = tmp_path / "empty-roots"
    empty.mkdir(exist_ok=True)
    code = audit.main(
        [
            "--path",
            str(audited),
            "--units-dir",
            str(empty),
            "--cron-dir",
            str(cron_root),
            "--proc-root",
            str(empty),
            "--repos-root",
            str(empty),
            "--home",
            str(empty),
            "--no-crontab",
            "--json",
        ]
    )
    payload = json.loads(capsys.readouterr().out)
    return code, payload


def test_an_ancestor_cron_dir_does_not_scan_the_audited_tree(tmp_path, capsys):
    """`--cron-dir ~` with `--path ~/oelala` used to report the tree's own files as cron hits."""
    home = tmp_path / "home"
    old = home / "old-checkout"
    (old / "scripts").mkdir(parents=True)
    (old / ".env").write_text(f"APP_HOME={old}\n")
    (old / "scripts" / "run.sh").write_text(f"#!/bin/sh\ncd {old}\n")

    code, payload = _audit_tree_with_cron_root(tmp_path, old, home, capsys)

    assert code == 0, payload
    assert payload["cron"] == [], payload
    assert payload["notes"] == [], payload


def test_an_ancestor_cron_dir_still_reports_files_outside_the_tree(tmp_path, capsys):
    home = tmp_path / "home"
    old = home / "old-checkout"
    old.mkdir(parents=True)
    (old / ".env").write_text(f"APP_HOME={old}\n")
    job = home / "cron.d" / "job"
    job.parent.mkdir()
    job.write_text(f"* * * * * cd {old} && run\n")

    code, payload = _audit_tree_with_cron_root(tmp_path, old, home, capsys)

    assert code == 1, payload
    assert [hit["file"] for hit in payload["cron"]] == [str(job)], payload
    assert payload["notes"] == [], payload


def test_an_ancestor_cron_dir_still_scans_a_same_prefix_sibling(tmp_path, capsys):
    home = tmp_path / "home"
    old = home / "old-checkout"
    old.mkdir(parents=True)
    (old / ".env").write_text(f"APP_HOME={old}\n")
    sibling = home / "old-checkout-loop"
    sibling.mkdir()
    sibling_job = sibling / "job"
    sibling_job.write_text(f"* * * * * cd {old} && run\n")
    (sibling / "own").write_text("# unrelated\n")

    code, payload = _audit_tree_with_cron_root(tmp_path, old, home, capsys)

    assert code == 1, payload
    assert [hit["file"] for hit in payload["cron"]] == [str(sibling_job)], payload


def test_scan_cron_excludes_the_audited_tree_under_an_ancestor_root(tmp_path):
    home = tmp_path / "home"
    old = home / "old-checkout"
    old.mkdir(parents=True)
    (old / ".env").write_text(f"APP_HOME={old}\n")
    job = home / "cron.d" / "job"
    job.parent.mkdir()
    job.write_text(f"0 4 * * * cd {old} && run\n")
    sibling_job = home / "old-checkout-loop" / "job"
    sibling_job.parent.mkdir()
    sibling_job.write_text(f"0 5 * * * cd {old} && run\n")

    hits = audit.scan_cron([str(home)], [], str(old), exclude=old)

    assert {hit["file"] for hit in hits} == {str(job), str(sibling_job)}, hits


def test_a_regular_cron_file_that_is_the_audited_path_is_not_scanned(tmp_path):
    cronfile = tmp_path / "crontab"
    cronfile.write_text(f"0 4 * * * cd {cronfile} && run\n")

    hits = audit.scan_cron([str(cronfile)], [], str(cronfile), exclude=cronfile)

    assert hits == [], hits


def test_an_explicit_cron_file_path_audit_does_not_report_itself(tmp_path, capsys):
    cronfile = tmp_path / "crontab"
    cronfile.write_text(f"0 4 * * * cd {cronfile} && run\n")

    code, payload = _audit_tree_with_cron_root(tmp_path, cronfile, cronfile, capsys)

    assert code == 6, payload
    assert payload["cron"] == [], payload
    assert any(
        note["file"] == str(cronfile)
        and "IS the path that is about to be deleted" in note["text"]
        for note in payload["notes"]
    ), payload


def test_an_ancestor_cron_dir_through_a_symlink_still_excludes_the_tree(tmp_path):
    real = tmp_path / "real"
    old = real / "old-checkout"
    old.mkdir(parents=True)
    (old / ".env").write_text(f"APP_HOME={old}\n")
    home = tmp_path / "home-link"
    home.symlink_to(real, target_is_directory=True)

    hits = audit.scan_cron([str(home)], [], str(old), exclude=old)

    assert hits == [], hits


def test_an_in_tree_cron_symlink_is_not_reported(tmp_path):
    """A link inside the tree that points into the same tree disappears with it."""
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "crontab").write_text(f"0 4 * * * cd {repo} && run\n")
    link = repo / "crontab-link"
    link.symlink_to(repo / "crontab")

    hits = audit.scan_cron([str(link)], [], str(repo), exclude=repo)

    assert hits == [], hits


def test_an_external_cron_symlink_into_the_tree_is_reported(tmp_path):
    """A cron root outside the tree whose link points into it is a live dependency."""
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "crontab").write_text("\n")
    link = tmp_path / "cron-link"
    link.symlink_to(repo / "crontab")

    hits = audit.scan_cron([str(link)], [], str(repo), exclude=repo)

    assert any(hit["file"] == str(link) for hit in hits), hits


def test_an_in_tree_cron_dir_symlink_is_not_reported(tmp_path):
    """A directory link inside the tree that points into the same tree disappears with it."""
    repo = tmp_path / "repo"
    (repo / "sub").mkdir(parents=True)
    (repo / "sub" / "crontab").write_text(f"0 4 * * * cd {repo} && run\n")
    link = repo / "sub-link"
    link.symlink_to(repo / "sub", target_is_directory=True)

    hits = audit.scan_cron([str(link)], [], str(repo), exclude=repo)

    assert hits == [], hits


def test_an_external_cron_dir_symlink_into_the_tree_is_reported(tmp_path):
    """A directory cron root outside the tree whose link points into it is a live dependency."""
    repo = tmp_path / "repo"
    (repo / "sub").mkdir(parents=True)
    (repo / "sub" / "crontab").write_text("\n")
    link = tmp_path / "cron-dir-link"
    link.symlink_to(repo, target_is_directory=True)

    hits = audit.scan_cron([str(link)], [], str(repo), exclude=repo)

    assert any(hit["file"] == str(link) for hit in hits), hits


def test_an_ancestor_cron_dir_with_tilde_paths_does_not_scan_the_tree(
    tmp_path, monkeypatch, capsys
):
    """`--path ~/repo --cron-dir ~` must expand the audited tree before excluding it."""
    home = tmp_path / "home"
    repo = home / "repo"
    repo.mkdir(parents=True)
    (repo / ".env").write_text(f"APP_HOME={repo}\n")
    empty = tmp_path / "empty-roots"
    empty.mkdir()
    monkeypatch.setenv("HOME", str(home))

    code = audit.main(
        [
            "--path",
            "~/repo",
            "--cron-dir",
            "~",
            "--units-dir",
            str(empty),
            "--proc-root",
            str(empty),
            "--repos-root",
            str(empty),
            "--home",
            str(home),
            "--no-crontab",
            "--json",
        ]
    )
    payload = json.loads(capsys.readouterr().out)

    assert code == 0, payload
    assert payload["needle"] == str(repo), payload
    assert payload["cron"] == [], payload
    assert payload["notes"] == [], payload
