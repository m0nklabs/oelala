"""Explicit --cron-dir roots that are neither a directory nor a regular file (#350).

`_bad_root()` enforced a directory only for units/dotfiles/repos/processes, so an explicit
`--cron-dir` accepted any existing path. `scan_cron()` special-cased only regular files and
otherwise fell into `scan_tree()`, which returned `[]` for a FIFO/socket/device without adding
a status note. `--cron-dir /dev/null` therefore exited 0 with `cron: []` and `notes: []`.

Unsupported roots must never be silently skipped: explicit roots are rejected by `_bad_root()`
and `scan_cron()` reports a NOT-audited status note for every existing root that is neither a
directory nor a regular file.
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
