"""The decommission gate must find references, and must not drown in model weights.

Before an old checkout can be deleted, something has to prove that nothing points at it: units,
cron, running processes, dotfiles, other repositories. These tests pin the three properties that
make it trustworthy — it finds what is there, it ignores what cannot matter, and its exit code is a
usable gate (0 clean, 1 references found).
"""

import json
import os
import random
import re
import subprocess
import sys
from pathlib import Path

import pytest


SCRIPTS_DIR = Path(__file__).parent.parent / "scripts"
sys.path.insert(0, str(SCRIPTS_DIR))

import audit_legacy_references as audit  # noqa: E402

REPO_NAME_FOR_TEST = "oelala"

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


def test_a_sibling_directory_is_not_a_reference(tmp_path):
    """`/srv/old-loop` is not a reference to `/srv/old` — a prefix match said it was."""
    assert not audit._matches("/srv/old-loop/src", "/srv/old")
    assert not audit._matches("/srv/older", "/srv/old")
    assert audit._matches("/srv/old/src/backend", "/srv/old")
    assert audit._matches('WorkingDirectory="/srv/old"', "/srv/old")


def test_a_trailing_period_does_not_hide_a_reference():
    """`the old tree lived at /srv/old.` is a reference; the period is sentence punctuation."""
    assert audit._matches("the old tree lived at /srv/old.", "/srv/old")
    assert audit._matches("see /srv/old.", "/srv/old")
    assert audit._matches("(see /srv/old.)", "/srv/old")
    assert audit._matches("docs mention /srv/old. Next sentence", "/srv/old")
    # An ellipsis is sentence punctuation too: a run of dots with no path character after it.
    assert audit._matches("see /srv/old...", "/srv/old")
    assert audit._matches("the old tree lived at /srv/old... Next sentence", "/srv/old")
    assert audit._matches("(see /srv/old...)", "/srv/old")
    # A dot that continues a filename or path segment is different.
    assert not audit._matches("/srv/old.bak", "/srv/old")
    assert not audit._matches("/srv/old..bak", "/srv/old")
    assert not audit._matches("/srv/old./backend", "/srv/old")
    assert not audit._matches("/srv/old./bin", "/srv/old")
    assert not audit._matches("/srv/old-loop", "/srv/old")
    assert not audit._matches("/srv/older", "/srv/old")


def test_a_trailing_period_does_not_hide_a_dash_prefixed_reference():
    """`ExecStart=-/srv/old.` marks an ignored failure; the trailing period is punctuation."""
    assert audit._matches("ExecStart=-/srv/old.", "/srv/old")
    assert audit._matches("EnvironmentFile=-/srv/old.", "/srv/old")
    assert audit._matches("ExecStart=-/srv/old...", "/srv/old")
    assert audit._matches("EnvironmentFile=-/srv/old...", "/srv/old")
    assert not audit._matches("ExecStart=-/srv/old.bak", "/srv/old")
    assert not audit._matches("ExecStart=-/srv/old..bak", "/srv/old")
    assert not audit._matches("ExecStart=-/srv/old./backend", "/srv/old")
    assert not audit._matches("ExecStart=-/srv/old./bin", "/srv/old")
    assert not audit._matches("ExecStart=-/srv/older", "/srv/old")
    assert not audit._matches("x-/srv/old.", "/srv/old")
    assert not audit._matches("x-/srv/old...", "/srv/old")


def test_scan_file_ignores_oversized_files(tmp_path, monkeypatch):
    """A 26 GB model must not be read to look for a string; the cap keeps the audit fast."""
    monkeypatch.setattr(audit, "MAX_SCAN_BYTES", 10)
    target = _write(tmp_path / "big.conf", f"{NEEDLE}\n" + "x" * 100)
    hits = audit.scan_file(target, NEEDLE)
    assert hits and hits[0].get("status"), hits
    assert "NOT audited" in hits[0]["text"]


def test_scan_file_skips_binary(tmp_path):
    binary = tmp_path / "blob.dat"
    binary.write_bytes(b"\x00\x01" + NEEDLE.encode())
    assert audit.scan_file(binary, NEEDLE) == []


def test_oversized_binaries_are_skipped_before_the_size_note(tmp_path):
    """An oversized extensionless binary is data, not an unaudited text file driving exit 6."""
    binary = tmp_path / "python3"
    with binary.open("wb") as handle:
        handle.write(b"\x7fELF\x00" + b"x" * audit.MAX_SCAN_BYTES)
    text = tmp_path / "big.txt"
    with text.open("wb") as handle:
        handle.write(b"x" * (audit.MAX_SCAN_BYTES + 1))

    assert audit.scan_file(binary, NEEDLE) == []
    hits = audit.scan_file(text, NEEDLE)
    assert hits and hits[0].get("status") and "larger than" in hits[0]["text"], hits


def test_scan_tree_skips_vendor_and_model_directories(tmp_path):
    _write(tmp_path / "keep" / "a.conf", NEEDLE)
    _write(tmp_path / "models" / "b.conf", NEEDLE)  # skipped by name
    _write(tmp_path / "node_modules" / "c.conf", NEEDLE)  # skipped by name
    hits = audit.scan_tree(tmp_path, NEEDLE)
    real = [h for h in hits if "pruned" not in h["file"]]
    assert [Path(h["file"]).parent.name for h in real] == ["keep"]
    # the pruning is reported rather than silent — that is the point of the summary entry
    assert any("pruned" in h["file"] for h in hits)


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
    hits = audit.scan_cron(
        [tmp_path / "cron.d"], [f"0 4 * * * {NEEDLE}/run.sh"], NEEDLE
    )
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


def test_a_fifo_cmdline_does_not_block_the_audit(tmp_path):
    """An injected proc root with a FIFO cmdline must not hang the audit."""
    proc = tmp_path / "proc"
    pid = proc / "123"
    pid.mkdir(parents=True)
    os.mkfifo(pid / "cmdline")
    code = (
        "import sys\n"
        "from pathlib import Path\n"
        f"sys.path.insert(0, {str(SCRIPTS_DIR)!r})\n"
        "import audit_legacy_references as audit\n"
        "proc = Path(sys.argv[1])\n"
        "hits = audit.scan_processes(proc, '/srv/old-checkout')\n"
        "assert any(hit.get('status') for hit in hits), hits\n"
    )
    completed = subprocess.run(
        [sys.executable, "-c", code, str(proc)],
        capture_output=True,
        text=True,
        timeout=15,
    )

    assert completed.returncode == 0, completed.stderr


def test_a_non_decimal_proc_entry_does_not_crash_the_scan(tmp_path):
    """A Unicode non-decimal digit directory name is skipped, not fed to int()."""
    proc = tmp_path / "proc"
    weird = proc / "\u00b2"
    weird.mkdir(parents=True)
    (weird / "cmdline").write_bytes(b"sleep 1\x00")

    assert audit.scan_processes(proc, NEEDLE) == []


def test_an_oversized_cmdline_is_reported_not_slurped(tmp_path, monkeypatch):
    """A cmdline over the metadata bound must be bounded and reported, not read whole."""
    proc = tmp_path / "proc"
    pid = proc / "555"
    pid.mkdir(parents=True)
    cmdline = pid / "cmdline"
    cmdline.write_bytes(b"x" * 100)
    monkeypatch.setattr(audit, "MAX_METADATA_BYTES", 16)
    real_read_bytes = Path.read_bytes

    def refuse(self):
        if self == cmdline:
            raise AssertionError("cmdline was read whole")
        return real_read_bytes(self)

    monkeypatch.setattr(Path, "read_bytes", refuse)

    hits = audit.scan_processes(proc, NEEDLE)

    assert any(hit.get("status") for hit in hits), hits


def test_the_audit_does_not_report_its_own_process(tmp_path):
    """The audit names the path on its own command line; that is not a reference.

    Exemption is by PID. It used to be a substring test on the script name, which silently skipped
    any *other* long-lived process that merely mentioned it — `tail -f …/audit_legacy_references
    .py.log /srv/old/data` is a real dependency.
    """
    proc = tmp_path / "proc"
    mine = proc / str(os.getpid())
    mine.mkdir(parents=True)
    (mine / "cmdline").write_bytes(
        f"python\x00/home/x/{audit.SELF_EXCLUDE}\x00{NEEDLE}\x00".encode()
    )

    assert audit.scan_processes(proc, NEEDLE) == []


def test_a_process_that_merely_mentions_the_script_is_still_a_reference(tmp_path):
    """A different PID whose command line contains the script name is not exempt."""
    proc = tmp_path / "proc"
    other = proc / "4242"
    other.mkdir(parents=True)
    (other / "cmdline").write_bytes(
        f"tail\x00-f\x00{audit.SELF_EXCLUDE}.log\x00{NEEDLE}/data\x00".encode()
    )

    hits = audit.scan_processes(proc, NEEDLE)

    assert len(hits) == 1, hits


def test_a_parent_process_inside_the_tree_is_a_reference(tmp_path):
    """The supervisor survives the audit, so its cwd inside the tree is a live dependency."""
    proc = tmp_path / "proc"
    parent = proc / str(os.getppid())
    parent.mkdir(parents=True)
    old_tree = tmp_path / "old-checkout"
    old_tree.mkdir()
    (old_tree / "keep.txt").write_text("x")
    os.symlink(old_tree, parent / "cwd")

    hits = audit.scan_processes(proc, str(old_tree))

    assert hits, "the parent's cwd inside the tree must be reported"


def test_scan_repos_uses_git_grep(tmp_path):
    repo = tmp_path / "repo"
    repo.mkdir()
    subprocess.run(["git", "init", "-q", str(repo)], check=True)
    _write(repo / "notes.md", f"the old tree lives at {NEEDLE}\n")
    subprocess.run(["git", "-C", str(repo), "add", "."], check=True)

    hits = audit.scan_repos(tmp_path, NEEDLE)
    assert len(hits) == 1
    assert "notes.md" in hits[0]["file"]


def test_scan_repos_parses_colon_containing_paths(tmp_path):
    """A tracked path containing `:` must not be split at the wrong colon (issue #345)."""
    repo = _repo_with_commit(tmp_path / "repo")
    colon_file = _write(
        repo / "notes:old.md", f"first line\nthe old tree lives at {NEEDLE} again\n"
    )
    colon_dir_file = _write(
        repo / "dir:with:colons" / "ref:old.md",
        f"see {NEEDLE}:12: trailing note\n",
    )
    # A path with `:<digits>:` in it defeats any attempt to find the line-number field by
    # scanning for that pattern in plain `path:lineno:match` output.
    digits_colon_file = _write(repo / "chapter:12:notes.md", f"also {NEEDLE}\n")
    _git(repo, "add", ".")

    hits = audit.scan_repos(tmp_path, NEEDLE)

    found = {hit["file"]: hit for hit in hits if not hit.get("status")}
    assert set(found) == {
        str(colon_file),
        str(colon_dir_file),
        str(digits_colon_file),
    }, hits
    assert found[str(colon_file)]["line"] == 2, found[str(colon_file)]
    assert found[str(colon_file)]["text"] == f"the old tree lives at {NEEDLE} again"
    assert found[str(colon_dir_file)]["line"] == 1, found[str(colon_dir_file)]
    assert found[str(colon_dir_file)]["text"] == f"see {NEEDLE}:12: trailing note"
    assert found[str(digits_colon_file)]["line"] == 1, found[str(digits_colon_file)]
    assert found[str(digits_colon_file)]["text"] == f"also {NEEDLE}"


def test_scan_repos_keeps_a_newline_in_a_tracked_path(tmp_path):
    """`-z` prints paths verbatim, so a newline in a path must not split the record."""
    repo = _repo_with_commit(tmp_path / "repo")
    weird = _write(repo / "a\nb" / "ref.md", f"see {NEEDLE}\n")
    _git(repo, "add", ".")

    hits = audit.scan_repos(tmp_path, NEEDLE)

    found = [hit for hit in hits if not hit.get("status")]
    assert found == [{"file": str(weird), "line": 1, "text": f"see {NEEDLE}"}], found


def test_scan_repos_reports_a_non_utf8_path_verbatim(tmp_path):
    """`git grep -z` prints non-UTF-8 path bytes raw; decoding must not replace them."""
    repo = _repo_with_commit(tmp_path / "repo")
    raw = os.fsencode(str(repo)) + b"/caf\xe9:old.md"
    with open(raw, "wb") as handle:
        handle.write(f"see {NEEDLE}\n".encode())
    _git(repo, "add", ".")

    hits = audit.scan_repos(tmp_path, NEEDLE)

    found = [hit for hit in hits if not hit.get("status")]
    assert found == [
        {"file": os.fsdecode(raw), "line": 1, "text": f"see {NEEDLE}"}
    ], found


def test_scan_repos_strips_cr_from_a_crlf_match(tmp_path):
    """A CRLF file's match text must not keep the trailing CR that splitlines() dropped."""
    repo = _repo_with_commit(tmp_path / "repo")
    crlf = repo / "crlf.md"
    crlf.write_bytes(f"first\r\nsee {NEEDLE}\r\n".encode())
    _git(repo, "add", ".")

    hits = audit.scan_repos(tmp_path, NEEDLE)

    found = [hit for hit in hits if not hit.get("status")]
    assert found == [{"file": str(crlf), "line": 2, "text": f"see {NEEDLE}"}], found


def test_repository_hits_name_the_full_checkout_path(tmp_path):
    """Two checkouts with the same basename must be tellable apart in the report."""
    repos = tmp_path / "repos"
    for relative in ("src/a/app", "work/b/app"):
        repo = _repo_with_commit(repos / relative)
        _write(repo / "notes.md", f"the old tree lives at {NEEDLE}\n")
        _git(repo, "add", ".")
    hits = audit.scan_repos(repos, NEEDLE)

    files = {hit["file"] for hit in hits if not hit.get("status")}
    assert files == {
        str(repos / "src/a/app/notes.md"),
        str(repos / "work/b/app/notes.md"),
    }, hits


def test_repository_grep_failure_notes_name_the_full_checkout_path(tmp_path, monkeypatch):
    """A failure note points at the checkout, not its ambiguous basename."""
    repo = _repo_with_commit(tmp_path / "work" / "b" / "app")

    def fail(*args, **kwargs):
        raise OSError("git unavailable")

    monkeypatch.setattr(audit, "_run_git_grep", fail)
    hits = audit.scan_repos(repo, NEEDLE)

    assert any(
        hit.get("status") and hit["file"] == f"{repo}/<unaudited>" for hit in hits
    ), hits


def _run_cli(*args):
    return subprocess.run(
        [sys.executable, str(SCRIPTS_DIR / "audit_legacy_references.py"), *args],
        capture_output=True,
        text=True,
        timeout=120,
    )


def test_cli_exits_zero_when_clean(tmp_path):
    empty = tmp_path / "empty"
    empty.mkdir()
    completed = _run_cli(
        "--path",
        str(tmp_path / "nothing-here"),
        "--units-dir",
        str(empty),
        "--cron-dir",
        str(empty),
        "--proc-root",
        str(empty),
        "--no-crontab",
        # a *complete* audit: without these two the run is partial and exits 6, not 0
        "--repos-root",
        str(empty),
        "--home",
        str(empty),
    )
    assert completed.returncode == 0, completed.stdout + completed.stderr
    assert "safe to remove" in completed.stdout


def test_cli_exits_one_and_lists_the_reference(tmp_path):
    units = tmp_path / "units"
    _write(units / "svc.service", f"WorkingDirectory={tmp_path}/old/src\n")
    completed = _run_cli(
        "--path",
        str(tmp_path / "old"),
        "--units-dir",
        str(units),
        "--cron-dir",
        str(tmp_path / "none"),
        "--proc-root",
        str(tmp_path / "none"),
        "--no-crontab",
    )
    assert completed.returncode == 1
    assert "do NOT delete" in completed.stdout
    assert "svc.service" in completed.stdout


def test_cli_gate_reports_a_doc_line_with_a_trailing_period(tmp_path):
    """The gate must not exit 0 while a README references `/srv/old.`."""
    repo = tmp_path / "repo"
    repo.mkdir()
    _write(repo / "README.md", "the old tree lived at /srv/old.\n")
    subprocess.run(["git", "init", "-q", str(repo)], check=True)
    subprocess.run(["git", "-C", str(repo), "add", "."], check=True)
    empty = tmp_path / "empty"
    empty.mkdir()

    completed = _run_cli(
        "--path",
        "/srv/old",
        "--units-dir",
        str(empty),
        "--cron-dir",
        str(empty),
        "--proc-root",
        str(empty),
        "--repos-root",
        str(tmp_path),
        "--home",
        str(empty),
        "--no-crontab",
    )

    assert completed.returncode == 1, completed.stdout + completed.stderr
    assert "README.md" in completed.stdout


def test_cli_gate_reports_a_doc_line_with_an_ellipsis(tmp_path):
    """The gate must not exit 0 while a README references `/srv/old...`."""
    repo = tmp_path / "repo"
    repo.mkdir()
    _write(repo / "README.md", "the old tree lived at /srv/old...\n")
    subprocess.run(["git", "init", "-q", str(repo)], check=True)
    subprocess.run(["git", "-C", str(repo), "add", "."], check=True)
    empty = tmp_path / "empty"
    empty.mkdir()

    completed = _run_cli(
        "--path",
        "/srv/old",
        "--units-dir",
        str(empty),
        "--cron-dir",
        str(empty),
        "--proc-root",
        str(empty),
        "--repos-root",
        str(tmp_path),
        "--home",
        str(empty),
        "--no-crontab",
    )

    assert completed.returncode == 1, completed.stdout + completed.stderr
    assert "README.md" in completed.stdout


def test_cli_gate_ignores_a_doc_line_with_an_extension_or_sibling(tmp_path):
    """`/srv/old.bak` and `/srv/old-loop` are different paths, so the gate stays clean."""
    repo = tmp_path / "repo"
    repo.mkdir()
    _write(
        repo / "README.md",
        "the old archive is at /srv/old.bak\n"
        "the double-dot archive is at /srv/old..bak\n"
        "and the sibling at /srv/old-loop\n",
    )
    subprocess.run(["git", "init", "-q", str(repo)], check=True)
    subprocess.run(["git", "-C", str(repo), "add", "."], check=True)
    empty = tmp_path / "empty"
    empty.mkdir()

    completed = _run_cli(
        "--path",
        "/srv/old",
        "--units-dir",
        str(empty),
        "--cron-dir",
        str(empty),
        "--proc-root",
        str(empty),
        "--repos-root",
        str(tmp_path),
        "--home",
        str(empty),
        "--no-crontab",
    )

    assert completed.returncode == 0, completed.stdout + completed.stderr
    assert "safe to remove" in completed.stdout


def test_cli_json_mode_is_parseable(tmp_path):

    units = tmp_path / "units"
    _write(units / "svc.service", f"X={tmp_path}/old\n")
    completed = _run_cli(
        "--path",
        str(tmp_path / "old"),
        "--units-dir",
        str(units),
        "--cron-dir",
        str(tmp_path / "none"),
        "--proc-root",
        str(tmp_path / "none"),
        "--no-crontab",
        "--json",
    )
    payload = json.loads(completed.stdout)
    assert payload["total"] >= 1
    assert completed.returncode == 1


# ---------------------------------------------------------------------------
# Fail-closed properties: a deletion gate that misses a reference is worse than no gate.
# ---------------------------------------------------------------------------


def test_nested_checkouts_are_found(tmp_path):
    """A repo one level deeper than --repos-root must still be audited."""
    deep = tmp_path / "work" / "tools"
    deep.mkdir(parents=True)
    subprocess.run(["git", "init", "-q", str(deep)], check=True)
    _write(deep / "notes.md", f"old tree: {NEEDLE}\n")
    subprocess.run(["git", "-C", str(deep), "add", "."], check=True)

    hits = audit.scan_repos(tmp_path, NEEDLE)

    assert [h for h in hits if "tools" in h["file"]], "the nested checkout was skipped"


def test_systemd_dropins_are_scanned(tmp_path):
    """`<unit>.service.d/override.conf` is how WorkingDirectory is overridden in practice."""
    dropin = tmp_path / "app.service.d"
    _write(dropin / "override.conf", f"[Service]\nWorkingDirectory={NEEDLE}\n")

    hits = audit.scan_units([tmp_path], NEEDLE)

    assert len(hits) == 1
    assert "override.conf" in hits[0]["file"]


def test_a_repo_that_cannot_be_audited_is_reported_not_skipped(tmp_path):
    """git grep exits >1 on failure; treating that as "no match" fails open."""
    broken = tmp_path / "broken"
    broken.mkdir()
    (broken / ".git").write_text("this is not a git directory\n")

    hits = audit.scan_repos(tmp_path, NEEDLE)

    assert hits, "an unaudited repository must surface as a finding"
    # The grep failure is what this test protects. An unreadable `.git` pointer is reported first
    # as well now, so the assertion must not depend on which note lands in hits[0].
    assert any("unaudited" in hit["file"] for hit in hits), hits


def test_explicit_units_dir_replaces_the_host_defaults(tmp_path):
    """A scoped scan must not silently also read the host's real unit directories."""
    empty = tmp_path / "empty"
    empty.mkdir()

    completed = _run_cli(
        "--path",
        str(tmp_path / "nothing"),
        "--units-dir",
        str(empty),
        "--cron-dir",
        str(empty),
        "--proc-root",
        str(empty),
        "--no-crontab",
        "--json",
    )

    payload = json.loads(completed.stdout)
    assert payload["units"] == [], "the host's unit dirs leaked into a scoped scan"


def test_the_default_cron_roots_include_the_system_crontab():
    """Scanning only cron *directories* misses /etc/crontab, where admin jobs live."""
    assert "/etc/crontab" in audit.DEFAULT_CRON_ROOTS


def test_a_file_in_the_cron_roots_is_scanned(tmp_path):
    """/etc/crontab is the system crontab *file*; scanning only directories missed it."""
    crontab = _write(tmp_path / "crontab", f"0 4 * * * cd {NEEDLE} && run\n")
    hits = audit.scan_cron([crontab], [], NEEDLE)
    assert len(hits) == 1
    assert hits[0]["file"].endswith("crontab")


def test_checkout_under_a_dot_directory_is_found(tmp_path):
    """`.local/src/tool` is a normal place for a checkout; the walk must not prune it."""
    deep = tmp_path / ".local" / "src" / "tool"
    deep.mkdir(parents=True)
    subprocess.run(["git", "init", "-q", str(deep)], check=True)
    _write(deep / "notes.md", f"{NEEDLE}\n")
    subprocess.run(["git", "-C", str(deep), "add", "."], check=True)

    assert [p for p in audit.find_repos(tmp_path) if p == deep], (
        "dot-directory checkout missed"
    )


def test_a_fifo_does_not_hang_the_scan(tmp_path):
    """Opening a FIFO with no writer blocks forever; only regular files may be read."""
    fifo = tmp_path / "pipe.conf"
    os.mkfifo(fifo)
    assert audit.scan_file(fifo, NEEDLE) == []


def test_repo_hits_keep_their_line_number(tmp_path):
    repo = tmp_path / "repo"
    repo.mkdir()
    subprocess.run(["git", "init", "-q", str(repo)], check=True)
    _write(repo / "notes.md", "first line\nsecond line\n" + f"{NEEDLE}\n")
    subprocess.run(["git", "-C", str(repo), "add", "."], check=True)

    hits = audit.scan_repos(tmp_path, NEEDLE)
    assert hits and hits[0]["line"] == 3, hits
    assert NEEDLE in hits[0]["text"]


def test_unscanned_roots_are_reported_as_not_scanned(tmp_path):
    """An empty list would read as "checked, clean" — the one thing a gate must not fake."""
    empty = tmp_path / "empty"
    empty.mkdir()
    completed = _run_cli(
        "--path",
        str(tmp_path / "nothing"),
        "--units-dir",
        str(empty),
        "--cron-dir",
        str(empty),
        "--proc-root",
        str(empty),
        "--no-crontab",
    )
    assert "NOT SCANNED" in completed.stdout
    # an unscanned root means "not established", never "clean"
    assert completed.returncode == 6

    payload = json.loads(
        _run_cli(
            "--path",
            str(tmp_path / "nothing"),
            "--units-dir",
            str(empty),
            "--cron-dir",
            str(empty),
            "--proc-root",
            str(empty),
            "--no-crontab",
            "--json",
        ).stdout
    )
    assert payload["repos"] is None, "an unscanned root must not look like an empty one"
    assert payload["dotfiles"] is None


def test_a_clone_inside_another_checkout_is_found(tmp_path):
    """The parent's git grep cannot see a nested clone (untracked), so the walk must descend."""
    outer = tmp_path / "outer"
    outer.mkdir()
    subprocess.run(["git", "init", "-q", str(outer)], check=True)
    inner = outer / "tools" / "dep"
    inner.mkdir(parents=True)
    subprocess.run(["git", "init", "-q", str(inner)], check=True)
    _write(inner / "notes.md", f"{NEEDLE}\n")
    subprocess.run(["git", "-C", str(inner), "add", "."], check=True)

    found = audit.find_repos(tmp_path)

    assert outer in found and inner in found, f"missing nested clone, got {found}"


def test_an_unreadable_cwd_is_reported_not_ignored(tmp_path, monkeypatch):
    """Permission denied on /proc/<pid>/cwd must not read as "no match"."""
    proc = tmp_path / "proc"
    blocked = proc / "555"
    blocked.mkdir(parents=True)
    (blocked / "cmdline").write_bytes(b"python\x00/app.py\x00")

    def denied(self, *args, **kwargs):
        if self.name == "cwd":
            raise PermissionError(13, "Permission denied", str(self))
        return real_readlink(self, *args, **kwargs)

    import os as _os

    real_readlink = _os.readlink
    monkeypatch.setattr(_os, "readlink", denied)

    hits = audit.scan_processes(proc, NEEDLE)

    monkeypatch.undo()
    assert hits, "an uninspected process must surface"
    assert "could not be inspected" in hits[0]["text"], hits[0]["text"]


def test_unreadable_processes_are_summarised_not_listed(tmp_path, monkeypatch):
    """A host running unprivileged has hundreds of these; 864 identical lines bury the signal."""
    proc = tmp_path / "proc"
    for pid in ("1", "2", "3"):
        entry = proc / pid
        entry.mkdir(parents=True)
        (entry / "cmdline").write_bytes(b"x\x00")

    import os as _os

    real_readlink = _os.readlink
    monkeypatch.setattr(
        _os,
        "readlink",
        lambda p, *a, **k: (_ for _ in ()).throw(PermissionError(13, "denied")),
    )
    hits = audit.scan_processes(proc, NEEDLE)
    monkeypatch.setattr(_os, "readlink", real_readlink)

    assert len(hits) == 1, hits
    assert "3 process(es)" in hits[0]["text"]


def test_an_unreadable_proc_root_is_a_status_note(tmp_path, monkeypatch, capsys):
    """A proc root that cannot be listed must be incomplete coverage, not a traceback."""
    proc = tmp_path / "proc"
    proc.mkdir()
    real_iterdir = Path.iterdir

    def denied(self):
        if self == proc:
            raise PermissionError(13, "Permission denied", str(self))
        return real_iterdir(self)

    monkeypatch.setattr(Path, "iterdir", denied)

    hits = audit.scan_processes(proc, NEEDLE)
    assert hits and hits[0].get("status") and "NOT audited" in hits[0]["text"], hits

    empty = tmp_path / "empty"
    empty.mkdir()
    code = audit.main([
        "--path", NEEDLE, "--proc-root", str(proc),
        "--units-dir", str(empty), "--cron-dir", str(empty),
        "--home", str(empty), "--repos-root", str(empty),
        "--no-crontab", "--json",
    ])
    report = json.loads(capsys.readouterr().out)

    assert code == 6, report
    assert report["notes"], report


def test_a_tilde_proc_root_is_expanded_before_scanning(tmp_path, monkeypatch, capsys):
    proc = tmp_path / "proc"
    pid = proc / "424242"
    pid.mkdir(parents=True)
    (pid / "cwd").symlink_to(NEEDLE + "/src")
    monkeypatch.setenv("HOME", str(tmp_path))
    empty = tmp_path / "empty"
    empty.mkdir()

    code = audit.main([
        "--path", NEEDLE, "--proc-root", "~/proc",
        "--units-dir", str(empty), "--cron-dir", str(empty),
        "--home", str(empty), "--repos-root", str(empty),
        "--no-crontab", "--json",
    ])
    report = json.loads(capsys.readouterr().out)

    assert code == 1, report
    assert any("424242" in hit["file"] for hit in report["processes"]), report


def test_a_partial_audit_does_not_exit_zero(tmp_path):
    """Exit 0 means "clean audit"; a root that was never scanned must not produce it."""
    empty = tmp_path / "empty"
    empty.mkdir()
    completed = _run_cli(
        "--path",
        str(tmp_path / "nothing-here"),
        "--units-dir",
        str(empty),
        "--cron-dir",
        str(empty),
        "--proc-root",
        str(empty),
        "--no-crontab",
    )
    assert completed.returncode == 6, completed.stdout
    assert "not a clean audit" in completed.stdout


def test_ci_work_directories_are_not_audited_as_repositories(tmp_path):
    """A GitHub Actions `_work` checkout is a build copy of this repo, not another project.

    Without this the audit reported 1040 references against copies of the tree it was about to
    delete — noise that buries the real ones.
    """
    runner_copy = (
        tmp_path / "runners" / "_work" / REPO_NAME_FOR_TEST / REPO_NAME_FOR_TEST
    )
    runner_copy.mkdir(parents=True)
    subprocess.run(["git", "init", "-q", str(runner_copy)], check=True)

    real = tmp_path / "project"
    real.mkdir()
    subprocess.run(["git", "init", "-q", str(real)], check=True)

    found = audit.find_repos(tmp_path)

    assert real in found
    assert runner_copy not in found, "a build copy must not count as another repository"


def test_a_sibling_path_is_not_a_reference(tmp_path):
    """`git grep --fixed-strings` is a substring match: /srv/old-loop is not /srv/old."""
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "notes.md").write_text(
        "the sibling lives at /srv/old-loop/data\nand the real one at /srv/old/data\n"
    )
    subprocess.run(["git", "init", "-q", str(repo)], check=True)
    subprocess.run(["git", "-C", str(repo), "add", "."], check=True)

    hits = audit.scan_repos(tmp_path, "/srv/old")

    texts = [h["text"] for h in hits if "old" in h["text"]]
    assert any("/srv/old/data" in t for t in texts), hits
    assert not any("/srv/old-loop" in t for t in texts), hits


def test_an_unreadable_directory_does_not_read_as_no_repositories(tmp_path):
    """A directory the walk cannot list must surface, not silently yield zero repositories."""
    blocked = tmp_path / "blocked"
    blocked.mkdir()
    (blocked / "hidden").mkdir()
    real = tmp_path / "fine"
    real.mkdir()
    subprocess.run(["git", "init", "-q", str(real)], check=True)

    unreadable: list[str] = []
    real_walk = os.walk

    def walk_with_a_failure(root, *args, **kwargs):
        onerror = kwargs.get("onerror")
        if onerror:
            onerror(PermissionError(13, "Permission denied", str(blocked)))
        return real_walk(root, *args, **kwargs)

    os.walk = walk_with_a_failure
    try:
        found = audit.find_repos(tmp_path, unreadable=unreadable)
    finally:
        os.walk = real_walk

    assert real in found, "the readable repository must still be found"
    assert unreadable, "an unlistable directory must be recorded, not ignored"


def test_a_summary_note_is_not_a_reference(tmp_path):
    """A status note must not drive exit 1 — the documented exit 6 has to stay reachable."""
    home = tmp_path / "home"
    home.mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()
    (home / "linked").symlink_to(outside, target_is_directory=True)
    empty = tmp_path / "empty"
    empty.mkdir()

    completed = _run_cli(
        "--path",
        "/nonexistent-needle",
        "--home",
        str(home),
        "--units-dir",
        str(empty),
        "--cron-dir",
        str(empty),
        "--proc-root",
        str(empty),
        "--repos-root",
        str(empty),
        "--no-crontab",
        "--json",
    )
    payload = json.loads(completed.stdout)

    assert payload["total"] == 0, payload
    assert payload["notes"], "the symlinked directory must be reported as a note"
    assert completed.returncode == 6, completed.returncode


def test_a_needle_with_a_stray_space_is_normalized(tmp_path):
    """`--path "/srv/old "` matched nothing anywhere and reached "safe to remove"."""
    assert audit.normalize_needle("  /srv/old  ") == "/srv/old"
    assert audit.normalize_needle("/srv/old/") == "/srv/old"
    assert audit.normalize_needle("/srv/x/../old") == "/srv/old"
    assert audit.normalize_needle("") == ""


def test_the_needle_still_matches_the_real_reference(tmp_path):
    """Normalizing must not break the match it exists to protect."""
    units = tmp_path / "units"
    units.mkdir()
    (units / "svc.service").write_text("WorkingDirectory=/srv/old\n")

    hits = audit.scan_units([str(units)], audit.normalize_needle(" /srv/old "))

    assert hits, "a normalized needle must still find the unit"


def test_an_unreadable_file_is_a_status_note(tmp_path, monkeypatch):
    """Stat-readable but not content-readable must not read as clean."""
    target = tmp_path / "svc.service"
    target.write_text("WorkingDirectory=/srv/old\n")

    # Simulated, not chmod: under root DAC override a chmod(0o000) file stays readable, so the
    # regression test would fail on a correct scanner in a privileged container.
    real_open = Path.open

    def denied(self, *args, **kwargs):
        if self.name == "svc.service":
            raise PermissionError(13, "Permission denied")
        return real_open(self, *args, **kwargs)

    monkeypatch.setattr(Path, "open", denied)
    try:
        hits = audit.scan_file(target, "/srv/old")
    finally:
        monkeypatch.undo()

    assert hits and hits[0].get("status"), hits


def test_a_signalled_git_grep_is_unaudited(tmp_path, monkeypatch):
    """A negative return code (OOM kill) is not "no match"."""
    repo = tmp_path / "repo"
    repo.mkdir()
    subprocess.run(["git", "init", "-q", str(repo)], check=True)

    real = audit._run_git_grep

    def killed(argv, limit, timeout=120.0):
        # Only `git grep` dies abnormaly. Failing every subprocess made the assertion pass for the
        # wrong reason: the configuration inspection reported its own incomplete-audit note, and a
        # non-empty stderr produced one more, so the signal handling this test names was never the
        # thing being checked.
        if "grep" in argv:
            return -9, "", "", False
        return real(argv, limit, timeout)

    monkeypatch.setattr(audit, "_run_git_grep", killed)
    hits = audit.scan_repos(tmp_path, "/srv/old")
    monkeypatch.setattr(audit, "_run_git_grep", real)

    assert any(h.get("status") for h in hits), hits


def test_the_defaults_cover_vendor_units_and_periodic_cron():
    assert "/usr/lib/systemd/system" in audit.DEFAULT_UNIT_DIRS
    assert "/etc/cron.weekly" in audit.DEFAULT_CRON_ROOTS
    assert "/etc/cron.monthly" in audit.DEFAULT_CRON_ROOTS


def test_the_needle_keeps_the_supplied_spelling_of_a_symlink(tmp_path):
    """`resolve()` would rewrite /srv/old to its target and miss the unit that names it."""
    real = tmp_path / "checkout"
    real.mkdir()
    link = tmp_path / "old"
    link.symlink_to(real)

    assert audit.normalize_needle(str(link)) == str(link)


def test_an_unprobeable_file_is_a_status_note(tmp_path):
    """A suffix the scanner does not know, which cannot be probed, must be reported.

    The suffix matters: with no suffix at all, `TEXT_SUFFIXES` contains the empty string and
    `_is_probably_text` answers True without ever touching the file — the injected failure would
    then reach `read_text` instead, and the test would still pass if unreadable probes silently
    returned False again. `.dat` forces the probe path.
    """
    target = tmp_path / "unlisted.dat"
    target.write_text("WorkingDirectory=/srv/old\n")
    assert target.suffix not in audit.TEXT_SUFFIXES

    real_open = Path.open

    def denied(self, *args, **kwargs):
        if self.name == "unlisted.dat":
            raise PermissionError(13, "Permission denied")
        return real_open(self, *args, **kwargs)

    Path.open = denied
    try:
        hits = audit.scan_file(target, "/srv/old")
    finally:
        Path.open = real_open

    assert hits and hits[0].get("status"), hits


def test_an_unlistable_unit_directory_is_a_status_note(tmp_path, monkeypatch):
    units = tmp_path / "units"
    units.mkdir()
    real_scandir = os.scandir

    def denied(path):
        if Path(path) == units:
            raise PermissionError(13, "Permission denied")
        return real_scandir(path)

    monkeypatch.setattr(audit.os, "scandir", denied)
    hits = audit.scan_units([str(units)], "/srv/old")

    assert hits and hits[0].get("status"), hits


def test_path_and_mount_units_are_scanned(tmp_path):
    """A `.path` or `.mount` unit names a directory directly; omitting them loses a reference."""
    units = tmp_path / "units"
    units.mkdir()
    (units / "watch.path").write_text("PathExists=/srv/old/data\n")
    (units / "data.mount").write_text("What=/srv/old\n")

    hits = audit.scan_units([str(units)], "/srv/old")

    found = {Path(h["file"]).name for h in hits}
    assert {"watch.path", "data.mount"} <= found, found


def test_a_pruned_directory_is_policy_reporting_not_an_incomplete_audit(tmp_path, capsys):
    """Policy pruning is reported, but it is not an unscanned root and must not force exit 6.

    `SKIP_DIR_NAMES` skips vendor/cache directories by name. A normal home containing `.cache`
    must still be able to produce a clean exit 0; the omission is visible in the separate
    `pruned` list, while genuinely unscanned roots stay in `notes`.
    """
    needle = str(tmp_path / "old-checkout")
    home = tmp_path / "home"
    (home / ".cache" / "junk").mkdir(parents=True)
    _write(home / ".cache" / "junk" / "x.txt", "nothing to see")
    (Path(needle)).mkdir()

    empty = tmp_path / "empty"
    empty.mkdir()
    code = audit.main([
        "--path", needle, "--home", str(home), "--units-dir", str(empty),
        "--cron-dir", str(empty), "--proc-root", str(empty), "--repos-root", str(empty),
        "--no-crontab", "--json",
    ])
    payload = json.loads(capsys.readouterr().out)
    assert payload["total"] == 0, payload
    assert payload["notes"] == [], payload
    assert "pruned directories" in payload["pruned"][0]["file"], payload
    assert code == 0, payload


def _run_with_crontab(tmp_path, crontab_script: str) -> subprocess.CompletedProcess:
    """Run the audit with a stub `crontab` on PATH, so the unreadable case is reproducible."""
    stub_dir = tmp_path / "bin"
    stub_dir.mkdir(parents=True, exist_ok=True)
    stub = stub_dir / "crontab"
    stub.write_text(crontab_script)
    stub.chmod(0o755)
    old = tmp_path / "old-checkout"
    old.mkdir(exist_ok=True)
    for name in ("units", "cron", "proc", "home", "repos"):
        (tmp_path / name).mkdir(exist_ok=True)
    return subprocess.run(
        [
            sys.executable,
            str(SCRIPTS_DIR / "audit_legacy_references.py"),
            "--path",
            str(old),
            "--units-dir",
            str(tmp_path / "units"),
            "--cron-dir",
            str(tmp_path / "cron"),
            "--proc-root",
            str(tmp_path / "proc"),
            "--home",
            str(tmp_path / "home"),
            "--repos-root",
            str(tmp_path / "repos"),
        ],
        capture_output=True,
        text=True,
        check=False,
        env={**os.environ, "PATH": f"{stub_dir}{os.pathsep}{os.environ.get('PATH', '')}"},
    )


def test_an_unreadable_crontab_is_an_incomplete_audit(tmp_path):
    """A failing `crontab` is not an empty crontab.

    Measured before the fix: a stub exiting 1 with "cannot open" produced
    "no references found — the path is safe to remove" and **exit 0**, meaning a deletion gate
    declared a tree safe after failing to read the crontab at all.
    """
    result = _run_with_crontab(tmp_path, "#!/bin/sh\necho 'crontab: cannot open' >&2\nexit 1\n")
    assert result.returncode == 6, (result.returncode, result.stdout[-400:])
    assert "could not be read" in result.stdout


def test_no_crontab_for_this_user_is_a_complete_answer(tmp_path):
    """"no crontab for <user>" means there is none to scan — that stays a clean audit."""
    result = _run_with_crontab(tmp_path, "#!/bin/sh\necho 'no crontab for tester' >&2\nexit 1\n")
    assert result.returncode == 0, (result.returncode, result.stdout[-400:])


def test_a_readable_crontab_is_scanned(tmp_path):
    result = _run_with_crontab(tmp_path, "#!/bin/sh\nexit 0\n")
    assert result.returncode == 0, (result.returncode, result.stdout[-400:])


def test_a_non_utf8_crontab_is_decoded_instead_of_aborting(tmp_path):
    result = _run_with_crontab(
        tmp_path,
        "#!/bin/sh\nprintf '# \\377\\n'\nexit 0\n",
    )
    assert result.returncode == 0, (result.returncode, result.stdout[-400:], result.stderr[-400:])
    assert "safe to remove" in result.stdout
    assert "Traceback" not in result.stderr


def test_admin_user_units_are_scanned_by_default():
    """An inactive user service in /etc/systemd/user starts later and pulls the tree back."""
    assert "/etc/systemd/user" in audit.DEFAULT_UNIT_DIRS
    assert "/run/systemd/user" in audit.DEFAULT_UNIT_DIRS


def test_a_similar_absolute_path_is_not_a_reference():
    """Both boundaries matter: `/backup/srv/old` is a different path from `/srv/old`."""
    assert audit._matches(f"WorkingDirectory={NEEDLE}", NEEDLE)
    assert not audit._matches(f"WorkingDirectory={NEEDLE}-loop", NEEDLE)
    assert not audit._matches(f"WorkingDirectory=/backup{NEEDLE}", NEEDLE)


def test_a_directory_symlink_is_reported_and_its_target_matched(tmp_path):
    """os.walk does not descend directory symlinks, so they must be reported, not silently skipped."""
    tree = tmp_path / "home"
    tree.mkdir()
    old = tmp_path / "old-checkout"
    old.mkdir()
    (old / "keep.txt").write_text("x")
    (tree / "appdata").symlink_to(old)

    hits = audit.scan_tree(tree, str(old))

    files = [hit for hit in hits if not hit.get("status")]
    notes = [hit for hit in hits if hit.get("status")]
    assert files, "the symlink itself points into the tree and is a reference"
    assert notes, "either way, the omission must be reported"


def test_a_symlinked_file_is_a_reference_through_its_target(tmp_path):
    """The needle can live in the link target while the file's own content says nothing."""
    old = tmp_path / "old-checkout"
    old.mkdir()
    (old / "deploy.service").write_text("[Unit]\n")
    unit_dir = tmp_path / "units"
    unit_dir.mkdir()
    (unit_dir / "foo.service").symlink_to(old / "deploy.service")

    hits = audit.scan_file(unit_dir / "foo.service", str(old))

    assert any("symlink" in hit["text"] for hit in hits), hits


def test_an_explicit_root_that_does_not_exist_is_not_clean(tmp_path):
    """A typo'd root used to print "none" and still exit 0 ("safe to remove")."""
    old = tmp_path / "old-checkout"
    old.mkdir()
    missing_home = tmp_path / "hom"  # deliberately not created
    result = subprocess.run(
        [
            sys.executable,
            str(SCRIPTS_DIR / "audit_legacy_references.py"),
            "--path",
            str(old),
            "--home",
            str(missing_home),
            "--units-dir",
            str(tmp_path),
            "--cron-dir",
            str(tmp_path),
            "--proc-root",
            str(tmp_path),
            "--repos-root",
            str(tmp_path),
            "--no-crontab",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 6, (result.returncode, result.stdout[-400:])
    assert "missing or is not a directory" in result.stdout


def test_a_regular_file_is_not_a_valid_directory_root(tmp_path):
    """A file passed as --home exists, so the old check accepted it — and scanned nothing."""
    old = tmp_path / "old-checkout"
    old.mkdir()
    a_file = _write(tmp_path / "not-a-dir", "x")
    result = subprocess.run(
        [
            sys.executable,
            str(SCRIPTS_DIR / "audit_legacy_references.py"),
            "--path",
            str(old),
            "--home",
            str(a_file),
            "--units-dir",
            str(tmp_path),
            "--cron-dir",
            str(tmp_path),
            "--proc-root",
            str(tmp_path),
            "--repos-root",
            str(tmp_path),
            "--no-crontab",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 6, (result.returncode, result.stdout[-400:])
    assert "not a directory" in result.stdout


def test_git_grep_runs_without_colour(tmp_path, monkeypatch):
    """`color.grep=always` wrapped matches in ANSI, and the escape broke the boundary check."""
    seen: list[list[str]] = []
    real_run = subprocess.run
    real_grep = audit._run_git_grep

    def spy(argv, limit, timeout=120.0):
        if "grep" in argv:
            seen.append(argv)
        return real_grep(argv, limit, timeout)

    monkeypatch.setattr(audit, "_run_git_grep", spy)
    repo = tmp_path / "repo"
    repo.mkdir()
    real_run(["git", "init", "-q", str(repo)], check=True)
    _write(repo / "notes.md", f"the old tree lives at {NEEDLE}\n")
    real_run(["git", "-C", str(repo), "add", "."], check=True)

    audit.scan_repos(tmp_path, NEEDLE)

    assert any("--color=never" in cmd for cmd in seen), seen


def test_a_relative_symlink_target_is_matched(tmp_path):
    """`../../../srv/old/deploy/x.service` starts with dots; the raw target failed the boundary."""
    old_tree = tmp_path / "srv" / "old"
    old_tree.mkdir(parents=True)
    (old_tree / "deploy.service").write_text("[Unit]\n")
    units = tmp_path / "units"
    units.mkdir()
    link = units / "foo.service"
    link.symlink_to(Path("..") / "srv" / "old" / "deploy.service")

    hits = audit.scan_file(link, str(old_tree))

    assert any("symlink" in hit["text"] for hit in hits), hits


def test_a_device_symlink_inside_a_repo_root_is_reported(tmp_path):
    """A checkout reachable only through a symlink must be an omission, not silence."""
    outside = tmp_path / "outside"
    repo = outside / "checkout"
    repo.mkdir(parents=True)
    subprocess.run(["git", "init", "-q", str(repo)], check=True)
    _write(repo / "notes.md", f"old tree: {NEEDLE}\n")
    subprocess.run(["git", "-C", str(repo), "add", "."], check=True)
    root = tmp_path / "repos"
    root.mkdir()
    (root / "linked").symlink_to(repo)

    unreadable: list[str] = []
    audit.find_repos(root, unreadable=unreadable)

    assert any("symlinked" in entry for entry in unreadable), unreadable


def test_the_excluded_checkout_does_not_report_itself(tmp_path):
    """Pruning inside the excluded tree used to leak out as an "incomplete audit" note."""
    old = tmp_path / "old-checkout"
    (old / "models").mkdir(parents=True)
    _write(old / "models" / "w.bin", "weights")
    home = tmp_path / "home"
    home.mkdir()

    hits = audit.scan_tree(home, str(old), exclude=old)
    nested = audit.scan_tree(old, str(old), exclude=old)

    assert not [h for h in hits if h.get("status")], hits
    assert nested == [], nested


def test_a_symlinked_path_prefix_still_excludes_the_audited_tree(tmp_path):
    """`/home` -> `/var/home`: the walk root is resolved, the exclude must match it too."""
    real = tmp_path / "real"
    old = real / "old-checkout"
    old.mkdir(parents=True)
    home = tmp_path / "home"
    home.symlink_to(real, target_is_directory=True)
    needle = str(home / "old-checkout")
    _write(old / "inside.conf", f"WorkingDirectory={needle}\n")

    hits = audit.scan_tree(home, needle, exclude=Path(needle))

    assert hits == [], hits


def test_a_symlinked_repos_root_does_not_scan_the_excluded_checkout(tmp_path):
    real = tmp_path / "real"
    old_repo = real / "old-checkout"
    old_repo.mkdir(parents=True)
    subprocess.run(["git", "init", "-q", str(old_repo)], check=True)
    _write(old_repo / "notes.md", f"{NEEDLE}\n")
    subprocess.run(["git", "-C", str(old_repo), "add", "."], check=True)
    repos = tmp_path / "repos"
    repos.symlink_to(real, target_is_directory=True)
    needle = str(repos / "old-checkout")

    assert audit.find_repos(repos, exclude=Path(needle)) == []
    assert audit.scan_repos(repos, needle, exclude=Path(needle)) == []


def test_a_crontab_line_that_references_the_tree_is_reported(tmp_path):
    """The empty-crontab test above would still pass if successful output were thrown away."""
    needle = str(tmp_path / "old-checkout")
    (tmp_path / "old-checkout").mkdir()
    for name in ("units", "cron", "proc", "home", "repos"):
        (tmp_path / name).mkdir(exist_ok=True)
    stub_dir = tmp_path / "bin"
    stub_dir.mkdir()
    stub = stub_dir / "crontab"
    # a successful read containing a real reference
    stub.write_text(f"#!/bin/sh\necho '* * * * * /usr/bin/backup {needle}/data'\nexit 0\n")
    stub.chmod(0o755)

    result = subprocess.run(
        [
            sys.executable,
            str(SCRIPTS_DIR / "audit_legacy_references.py"),
            "--path",
            needle,
            "--units-dir",
            str(tmp_path / "units"),
            "--cron-dir",
            str(tmp_path / "cron"),
            "--proc-root",
            str(tmp_path / "proc"),
            "--home",
            str(tmp_path / "home"),
            "--repos-root",
            str(tmp_path / "repos"),
        ],
        capture_output=True,
        text=True,
        check=False,
        env={**os.environ, "PATH": f"{stub_dir}{os.pathsep}{os.environ.get('PATH', '')}"},
    )
    assert result.returncode == 1, (result.returncode, result.stdout[-400:])
    assert "crontab" in result.stdout


def test_a_systemd_ignored_failure_prefix_is_still_a_reference(tmp_path):
    """`ExecStart=-/srv/old/bin/app` marks "ignore failure" — the dash is not a path character."""
    unit = _write(tmp_path / "a.service", f"ExecStart=-{NEEDLE}/bin/app\n")
    env_file = _write(tmp_path / "b.service", f"EnvironmentFile=-{NEEDLE}/.env\n")

    assert audit.scan_file(unit, NEEDLE), "the prefixed ExecStart must match"
    assert audit.scan_file(env_file, NEEDLE), "the prefixed EnvironmentFile must match"


def test_a_dash_inside_a_path_segment_still_blocks_the_match():
    """Only a dash that starts a token is allowed; `a-/srv/old` is a different path."""
    assert audit._matches(f"ExecStart=-{NEEDLE}/app", NEEDLE)
    assert not audit._matches("x-/srv/old", NEEDLE)


def test_a_tracked_file_symlink_into_the_tree_is_found(tmp_path):
    """`git grep` skips symlink entries, so the target has to be inspected explicitly."""
    old = tmp_path / "old-checkout"
    old.mkdir()
    (old / "deploy.sh").write_text("#!/bin/sh\n")
    repo = tmp_path / "repo"
    (repo / "scripts").mkdir(parents=True)
    subprocess.run(["git", "init", "-q", str(repo)], check=True)
    (repo / "scripts" / "deploy.sh").symlink_to(old / "deploy.sh")
    subprocess.run(["git", "-C", str(repo), "add", "scripts/deploy.sh"], check=True)

    hits = audit.scan_repos(tmp_path, str(old))

    assert any("symlink" in hit["text"] for hit in hits), hits


def test_a_relative_units_dir_still_matches_a_relative_symlink(tmp_path, monkeypatch):
    """A relative root used to produce a relative target that can never match an absolute needle."""
    old = tmp_path / "old-checkout"
    old.mkdir()
    (old / "app.service").write_text("[Unit]\n")
    units = tmp_path / "units"
    units.mkdir()
    (units / "app.service").symlink_to(Path("..") / "old-checkout" / "app.service")

    monkeypatch.chdir(tmp_path)
    hits = audit.scan_units([Path("units")], str(old))

    assert any("symlink" in hit["text"] for hit in hits), hits


# grep.heading is intentionally a negative probe: Git accepts unknown config keys, but the
# installed Git does not apply this key. Keep actual match content/line numbers in the contract.
@pytest.mark.parametrize("setting", ["grep.column", "grep.heading", "core.quotePath"])
def test_repo_output_settings_cannot_hide_a_reference(tmp_path, setting):
    repo = tmp_path / "repo"
    repo.mkdir()
    subprocess.run(["git", "init", "-q", str(repo)], check=True)
    subprocess.run(["git", "-C", str(repo), "config", setting, "true"], check=True)
    _write(repo / "notes.md", f"WorkingDirectory={NEEDLE}/app\n")
    subprocess.run(["git", "-C", str(repo), "add", "."], check=True)

    hits = audit.scan_repos(repo, NEEDLE)

    assert any(
        not hit.get("status") and hit["line"] == 1 and NEEDLE in hit["text"]
        for hit in hits
    ), hits


def test_runtime_system_unit_defaults_are_actually_scanned(tmp_path, monkeypatch, capsys):
    runtime = tmp_path / "runtime-system"
    _write(runtime / "app.service.d" / "override.conf", f"WorkingDirectory={NEEDLE}\n")
    empty = tmp_path / "empty"
    empty.mkdir()
    real_scan_units = audit.scan_units

    def isolated_scan(dirs, needle):
        # Exercise main's real defaults without reading or writing host unit directories.
        redirected = [runtime if str(path) == "/run/systemd/system" else empty for path in dirs]
        return real_scan_units(redirected, needle)

    monkeypatch.setattr(audit, "scan_units", isolated_scan)
    code = audit.main([
        "--path", NEEDLE, "--cron-dir", str(empty), "--proc-root", str(empty),
        "--home", str(empty), "--repos-root", str(empty), "--no-crontab", "--json",
    ])
    report = json.loads(capsys.readouterr().out)

    assert code == 1, report
    assert any("override.conf" in hit["file"] for hit in report["units"]), report


@pytest.mark.parametrize("suffix", [".d", ".wants", ".requires"])
def test_linked_unit_directories_reference_their_target(tmp_path, suffix):
    old = tmp_path / "old-checkout"
    target = old / "config"
    target.mkdir(parents=True)
    filename = "override.conf" if suffix == ".d" else "app.service"
    _write(target / filename, "[Unit]\nDescription=No literal checkout path\n")
    units = tmp_path / "units"
    units.mkdir()
    link = units / f"app.service{suffix}"
    link.symlink_to(target, target_is_directory=True)

    hits = audit.scan_units([units], str(old))

    assert any(hit["file"] == str(link) and "symlink" in hit["text"] for hit in hits), hits


@pytest.mark.parametrize("category", ["dotfiles", "cron"])
def test_linked_scan_roots_cannot_resolve_away_dependencies(tmp_path, monkeypatch, capsys, category):
    old = tmp_path / "old-checkout"
    old.mkdir()
    _write(old / "empty.conf", "no checkout path here\n")
    link = tmp_path / "external-link"
    link.symlink_to(old, target_is_directory=True)
    empty = tmp_path / "empty"
    empty.mkdir()
    # Keep the category under test isolated, including the process table and repo discovery.
    arguments = ["--path", str(old), "--units-dir", str(empty), "--proc-root", str(empty),
                 "--repos-root", str(empty), "--no-crontab", "--json"]
    arguments.extend(["--home", str(link if category == "dotfiles" else empty)])
    arguments.extend(["--cron-dir", str(link if category == "cron" else empty)])

    code = audit.main(arguments)
    report = json.loads(capsys.readouterr().out)

    assert code == 1, report
    assert any(hit["file"] == str(link) and "symlink" in hit["text"]
               for hit in report[category]), report


@pytest.mark.parametrize("directory", [
    "/usr/lib/systemd/user", "/usr/local/lib/systemd/user", "/usr/local/lib/systemd/system",
    "/usr/share/systemd/user", "/usr/local/share/systemd/user",
    "/etc/systemd/system.control", "/run/systemd/system.control", "/run/systemd/transient",
    "/run/systemd/generator.early", "/run/systemd/generator", "/run/systemd/generator.late",
    "/etc/systemd/system.attached", "/run/systemd/system.attached",
])
def test_documented_systemd_default_locations_are_scanned(tmp_path, monkeypatch, capsys, directory):
    target = tmp_path / "units"
    _write(target / "app.service", f"WorkingDirectory={NEEDLE}\n")
    empty = tmp_path / "empty"
    empty.mkdir()
    real_scan_units = audit.scan_units

    def isolated_scan(dirs, needle):
        return real_scan_units([target if str(path) == directory else empty for path in dirs], needle)

    monkeypatch.setattr(audit, "scan_units", isolated_scan)
    code = audit.main(["--path", NEEDLE, "--cron-dir", str(empty), "--proc-root", str(empty),
                       "--home", str(empty), "--repos-root", str(empty), "--no-crontab", "--json"])
    report = json.loads(capsys.readouterr().out)

    assert code == 1, report
    assert report["units"], report


@pytest.mark.parametrize("source", ["config-home", "config-dirs", "data-home", "data-dirs",
                                    "runtime-user", "runtime-control", "runtime-transient",
                                    "runtime-early", "runtime-generator", "runtime-late", "unit-path"])
def test_environment_systemd_locations_are_scanned(tmp_path, monkeypatch, capsys, source):
    root = tmp_path / "custom"
    suffix = {
        "config-home": "systemd/user", "config-dirs": "systemd/user",
        "data-home": "systemd/user", "data-dirs": "systemd/user",
        "runtime-user": "systemd/user", "runtime-control": "systemd/user.control",
        "runtime-transient": "systemd/transient", "runtime-early": "systemd/generator.early",
        "runtime-generator": "systemd/generator", "runtime-late": "systemd/generator.late",
        "unit-path": "",
    }[source]
    variable = {
        "config-home": "XDG_CONFIG_HOME", "config-dirs": "XDG_CONFIG_DIRS",
        "data-home": "XDG_DATA_HOME", "data-dirs": "XDG_DATA_DIRS", "unit-path": "SYSTEMD_UNIT_PATH",
    }.get(source, "XDG_RUNTIME_DIR")
    monkeypatch.setenv(variable, str(root))
    _write(root / suffix / "app.service", f"WorkingDirectory={NEEDLE}\n")
    empty = tmp_path / "empty"
    empty.mkdir()
    real_scan_units = audit.scan_units

    def isolated_scan(dirs, needle):
        return real_scan_units([path if Path(path).is_relative_to(root) else empty
                                for path in dirs], needle)

    monkeypatch.setattr(audit, "scan_units", isolated_scan)
    code = audit.main(["--path", NEEDLE, "--cron-dir", str(empty), "--proc-root", str(empty),
                       "--home", str(empty), "--repos-root", str(empty), "--no-crontab", "--json"])
    report = json.loads(capsys.readouterr().out)

    assert code == 1, report
    assert report["units"], report


@pytest.mark.parametrize("tracked", [False, True])
def test_repo_file_symlinks_outside_the_tree_are_not_silently_skipped(tmp_path, tracked):
    repo = tmp_path / "repo"
    repo.mkdir()
    subprocess.run(["git", "init", "-q", str(repo)], check=True)
    target = _write(tmp_path / "external.conf", f"WorkingDirectory={NEEDLE}\n")
    (repo / "config.conf").symlink_to(target)
    if tracked:
        subprocess.run(["git", "-C", str(repo), "add", "."], check=True)

    hits = audit.scan_repos(repo, NEEDLE)

    assert any(not hit.get("status") for hit in hits), hits
    assert any(NEEDLE in hit["text"] for hit in hits), hits


@pytest.mark.parametrize("failure", ["exit", "timeout", "readlink"])
def test_repo_symlink_inspection_failures_are_incomplete(tmp_path, monkeypatch, failure):
    repo = tmp_path / "repo"
    repo.mkdir()
    subprocess.run(["git", "init", "-q", str(repo)], check=True)
    link = repo / "config.conf"
    link.symlink_to(NEEDLE + "/missing.conf")
    subprocess.run(["git", "-C", str(repo), "add", "."], check=True)
    real_bounded = audit._run_capture_bounded
    real_readlink = os.readlink

    def bounded(argv, limit, timeout=120.0, errors="replace"):
        if "ls-files" in argv:
            if failure == "exit":
                return 128, "", "index unreadable", False
            if failure == "timeout":
                raise subprocess.TimeoutExpired(argv, 120)
        return real_bounded(argv, limit, timeout, errors)

    def readlink(path, *args, **kwargs):
        if Path(path) == link and failure == "readlink":
            raise PermissionError(13, "Permission denied", str(path))
        return real_readlink(path, *args, **kwargs)

    monkeypatch.setattr(audit, "_run_capture_bounded", bounded)
    monkeypatch.setattr(audit.os, "readlink", readlink)

    hits = audit.scan_repos(repo, NEEDLE)

    assert any(hit.get("status") for hit in hits), hits


@pytest.mark.parametrize("dropin", [False, True])
def test_dangling_unit_symlinks_still_reference_the_tree(tmp_path, dropin):
    units = tmp_path / "units"
    relative = "app.service.d/override.conf" if dropin else "app.service"
    link = units / relative
    link.parent.mkdir(parents=True)
    link.symlink_to(NEEDLE + "/missing.conf")

    hits = audit.scan_units([units], NEEDLE)

    assert any(not hit.get("status") for hit in hits), hits


def test_pruned_repository_search_directories_are_policy_not_incomplete(tmp_path, capsys):
    repo = tmp_path / "_work" / "consumer"
    repo.mkdir(parents=True)
    subprocess.run(["git", "init", "-q", str(repo)], check=True)
    _write(repo / "config.conf", f"WorkingDirectory={NEEDLE}\n")

    hits = audit.scan_repos(tmp_path, NEEDLE)

    assert not any(hit.get("status") for hit in hits), hits
    assert any(hit.get("policy") for hit in hits), hits

    empty = tmp_path / "empty"
    empty.mkdir()
    code = audit.main([
        "--path", str(tmp_path / "old-checkout"), "--repos-root", str(tmp_path),
        "--units-dir", str(empty), "--cron-dir", str(empty), "--proc-root", str(empty),
        "--home", str(empty), "--no-crontab", "--json",
    ])
    payload = json.loads(capsys.readouterr().out)

    assert code == 0, payload
    assert payload["notes"] == [], payload
    assert any("pruned directories" in entry["file"] for entry in payload["pruned"]), payload


@pytest.mark.parametrize(
    "option", ["--units-dir", "--cron-dir", "--proc-root", "--home", "--repos-root"]
)
def test_empty_explicit_optional_roots_are_not_clean(tmp_path, option):
    empty = tmp_path / "empty"
    empty.mkdir()
    arguments = ["--path", NEEDLE, "--no-crontab", "--json"]
    for flag in ("--units-dir", "--cron-dir", "--proc-root", "--home", "--repos-root"):
        arguments.extend([flag, "" if flag == option else str(empty)])

    result = _run_cli(*arguments)

    payload = json.loads(result.stdout)
    assert result.returncode == 6, result.stdout + result.stderr
    assert any(
        "blank entries are missing roots" in note["text"] for note in payload["notes"]
    ), payload


def test_bare_repositories_are_discovered_and_inspected(tmp_path):
    """A `git clone --mirror` copy has no worktree, but its alternates and config still depend."""
    old = tmp_path / "old-checkout"
    (old / "objects" / "info").mkdir(parents=True)
    (old / "hooks").mkdir()
    mirror = tmp_path / "mirror.git"
    subprocess.run(["git", "init", "-q", "--bare", str(mirror)], check=True)
    _write(mirror / "objects" / "info" / "alternates", str(old / "objects") + "\n")
    subprocess.run(
        ["git", "-C", str(mirror), "config", "core.hooksPath", str(old / "hooks")],
        check=True,
    )

    assert mirror in audit.find_repos(tmp_path)
    assert audit._git_dir(mirror) == mirror
    hits = audit.scan_repos(tmp_path, str(old))

    assert any(
        not hit.get("status") and "alternates" in hit["file"] and "alternate" in hit["text"]
        for hit in hits
    ), hits
    assert any(
        not hit.get("status") and "config" in hit["file"] and str(old) in hit["text"]
        for hit in hits
    ), hits
    # Worktree-only git ls-files/git grep passes must not fail and report the bare repo incomplete.
    assert not any(hit.get("status") for hit in hits), hits


def test_repo_vendor_trees_are_excluded_but_root_ignored_files_stay_searchable(tmp_path):
    repo = tmp_path / "repo"
    repo.mkdir()
    subprocess.run(["git", "init", "-q", str(repo)], check=True)
    _write(repo / ".gitignore", "node_modules/\n.venv/\n.env\n")
    _write(repo / "node_modules" / "dep" / "package.json", f"{NEEDLE}\n")
    (repo / "node_modules" / "dep" / "linked.sh").symlink_to(NEEDLE + "/deploy.sh")
    _write(repo / ".venv" / "lib" / "pkg" / "mod.py", f"{NEEDLE}\n")
    _write(repo / ".env", f"{NEEDLE}\n")

    hits = audit.scan_repos(tmp_path, NEEDLE)

    refs = [hit for hit in hits if not hit.get("status") and not hit.get("policy")]
    assert any(hit["file"].endswith("/.env") for hit in refs), hits
    assert not any(
        "node_modules" in hit["file"] or ".venv" in hit["file"] for hit in refs
    ), hits
    assert not any(hit.get("status") for hit in hits), hits


def test_repo_vendor_pathspec_keeps_source_directories_searchable(tmp_path):
    repo = tmp_path / "repo"
    repo.mkdir()
    subprocess.run(["git", "init", "-q", str(repo)], check=True)
    _write(repo / ".gitignore", "node_modules/\n")
    relative_paths = [
        "app/models/config.py",
        "build/deploy.sh",
        "dist/bundle.js",
        "checkpoints/state.json",
        ".local/state.txt",
    ]
    for index, relative in enumerate(relative_paths):
        _write(repo / relative, f"{NEEDLE} {index}\n")
    _write(repo / "node_modules" / "dep" / "package.json", f"{NEEDLE}\n")
    subprocess.run(["git", "-C", str(repo), "add", "app", "build", "dist", "checkpoints", ".local"], check=True)

    hits = audit.scan_repos(tmp_path, NEEDLE)

    files = [hit["file"] for hit in hits if not hit.get("status") and not hit.get("policy")]
    for relative in relative_paths:
        assert any(path.endswith("/" + relative) for path in files), (relative, hits)
    assert not any("node_modules" in path for path in files), hits


def test_all_repo_vendor_names_are_policy_pruned_and_reported(tmp_path):
    assert audit.REPO_VENDOR_DIR_NAMES == frozenset(audit.REPO_SEARCH_SKIP - {".git"})
    for source_dir in ("models", "build", "dist", "checkpoints", ".local"):
        assert source_dir not in audit.REPO_SEARCH_SKIP
    repo = tmp_path / "repo"
    (repo / ".next").mkdir(parents=True)
    subprocess.run(["git", "init", "-q", str(repo)], check=True)
    _write(repo / "notes.md", "clean\n")
    subprocess.run(["git", "-C", str(repo), "add", "."], check=True)

    hits = audit.scan_repos(tmp_path, NEEDLE)

    policy = [hit for hit in hits if hit.get("policy")]
    assert policy, hits
    assert any(".next" in hit.get("text", "") for hit in policy), policy
    assert not any(hit.get("status") for hit in hits), hits


def test_a_symlink_read_failure_is_not_a_clean_file(tmp_path, monkeypatch):
    old = tmp_path / "old-checkout"
    target = _write(old / "empty.conf", "no literal reference\n")
    link = tmp_path / "link.conf"
    link.symlink_to(target)
    real_readlink = os.readlink

    def denied(path, *args, **kwargs):
        if Path(path) == link:
            raise PermissionError(13, "Permission denied", str(path))
        return real_readlink(path, *args, **kwargs)

    monkeypatch.setattr(audit.os, "readlink", denied)

    hits = audit.scan_file(link, str(old))

    assert any(hit.get("status") for hit in hits), hits


@pytest.mark.parametrize("relation", ["wants", "requires"])
def test_unit_dependency_directory_links_are_scanned(tmp_path, relation):
    units = tmp_path / "units"
    link = units / f"multi-user.target.{relation}" / "app.service"
    link.parent.mkdir(parents=True)
    link.symlink_to(NEEDLE + "/missing.service")

    hits = audit.scan_units([units], NEEDLE)

    assert any(not hit.get("status") for hit in hits), hits


def test_repository_discovery_rechecks_cannot_swallow_listing_errors(tmp_path, monkeypatch):
    repo = tmp_path / "consumer"
    repo.mkdir()
    subprocess.run(["git", "init", "-q", str(repo)], check=True)
    real_listdir = os.listdir

    def denied(path):
        if Path(path) == repo:
            raise PermissionError(13, "Permission denied", str(path))
        return real_listdir(path)

    monkeypatch.setattr(audit.os, "listdir", denied)

    hits = audit.scan_repos(tmp_path, NEEDLE)

    assert any(hit.get("status") for hit in hits), hits


def test_git_grep_read_errors_cannot_masquerade_as_no_matches(tmp_path, monkeypatch):
    repo = tmp_path / "consumer"
    repo.mkdir()
    subprocess.run(["git", "init", "-q", str(repo)], check=True)
    def unreadable(argv, limit, timeout=120.0):
        # Git reports unreadable worktree files on stderr but can still exit 1 (no matches).
        return 1, "", "error: config.conf: Permission denied\n", False

    monkeypatch.setattr(audit, "_run_git_grep", unreadable)

    hits = audit.scan_repos(repo, NEEDLE)

    assert any(hit.get("status") for hit in hits), hits


def test_relative_invocation_of_the_audit_is_exempt_as_an_ancestor(tmp_path, monkeypatch):
    """`python3 scripts/audit_legacy_references.py --path …` must not report itself.

    Measured on d93983a: invoked with a *relative* script path the audit reported its own invoking
    shell as a live reference, because the ancestor exemption matched only the absolute script path.
    The bare filename is enough for an ancestor, whose PID membership already proves the chain.
    """
    proc = tmp_path / "proc"
    ancestor = proc / str(os.getppid())
    ancestor.mkdir(parents=True)
    old_tree = tmp_path / "old-checkout"
    old_tree.mkdir()
    (ancestor / "cmdline").write_bytes(
        f"python3\x00scripts/{audit.SELF_NAME}\x00--path\x00{old_tree}\x00".encode()
    )

    hits = audit.scan_processes(proc, str(old_tree))

    assert hits == [], hits


def test_an_unrelated_process_naming_the_script_is_still_reported(tmp_path):
    """The bare-name exemption is for ancestors only; `tail -f …audit….log` stays a reference."""
    proc = tmp_path / "proc"
    other = proc / "4242"
    other.mkdir(parents=True)
    old_tree = tmp_path / "old-checkout"
    old_tree.mkdir()
    (other / "cmdline").write_bytes(
        f"tail\x00-f\x00{audit.SELF_NAME}.log\x00{old_tree}/data\x00".encode()
    )

    hits = audit.scan_processes(proc, str(old_tree))

    assert len(hits) == 1, hits


# ---------------------------------------------------------------------------
# A root that IS a link into the tree — and a link two hops away from it.
# "I traversed it" is not "I inspected it": the link is the dependency, and the
# files inside need not spell the audited path at all.
# ---------------------------------------------------------------------------


def test_a_linked_units_dir_is_inspected_before_traversal(tmp_path):
    """`--units-dir -> /srv/old/systemd` was listed through the link and never judged itself."""
    old = tmp_path / "old-checkout"
    _write(old / "systemd" / "app.service", "[Service]\nExecStart=/usr/bin/app\n")
    units_link = tmp_path / "units-link"
    units_link.symlink_to(old, target_is_directory=True)
    empty = tmp_path / "empty"
    empty.mkdir()

    completed = _run_cli(
        "--path",
        str(old),
        "--units-dir",
        str(units_link),
        "--cron-dir",
        str(empty),
        "--proc-root",
        str(empty),
        "--no-crontab",
        "--repos-root",
        str(empty),
        "--home",
        str(empty),
        "--json",
    )
    report = json.loads(completed.stdout)

    assert completed.returncode == 1, (completed.returncode, report)
    assert any(
        hit["file"] == str(units_link)
        and "symlink" in hit["text"]
        and not hit.get("status")
        for hit in report["units"]
    ), report


def test_a_linked_repos_root_is_not_silently_excluded(tmp_path):
    """`--repos-root -> /srv/old` resolved straight onto the exclude and searched nothing."""
    old = tmp_path / "old-checkout"
    _write(old / "notes.md", "no checkout path here\n")
    repos_link = tmp_path / "repos-link"
    repos_link.symlink_to(old, target_is_directory=True)
    empty = tmp_path / "empty"
    empty.mkdir()

    completed = _run_cli(
        "--path",
        str(old),
        "--units-dir",
        str(empty),
        "--cron-dir",
        str(empty),
        "--proc-root",
        str(empty),
        "--no-crontab",
        "--repos-root",
        str(repos_link),
        "--home",
        str(empty),
        "--json",
    )
    report = json.loads(completed.stdout)

    assert completed.returncode == 1, (completed.returncode, report)
    assert any(
        hit["file"] == str(repos_link)
        and "symlink" in hit["text"]
        and not hit.get("status")
        for hit in report["repos"]
    ), report


def test_a_repos_root_that_resolves_to_the_audited_tree_is_not_clean(tmp_path):
    """Auditing only the tree that is about to be deleted says nothing about its consumers."""
    old = tmp_path / "old-checkout"
    old.mkdir()
    empty = tmp_path / "empty"
    empty.mkdir()

    completed = _run_cli(
        "--path",
        str(old),
        "--units-dir",
        str(empty),
        "--cron-dir",
        str(empty),
        "--proc-root",
        str(empty),
        "--no-crontab",
        "--repos-root",
        str(old),
        "--home",
        str(empty),
    )

    assert completed.returncode == 6, (completed.returncode, completed.stdout[-400:])


def test_a_unit_symlink_through_a_linked_parent_is_a_reference(tmp_path):
    """`app.service -> /opt/active/app.service` where `/opt/active -> /srv/old`: neither hop names it."""
    old = tmp_path / "old-checkout"
    _write(old / "app.service", "[Service]\nExecStart=/usr/bin/app\n")
    active = tmp_path / "active"
    active.symlink_to(old, target_is_directory=True)
    units = tmp_path / "units"
    units.mkdir()
    (units / "app.service").symlink_to(active / "app.service")

    hits = audit.scan_file(units / "app.service", str(old))

    assert any("symlink" in hit["text"] and not hit.get("status") for hit in hits), hits


def test_a_repo_file_symlink_through_a_linked_parent_is_a_reference(tmp_path):
    """The same two hops inside a checkout: git grep skips links, so the link itself must be judged."""
    repo = tmp_path / "repo"
    repo.mkdir()
    subprocess.run(["git", "init", "-q", str(repo)], check=True)
    old = tmp_path / "old-checkout"
    _write(old / "conf.ini", "key=value\n")
    active = tmp_path / "active"
    active.symlink_to(old, target_is_directory=True)
    (repo / "config.ini").symlink_to(active / "conf.ini")
    subprocess.run(["git", "-C", str(repo), "add", "."], check=True)

    hits = audit.scan_repos(repo, str(old))

    assert any(not hit.get("status") for hit in hits), hits
    assert any("symlink" in hit["text"] for hit in hits), hits


def test_a_directory_symlink_through_a_linked_parent_is_a_reference(tmp_path):
    """A scanned tree's directory link is the same two hops; it was reported as unsearched only."""
    old = tmp_path / "old-checkout"
    _write(old / "data" / "x.txt", "x")
    active = tmp_path / "active"
    active.symlink_to(old, target_is_directory=True)
    home = tmp_path / "home"
    home.mkdir()
    (home / "appdata").symlink_to(active)

    hits = audit.scan_tree(home, str(old))

    assert any(not hit.get("status") for hit in hits), hits


# ---------------------------------------------------------------------------
# Dependencies that are not the last path component: a worktree's `.git`
# pointer, and a plain directory reached through a linked parent.
# ---------------------------------------------------------------------------


def _make_worktree_of_the_tree(tmp_path: Path) -> tuple[Path, Path]:
    """A checkout of a repository whose Git metadata lives inside the old checkout."""
    old = tmp_path / "old-checkout"
    main = old / "project"
    main.mkdir(parents=True)
    subprocess.run(["git", "init", "-q", str(main)], check=True)
    _write(main / "readme.md", "main\n")
    subprocess.run(["git", "-C", str(main), "add", "."], check=True)
    subprocess.run(
        ["git", "-C", str(main), "-c", "user.email=test@example.invalid",
         "-c", "user.name=test", "commit", "-qm", "init"],
        check=True,
    )
    worktrees = tmp_path / "worktrees"
    worktrees.mkdir()
    worktree = worktrees / "wt"
    subprocess.run(["git", "-C", str(main), "worktree", "add", "-q", str(worktree)], check=True)
    _write(worktree / "readme.md", "clean worktree content\n")
    return old, worktree


def test_a_linked_worktree_reports_its_gitdir_dependency(tmp_path):
    """A worktree's `.git` is a file; git grep and git ls-files never read it."""
    old, worktree = _make_worktree_of_the_tree(tmp_path)

    hits = audit.scan_repos(tmp_path / "worktrees", str(old))

    assert any(
        hit["file"] == str(worktree / ".git")
        and "gitdir" in hit["text"]
        and not hit.get("status")
        for hit in hits
    ), hits


def test_the_cli_reports_a_linked_worktree_as_a_reference(tmp_path):
    """Clean worktree content carried the run to exit 0 while its Git metadata sat in the tree."""
    old, worktree = _make_worktree_of_the_tree(tmp_path)
    empty = tmp_path / "empty"
    empty.mkdir()

    completed = _run_cli(
        "--path",
        str(old),
        "--units-dir",
        str(empty),
        "--cron-dir",
        str(empty),
        "--proc-root",
        str(empty),
        "--no-crontab",
        "--repos-root",
        str(tmp_path / "worktrees"),
        "--home",
        str(empty),
        "--json",
    )
    report = json.loads(completed.stdout)

    assert completed.returncode == 1, (completed.returncode, report)
    assert any(
        hit["file"] == str(worktree / ".git")
        and "gitdir" in hit["text"]
        and not hit.get("status")
        for hit in report["repos"]
    ), report


def test_a_relative_gitdir_behind_a_linked_parent_is_a_reference(tmp_path):
    """git writes `../../.git/modules/x` for a submodule; two hops later it is the old checkout."""
    old = tmp_path / "old-checkout"
    (old / "super" / ".git" / "modules" / "vendor" / "lib").mkdir(parents=True)
    active = tmp_path / "active"
    active.symlink_to(old, target_is_directory=True)
    checkout = tmp_path / "vendor" / "lib"
    checkout.mkdir(parents=True)
    _write(checkout / ".git", "gitdir: ../../active/super/.git/modules/vendor/lib\n")

    hits = audit.scan_git_pointer(checkout, str(old))

    assert any("gitdir" in hit["text"] and not hit.get("status") for hit in hits), hits


def test_a_nul_byte_in_a_gitdir_pointer_is_reported_unaudited(tmp_path):
    """`gitdir: /x\\x00y` must give a NOT audited status note, not a ValueError traceback."""
    old = tmp_path / "old-checkout"
    old.mkdir()
    repos = tmp_path / "repos"
    repo = repos / "broken"
    repo.mkdir(parents=True)
    pointer = repo / ".git"
    pointer.write_bytes(b"gitdir: /x\x00y\n")

    assert audit._git_dir(repo) is None
    hits = audit.scan_repos(repos, str(old))

    assert any(
        hit.get("status")
        and hit["file"] == str(pointer)
        and "NOT audited" in hit.get("text", "")
        for hit in hits
    ), hits
    empty = tmp_path / "empty"
    empty.mkdir()
    completed = _run_cli(
        "--path",
        str(old),
        "--units-dir",
        str(empty),
        "--cron-dir",
        str(empty),
        "--proc-root",
        str(empty),
        "--no-crontab",
        "--repos-root",
        str(repos),
        "--home",
        str(empty),
        "--json",
    )

    assert completed.returncode == 6, (
        completed.returncode,
        completed.stderr[-300:],
        completed.stdout[-300:],
    )
    report = json.loads(completed.stdout)
    assert any(
        hit.get("status")
        and "gitdir" in hit.get("text", "")
        and "NOT audited" in hit.get("text", "")
        for hit in report["notes"]
    ), report["notes"]


def test_a_nul_byte_in_commondir_is_reported_unaudited(tmp_path):
    """A NUL in `.git/commondir` must not crash metadata passes; it is NOT audited."""
    old = tmp_path / "old-checkout"
    old.mkdir()
    repos = tmp_path / "repos"
    repo = _repo_with_commit(repos / "repo")
    gitdir = repo / ".git"
    marker = gitdir / "commondir"
    marker.write_bytes(b"/x\x00y\n")

    assert audit._common_git_dir(gitdir) == gitdir
    hits = audit.scan_repos(repos, str(old))

    assert any(
        hit.get("status") and "NOT audited" in hit.get("text", "")
        for hit in hits
    ), hits
    empty = tmp_path / "empty"
    empty.mkdir()
    completed = _run_cli(
        "--path",
        str(old),
        "--units-dir",
        str(empty),
        "--cron-dir",
        str(empty),
        "--proc-root",
        str(empty),
        "--no-crontab",
        "--repos-root",
        str(repos),
        "--home",
        str(empty),
        "--json",
    )

    assert completed.returncode == 6, (
        completed.returncode,
        completed.stderr[-300:],
        completed.stdout[-300:],
    )
    report = json.loads(completed.stdout)
    assert any(
        hit.get("status") and "NOT audited" in hit.get("text", "")
        for hit in report["notes"]
    ), report["notes"]


def test_a_units_dir_under_a_linked_parent_is_inspected(tmp_path):
    """`--units-dir /opt/active/units` is a plain directory; only its parent is the link."""
    old = tmp_path / "old-checkout"
    _write(old / "units" / "app.service", "[Service]\nExecStart=/usr/bin/app\n")
    active = tmp_path / "active"
    active.symlink_to(old, target_is_directory=True)
    empty = tmp_path / "empty"
    empty.mkdir()

    completed = _run_cli(
        "--path",
        str(old),
        "--units-dir",
        str(active / "units"),
        "--cron-dir",
        str(empty),
        "--proc-root",
        str(empty),
        "--no-crontab",
        "--repos-root",
        str(empty),
        "--home",
        str(empty),
        "--json",
    )
    report = json.loads(completed.stdout)

    assert completed.returncode == 1, (completed.returncode, report)
    assert any(
        hit["file"] == str(active / "units")
        and "resolves to" in hit["text"]
        and not hit.get("status")
        for hit in report["units"]
    ), report


def test_a_home_root_under_a_linked_parent_is_inspected(tmp_path):
    """The dotfiles root is resolved away before os.walk, so its link must be judged first."""
    old = tmp_path / "old-checkout"
    _write(old / "home" / ".bashrc", "export PATH=$PATH\n")
    active = tmp_path / "active"
    active.symlink_to(old, target_is_directory=True)
    empty = tmp_path / "empty"
    empty.mkdir()

    completed = _run_cli(
        "--path",
        str(old),
        "--units-dir",
        str(empty),
        "--cron-dir",
        str(empty),
        "--proc-root",
        str(empty),
        "--no-crontab",
        "--repos-root",
        str(empty),
        "--home",
        str(active / "home"),
        "--json",
    )
    report = json.loads(completed.stdout)

    assert completed.returncode == 1, (completed.returncode, report)
    assert any(
        hit["file"] == str(active / "home")
        and "resolves to" in hit["text"]
        and not hit.get("status")
        for hit in report["dotfiles"]
    ), report


def test_a_repos_root_under_a_linked_parent_is_inspected(tmp_path):
    """`--repos-root /opt/active/repos`: resolution lands in the tree and the walk skips it all."""
    old = tmp_path / "old-checkout"
    (old / "repos").mkdir(parents=True)
    active = tmp_path / "active"
    active.symlink_to(old, target_is_directory=True)
    empty = tmp_path / "empty"
    empty.mkdir()

    completed = _run_cli(
        "--path",
        str(old),
        "--units-dir",
        str(empty),
        "--cron-dir",
        str(empty),
        "--proc-root",
        str(empty),
        "--no-crontab",
        "--repos-root",
        str(active / "repos"),
        "--home",
        str(empty),
        "--json",
    )
    report = json.loads(completed.stdout)

    assert completed.returncode == 1, (completed.returncode, report)
    assert any(
        hit["file"] == str(active / "repos")
        and "resolves to" in hit["text"]
        and not hit.get("status")
        for hit in report["repos"]
    ), report


def test_a_resolution_failure_is_not_a_clean_file(tmp_path, monkeypatch):
    """A chain that cannot be resolved was not audited; that is not the same as "no link"."""
    old = tmp_path / "old-checkout"
    old.mkdir()
    target = _write(tmp_path / "home" / ".config", "clean content\n")

    def unresolvable(self, *args, **kwargs):
        raise OSError(40, "Too many levels of symbolic links")

    with monkeypatch.context() as patch:
        # Scoped to the one call under test: Path.resolve is shared with pytest itself.
        patch.setattr(audit.Path, "resolve", unresolvable)
        hits = audit.scan_file(target, str(old))

    assert hits and hits[0].get("status"), hits
    assert "NOT audited" in hits[0]["text"]


# ---------------------------------------------------------------------------
# A root the caller named inside the tree. Everything it holds disappears
# along with the path, so a clean result there is not evidence about anything.
# ---------------------------------------------------------------------------

ROOT_OPTIONS = {
    "units": "--units-dir",
    "cron": "--cron-dir",
    "dotfiles": "--home",
    "repos": "--repos-root",
    "processes": "--proc-root",
}


def _roots_with(flagged: Path, empty: Path, category: str) -> list[str]:
    """All five roots, with the one under test pointed at ``flagged``."""
    arguments: list[str] = []
    for key, option in ROOT_OPTIONS.items():
        arguments.extend([option, str(flagged if key == category else empty)])
    return arguments


@pytest.mark.parametrize("category", sorted(ROOT_OPTIONS))
def test_an_explicit_root_inside_the_tree_is_not_clean(tmp_path, category):
    """`--home /srv/old/home` scans what is deleted next, then said "safe to remove"."""
    old = tmp_path / "old-checkout"
    inside = old / "inside"
    inside.mkdir(parents=True)
    empty = tmp_path / "empty"
    empty.mkdir()

    completed = _run_cli(
        "--path", str(old), "--no-crontab", *_roots_with(inside, empty, category), "--json"
    )
    report = json.loads(completed.stdout)

    assert completed.returncode == 6, (completed.returncode, report)
    notes = [note for note in report["notes"] if note["file"] == str(inside)]
    assert notes, report
    assert "lies inside the path that is about to be deleted" in notes[0]["text"], notes
    assert "not a clean audit" in notes[0]["text"], notes


@pytest.mark.parametrize("category", sorted(ROOT_OPTIONS))
def test_an_explicit_root_that_is_the_tree_itself_is_not_clean(tmp_path, category):
    """The root and the audited path are the same directory: nothing outside was examined."""
    old = tmp_path / "old-checkout"
    (old / "inside").mkdir(parents=True)
    empty = tmp_path / "empty"
    empty.mkdir()

    completed = _run_cli(
        "--path", str(old), "--no-crontab", *_roots_with(old, empty, category), "--json"
    )
    report = json.loads(completed.stdout)

    assert completed.returncode == 6, (completed.returncode, report)
    notes = [note for note in report["notes"] if note["file"] == str(old)]
    assert notes, report
    assert "IS the path that is about to be deleted" in notes[0]["text"], notes
    assert "not a clean audit" in notes[0]["text"], notes


def test_a_default_root_inside_the_tree_does_not_force_incompleteness(tmp_path, monkeypatch, capsys):
    """Only roots the caller named count: a host default is not a declaration of scope."""
    old = tmp_path / "old-checkout"
    (old / "units").mkdir(parents=True)
    empty = tmp_path / "empty"
    empty.mkdir()
    monkeypatch.setattr(audit, "default_unit_dirs", lambda: [str(old / "units")])

    code = audit.main(
        [
            "--path",
            str(old),
            "--cron-dir",
            str(empty),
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
    report = json.loads(capsys.readouterr().out)

    assert code == 0, report
    assert not [note for note in report["notes"] if note["file"] == str(old / "units")], report


def test_a_root_inside_the_tree_is_found_through_a_linked_needle(tmp_path):
    """`--path` keeps the spelling it was given, so the tree can also be named by a link."""
    old = tmp_path / "old-checkout"
    _write(old / "home" / ".bashrc", "export PATH=$PATH\n")
    alias = tmp_path / "active"
    alias.symlink_to(old, target_is_directory=True)
    empty = tmp_path / "empty"
    empty.mkdir()

    completed = _run_cli(
        "--path",
        str(alias),
        "--no-crontab",
        *_roots_with(old / "home", empty, "dotfiles"),
        "--json",
    )
    report = json.loads(completed.stdout)

    assert completed.returncode == 6, (completed.returncode, report)
    notes = [note for note in report["notes"] if note["file"] == str(old / "home")]
    assert notes, report
    assert "lies inside the path that is about to be deleted" in notes[0]["text"], notes


def _git(repo: Path, *args: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        ["git", "-C", str(repo), "-c", "user.email=t@t", "-c", "user.name=t", *args],
        capture_output=True,
        text=True,
        timeout=120,
    )


def _repo_with_commit(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    _git(path, "init", "-q")
    (path / "data.txt").write_text("x\n")
    _git(path, "add", ".")
    _git(path, "commit", "-qm", "init")
    return path


def test_a_shared_clone_reports_its_alternate_object_store(tmp_path):
    """`git clone --shared` borrows objects from a repository; that pointer is not worktree content."""
    source = _repo_with_commit(tmp_path / "old-checkout" / "project")
    clone = tmp_path / "survivor"
    subprocess.run(
        ["git", "clone", "-q", "--shared", str(source), str(clone)],
        capture_output=True,
        text=True,
        timeout=120,
        check=True,
    )
    # The clone's own files are clean: deleting the source would silently corrupt it.
    assert not any("old-checkout" in child.read_text() for child in clone.glob("*.txt"))

    # Through the existing scanner: this must fail on a head without alternates support for the
    # real reason (no hits), not merely because a new helper is absent.
    hits = audit.scan_repos(tmp_path, str(tmp_path / "old-checkout"))

    assert any(not hit.get("status") for hit in hits), hits
    assert any("alternate" in hit["text"] for hit in hits), hits


def test_a_relative_alternate_is_resolved_from_the_object_database(tmp_path):
    """`objects/info/alternates` paths are relative to the object database, not to the checkout."""
    clone = _repo_with_commit(tmp_path / "survivor")
    (tmp_path / "old checkout" / "objects").mkdir(parents=True)
    # `current` is a symlink, so only resolving the path reveals the dependency: the lexical form
    # never contains the needle. This is what makes the resolve step load-bearing.
    (tmp_path / "current").symlink_to(tmp_path / "old checkout")
    _write(clone / ".git" / "objects" / "info" / "alternates", "../../../current/objects\n")

    # The needle must be the resolved location: the lexical form ("…/current/objects") never
    # contains it, so only the resolve step can find this dependency.
    hits = audit.scan_alternates(clone, str(tmp_path / "old checkout"))

    assert hits, hits
    assert any("resolves to" in hit["text"] for hit in hits if not hit.get("status")), hits


def test_a_nul_byte_in_an_alternate_is_reported_unaudited(tmp_path):
    """`objects/info/alternates` with `/x\\x00y` must give NOT audited, not a ValueError."""
    old = tmp_path / "old-checkout"
    old.mkdir()
    repo = _repo_with_commit(tmp_path / "repos" / "survivor")
    index = repo / ".git" / "objects" / "info" / "alternates"
    index.parent.mkdir(parents=True, exist_ok=True)
    index.write_bytes(b"/x\x00y\n")

    hits = audit.scan_repos(tmp_path / "repos", str(old))

    assert any(
        hit.get("status")
        and "alternate object store could not be resolved" in hit.get("text", "")
        and "NOT audited" in hit.get("text", "")
        for hit in hits
    ), hits
    empty = tmp_path / "empty"
    empty.mkdir()
    completed = _run_cli(
        "--path",
        str(old),
        "--units-dir",
        str(empty),
        "--cron-dir",
        str(empty),
        "--proc-root",
        str(empty),
        "--no-crontab",
        "--repos-root",
        str(tmp_path / "repos"),
        "--home",
        str(empty),
        "--json",
    )

    assert completed.returncode == 6, (
        completed.returncode,
        completed.stderr[-300:],
        completed.stdout[-300:],
    )
    report = json.loads(completed.stdout)
    assert any(
        hit.get("status")
        and "alternate object store could not be resolved" in hit.get("text", "")
        for hit in report["notes"]
    ), report["notes"]


def test_a_chained_alternate_is_followed(tmp_path, monkeypatch):
    """An alternate can itself borrow from another store; one hop is not enough.

    Unit level on purpose: `middle` must live outside the scanned root, otherwise the test passes
    because `middle` itself is scanned rather than because the chain was followed.
    """
    middle = _repo_with_commit(tmp_path)
    _write(
        middle / ".git" / "objects" / "info" / "alternates",
        f"{tmp_path / 'old-checkout' / 'objects'}\n",
    )
    clone = _repo_with_commit(tmp_path / "survivor")
    _write(clone / ".git" / "objects" / "info" / "alternates", f"{middle / '.git' / 'objects'}\n")

    hits = audit.scan_alternates(clone, str(tmp_path / "old-checkout"))

    assert any("old-checkout" in hit["text"] for hit in hits if not hit.get("status")), hits


def test_an_unreadable_alternates_file_is_not_clean(tmp_path, monkeypatch):
    """An alternates file that cannot be read must be reported, never skipped."""
    clone = _repo_with_commit(tmp_path / "survivor")
    index = _write(clone / ".git" / "objects" / "info" / "alternates", "/elsewhere/objects\n")
    real_read = audit._read_metadata

    def boom(path, limit=audit.MAX_METADATA_BYTES):
        if path == index:
            raise PermissionError("denied")
        return real_read(path, limit)

    monkeypatch.setattr(audit, "_read_metadata", boom)

    hits = audit.scan_alternates(clone, str(tmp_path / "old-checkout"))

    assert hits and hits[0].get("status"), hits


def test_the_cli_reports_a_shared_clone_as_a_reference(tmp_path):
    """CLI level: a shared clone whose files are clean must not let the audit exit 0."""
    source = _repo_with_commit(tmp_path / "old-checkout" / "project")
    subprocess.run(
        ["git", "clone", "-q", "--shared", str(source), str(tmp_path / "survivor")],
        capture_output=True,
        text=True,
        timeout=120,
        check=True,
    )
    empty = tmp_path / "empty"
    empty.mkdir()

    result = _run_cli(
        "--path", str(tmp_path / "old-checkout"),
        "--units-dir", str(empty),
        "--cron-dir", str(empty),
        "--home", str(empty),
        "--repos-root", str(tmp_path),
        "--proc-root", str(empty),
        "--no-crontab",
        "--json",
    )

    assert result.returncode == 1, (result.returncode, result.stdout[-400:])


def test_a_linked_worktree_reports_alternates_of_its_common_store(tmp_path):
    """A linked worktree borrows objects through the *common* directory, not its own metadata dir."""
    source = _repo_with_commit(tmp_path / "old-checkout" / "project")
    survivor = tmp_path / "survivor"
    subprocess.run(
        ["git", "clone", "-q", "--shared", str(source), str(survivor)],
        capture_output=True, text=True, timeout=120, check=True,
    )
    linked = tmp_path / "linked"
    _git(survivor, "worktree", "add", "-q", str(linked), "-b", "wt-branch")

    # The worktree's own metadata dir has no objects/info/alternates at all; the borrowed store is
    # recorded one level up, in the common directory named by `commondir`. Materialise the iterator:
    # `glob()` is always truthy, so asserting on it directly would verify nothing.
    assert list((survivor / ".git" / "worktrees").glob("*/objects/info/alternates")) == []
    hits = audit.scan_alternates(linked, str(tmp_path / "old-checkout"))

    assert any(not hit.get("status") for hit in hits), hits
    assert any("alternate" in hit["text"] for hit in hits), hits


def test_alternate_cli_scan_of_only_a_linked_worktree_is_not_clean(tmp_path):
    """CLI level: the scan root holds *only* the linked worktree, never the clone that owns it.

    Keeping the owning clone outside the root is the point: if it were inside, the audit would find
    the alternates through the clone itself and the test would pass without exercising the worktree
    path at all.
    """
    source = _repo_with_commit(tmp_path / "old-checkout" / "project")
    survivor = tmp_path / "outside" / "survivor"
    survivor.parent.mkdir(parents=True)
    subprocess.run(
        ["git", "clone", "-q", "--shared", str(source), str(survivor)],
        capture_output=True, text=True, timeout=120, check=True,
    )
    rooted = tmp_path / "rooted"
    rooted.mkdir()
    linked = rooted / "linked"
    _git(survivor, "worktree", "add", "-q", str(linked), "-b", "wt-branch")
    empty = tmp_path / "empty"
    empty.mkdir()

    result = _run_cli(
        "--path", str(tmp_path / "old-checkout"),
        "--units-dir", str(empty), "--cron-dir", str(empty), "--home", str(empty),
        "--repos-root", str(rooted), "--proc-root", str(empty), "--no-crontab", "--json",
    )

    assert result.returncode == 1, (result.returncode, result.stdout[-400:])


def test_a_truncated_alternate_chain_is_not_a_clean_inventory(tmp_path, monkeypatch):
    """Exhausting the chain bound must report incomplete coverage instead of silently stopping."""
    first = _repo_with_commit(tmp_path / "first")
    second = _repo_with_commit(tmp_path / "second")
    # `first` borrows from `second`, and `second` borrows from the tree: the dependency sits two hops
    # away, behind a bound that we shrink so one store stays pending.
    _write(second / ".git" / "objects" / "info" / "alternates", f"{tmp_path / 'old-checkout' / 'objects'}\n")
    _write(first / ".git" / "objects" / "info" / "alternates", f"{second / '.git' / 'objects'}\n")
    clone = _repo_with_commit(tmp_path / "survivor")
    _write(clone / ".git" / "objects" / "info" / "alternates", f"{first / '.git' / 'objects'}\n")
    monkeypatch.setattr(audit, "MAX_ALTERNATE_CHAIN", 1)

    hits = audit.scan_alternates(clone, str(tmp_path / "old-checkout"))

    assert any(hit.get("status") for hit in hits), hits
    assert any("uninspected" in hit["text"] for hit in hits), hits


def test_a_symlinked_object_store_is_a_reference(tmp_path):
    """`.git/objects` as a directory symlink into the tree: no alternates file records that."""
    clone = _repo_with_commit(tmp_path / "survivor")
    source_objects = tmp_path / "old-checkout" / "objects"
    source_objects.mkdir(parents=True)
    objects = clone / ".git" / "objects"
    subprocess.run(["rm", "-rf", str(objects)], check=True)
    objects.symlink_to(source_objects)

    hits = audit.scan_alternates(clone, str(tmp_path / "old-checkout"))

    assert any(not hit.get("status") for hit in hits), hits
    assert any("symlink" in hit["text"] for hit in hits), hits


def test_the_cli_reports_a_symlinked_object_store(tmp_path):
    """CLI level: a clean worktree whose object store is a link must not exit 0."""
    clone = _repo_with_commit(tmp_path / "survivor")
    source_objects = tmp_path / "old-checkout" / "objects"
    source_objects.mkdir(parents=True)
    objects = clone / ".git" / "objects"
    subprocess.run(["rm", "-rf", str(objects)], check=True)
    objects.symlink_to(source_objects)
    empty = tmp_path / "empty"
    empty.mkdir()

    result = _run_cli(
        "--path", str(tmp_path / "old-checkout"),
        "--units-dir", str(empty), "--cron-dir", str(empty), "--home", str(empty),
        "--repos-root", str(tmp_path / "survivor"), "--proc-root", str(empty),
        "--no-crontab", "--json",
    )

    assert result.returncode == 1, (result.returncode, result.stdout[-400:])


def test_git_config_pointing_into_the_tree_is_a_reference(tmp_path):
    """`core.hooksPath` is configuration, and neither git subprocess reports it."""
    clone = _repo_with_commit(tmp_path / "survivor")
    _git(clone, "config", "core.hooksPath", str(tmp_path / "old-checkout" / "hooks"))

    # Through the existing scanner, so a head without configuration support fails on the missing
    # hit rather than on a missing helper.
    hits = audit.scan_repos(tmp_path, str(tmp_path / "old-checkout"))

    assert any(not hit.get("status") for hit in hits), hits
    assert any("hooksPath" in hit["text"] for hit in hits), hits


def test_an_included_config_file_is_followed(tmp_path):
    """`include.path` carries configuration too; the reference can live one file further."""
    clone = _repo_with_commit(tmp_path / "survivor")
    extra = _write(tmp_path / "shared" / "gitconfig", f"[core]\n\thooksPath = {tmp_path / 'old-checkout'}/hooks\n")
    _git(clone, "config", "include.path", str(extra))

    hits = audit.scan_git_config(clone, str(tmp_path / "old-checkout"))

    assert any(not hit.get("status") for hit in hits), hits
    assert any("hooksPath" in hit["text"] for hit in hits), hits


def test_a_nul_byte_in_include_path_is_reported_unaudited(tmp_path):
    """`include.path = /x\\x00y` must give NOT audited, not a ValueError traceback."""
    old = tmp_path / "old-checkout"
    old.mkdir()
    repo = _repo_with_commit(tmp_path / "repos" / "survivor")
    (repo / ".git" / "config").write_bytes(b"[include]\n\tpath = /x\x00y\n")

    hits = audit.scan_repos(tmp_path / "repos", str(old))

    assert any(
        hit.get("status")
        and "included configuration could not be resolved" in hit.get("text", "")
        and "NOT audited" in hit.get("text", "")
        for hit in hits
    ), hits
    empty = tmp_path / "empty"
    empty.mkdir()
    completed = _run_cli(
        "--path",
        str(old),
        "--units-dir",
        str(empty),
        "--cron-dir",
        str(empty),
        "--proc-root",
        str(empty),
        "--no-crontab",
        "--repos-root",
        str(tmp_path / "repos"),
        "--home",
        str(empty),
        "--json",
    )

    assert completed.returncode == 6, (
        completed.returncode,
        completed.stderr[-300:],
        completed.stdout[-300:],
    )
    report = json.loads(completed.stdout)
    assert any(
        hit.get("status")
        and "included configuration could not be resolved" in hit.get("text", "")
        for hit in report["notes"]
    ), report["notes"]


def test_a_symlinked_alternates_file_is_a_reference(tmp_path):
    """The alternates *file* itself can be a link into the tree, whatever it contains."""
    clone = _repo_with_commit(tmp_path / "survivor")
    # The link points INTO the tree while its contents name a store elsewhere: the dependency is the
    # link, which is why reading the file alone was not enough.
    inside = _write(tmp_path / "old-checkout" / "alternates", "/opt/other/objects\n")
    index = clone / ".git" / "objects" / "info" / "alternates"
    index.parent.mkdir(parents=True, exist_ok=True)
    index.symlink_to(inside)

    hits = audit.scan_alternates(clone, str(tmp_path / "old-checkout"))

    assert any(not hit.get("status") for hit in hits), hits


def test_a_unit_link_that_traverses_the_tree_is_a_reference(tmp_path):
    """A chain through the tree ending outside it: only the intermediate stop shows the dependency."""
    outside = _write(tmp_path / "outside" / "app.service", "[Unit]\n")
    deploy = tmp_path / "old-checkout" / "deploy"
    deploy.mkdir(parents=True)
    (deploy / "app.service").symlink_to(outside)
    (tmp_path / "active").symlink_to(deploy)
    units = tmp_path / "units"
    units.mkdir()
    link = units / "app.service"
    link.symlink_to(tmp_path / "active" / "app.service")

    hits = audit.scan_file(link, str(tmp_path / "old-checkout"))

    assert any(not hit.get("status") for hit in hits), hits
    assert any("traverses" in hit["text"] for hit in hits), hits


def test_an_include_with_a_trailing_comment_is_followed(tmp_path):
    """`path = …/shared.conf # shared settings` is valid git; the comment is not part of the name."""
    clone = _repo_with_commit(tmp_path / "survivor")
    shared = _write(
        tmp_path / "outside" / "shared.conf",
        f"[core]\n\thooksPath = {tmp_path / 'old-checkout'}/hooks\n",
    )
    (clone / ".git" / "config").write_text(
        f"[include]\n\tpath = {shared} # shared settings\n"
    )

    hits = audit.scan_git_config(clone, str(tmp_path / "old-checkout"))

    assert any(not hit.get("status") for hit in hits), hits
    assert any("hooksPath" in hit["text"] for hit in hits), hits


def test_a_wide_include_graph_is_found_through_gits_own_parser(tmp_path):
    """More includes than the textual bound: git resolves them all, so the dependency is not lost."""
    clone = _repo_with_commit(tmp_path / "survivor")
    outside = tmp_path / "outside"
    outside.mkdir()
    lines = ["[include]"]
    for number in range(40):
        target = outside / f"conf{number}.conf"
        body = "[core]\n\tquiet = true\n"
        # Index 0 on purpose: the textual walk pops from the end, so the *first* includes are the
        # ones dropped once the bound is reached. Putting the dependency last made the old code look
        # correct because it happened to visit it first.
        if number == 0:
            body = f"[core]\n\thooksPath = {tmp_path / 'old-checkout'}/hooks\n"
        target.write_text(body)
        lines.append(f"\tpath = {target}")
    (clone / ".git" / "config").write_text("\n".join(lines) + "\n")

    # Through the existing scanner so a head without the git-parser pass fails on the missing hit.
    hits = audit.scan_repos(tmp_path, str(tmp_path / "old-checkout"))

    assert any(not hit.get("status") for hit in hits), hits
    # Git lowercases section and key names in its own listing (`core.hookspath`).
    assert any("hookspath" in hit["text"].lower() for hit in hits), hits


def test_a_truncated_include_graph_is_not_a_clean_configuration(tmp_path, monkeypatch):
    """Running out of the include bound must be reported, not silently dropped."""
    clone = _repo_with_commit(tmp_path / "survivor")
    outside = tmp_path / "outside"
    outside.mkdir()
    lines = ["[include]"]
    for number in range(6):
        target = _write(outside / f"c{number}.conf", "[core]\n\tquiet = true\n")
        lines.append(f"\tpath = {target}")
    (clone / ".git" / "config").write_text("\n".join(lines) + "\n")
    monkeypatch.setattr(audit, "MAX_ALTERNATE_CHAIN", 2)

    hits = audit.scan_git_config(clone, str(tmp_path / "old-checkout"))

    assert any(hit.get("status") for hit in hits), hits
    assert any("uninspected" in hit["text"] for hit in hits), hits


def test_a_relative_hooks_path_into_the_tree_is_a_reference(tmp_path):
    """`core.hooksPath = ../old/hooks` is relative to where hooks run, not to the config file."""
    root = tmp_path / "workspace"
    root.mkdir()
    clone = _repo_with_commit(root / "survivor")
    _git(clone, "config", "core.hooksPath", "../old/hooks")
    (root / "old").mkdir()

    empty = tmp_path / "empty"
    empty.mkdir()
    completed = _run_cli(
        "--path",
        str(root / "old"),
        "--repos-root",
        str(root),
        "--units-dir",
        str(empty),
        "--cron-dir",
        str(empty),
        "--proc-root",
        str(empty),
        "--no-crontab",
        "--home",
        str(empty),
        "--json",
    )
    report = json.loads(completed.stdout)

    assert completed.returncode == 1, (completed.returncode, report)
    assert report["total"] >= 1, report
    assert any(
        "hookspath" in hit.get("text", "").lower()
        for section in ("repos", "units", "cron", "processes", "dotfiles")
        for hit in report[section]
    ), report


def test_a_deep_path_still_reaches_its_link_chain(tmp_path):
    """The traversal bound counts links, not ordinary components.

    Same shape as the intermediate-link fixture — a chain through the tree ending outside it — but
    reached through a long ordinary path. Counting components spent the budget on directory names and
    never arrived at the links, so the chain was certified clean without being walked.
    """
    outside = _write(tmp_path / "outside" / "app.service", "[Unit]\n")
    deploy = tmp_path / "old-checkout" / "deploy"
    deploy.mkdir(parents=True)
    (deploy / "app.service").symlink_to(outside)
    (tmp_path / "active").symlink_to(deploy)
    deep_units = tmp_path
    for number in range(45):
        deep_units = deep_units / f"d{number}"
    (deep_units / "units").mkdir(parents=True)
    link = deep_units / "units" / "app.service"
    link.symlink_to(tmp_path / "active" / "app.service")

    hits = audit.scan_file(link, str(tmp_path / "old-checkout"))

    assert any(not hit.get("status") for hit in hits), hits


def test_a_link_chain_beyond_the_bound_is_not_certified_clean(tmp_path, monkeypatch):
    """Running out of link traversals must be reported, not treated as a clean chain."""
    outside = _write(tmp_path / "outside" / "target", "x\n")
    chain = tmp_path / "chain"
    chain.mkdir()
    nxt = outside
    for number in range(6):
        link = chain / f"l{number}"
        link.symlink_to(nxt)
        nxt = link
    # A chain the kernel can resolve but longer than the audit's own bound: the OS refuses more than
    # 40 links in one path, so the bound is lowered instead of the fixture being made unresolvable.
    monkeypatch.setattr(audit, "MAX_LINK_TRAVERSALS", 3)

    # The newest link starts the chain: l5 -> l4 -> … -> l0 -> outside.
    hits = audit.scan_file(chain / "l5", str(tmp_path / "old-checkout"))

    assert hits, "a chain past the bound must never come back empty"
    assert any(hit.get("status") for hit in hits), hits
    assert any("traversal bound" in hit["text"] for hit in hits), hits


def test_a_canonical_path_skips_the_link_chain_walk(tmp_path, monkeypatch):
    """A path whose resolved form equals its lexical form has no link to chase.

    `_link_hits()` walked every component with lstat for each regular file in the scan, although
    `resolve()` had already returned the path unchanged and `_link_chain()` could only report
    nothing for it. Spy on the walk and assert canonical paths never enter it.
    """
    old = tmp_path / "old-checkout"
    old.mkdir()
    regular = _write(old / "notes.txt", f"old tree at {old}/src\n")
    directory = tmp_path / "plain" / "nested"
    directory.mkdir(parents=True)
    missing = tmp_path / "plain" / "absent" / "leaf"

    calls: list[Path] = []
    real_chain = audit._link_chain

    def spy(path, limit=None):
        calls.append(path)
        return real_chain(path, limit)

    monkeypatch.setattr(audit, "_link_chain", spy)

    for path in (regular, old, directory, missing):
        assert audit._link_hits(path, str(old)) == []
    assert calls == [], calls

    home = tmp_path / "home"
    home.mkdir()
    scanned = _write(home / "notes.md", f"uses {old}/src\n")
    hits = audit.scan_tree(home, str(old))

    assert any(
        not hit.get("status") and hit.get("file") == str(scanned) for hit in hits
    ), hits
    assert calls == [], calls


def test_links_loops_and_broken_links_keep_their_link_hits(tmp_path):
    """The canonical-path shortcut must not hide links, loops or dangling targets."""
    old = tmp_path / "old-checkout"
    old.mkdir()
    target = _write(old / "app.service", "[Unit]\n")

    symlink = tmp_path / "unit.service"
    symlink.symlink_to(target)
    dangling = tmp_path / "dangling.service"
    dangling.symlink_to(old / "removed.service")
    linked_dir = tmp_path / "appdata"
    linked_dir.symlink_to(old, target_is_directory=True)
    self_loop = tmp_path / "loop"
    self_loop.symlink_to(self_loop)
    first = tmp_path / "first"
    second = tmp_path / "second"
    first.symlink_to(second)
    second.symlink_to(first)
    outside = tmp_path / "outside"
    outside.symlink_to(tmp_path / "gone")

    for link in (symlink, dangling, linked_dir):
        hits = audit._link_hits(link, str(old))
        assert len(hits) == 1 and not hits[0].get("status"), hits
        assert "symlink ->" in hits[0]["text"], hits

    for loop in (self_loop, first):
        hits = audit._link_hits(loop, str(old))
        # Both Python behaviours are honest NOT-audited results: 3.12's resolve() raises on
        # the loop (the `could not be resolved` hit) while newer pathlib returns the looped
        # path and _link_chain() walks to the traversal bound.
        assert len(hits) == 1 and hits[0].get("status"), hits
        assert (
            "traversal bound" in hits[0]["text"]
            or "could not be resolved" in hits[0]["text"]
        ), hits

    assert audit._link_hits(outside, str(old)) == []


def test_a_loop_that_resolves_to_its_lexical_path_still_walks_the_chain(
    tmp_path, monkeypatch
):
    """3.13+ returns the looped path from resolve(); `not target` must skip the shortcut.

    On 3.12 resolve() raises on a loop before the shortcut is reached, so CI would stay
    green if `not target` were dropped. Force the 3.13+ resolve result and assert the
    chain walk still runs and reports the traversal bound.
    """
    old = tmp_path / "old-checkout"
    old.mkdir()
    self_loop = tmp_path / "loop"
    self_loop.symlink_to(self_loop)
    first = tmp_path / "first"
    second = tmp_path / "second"
    first.symlink_to(second)
    second.symlink_to(first)

    calls: list[Path] = []
    real_chain = audit._link_chain

    def spy(path, limit=None):
        calls.append(path)
        return real_chain(path, limit)

    monkeypatch.setattr(audit, "_link_chain", spy)
    monkeypatch.setattr(
        Path, "resolve", lambda self, strict=False: Path(os.path.abspath(self))
    )

    for loop in (self_loop, first):
        hits = audit._link_hits(loop, str(old))
        assert any(
            hit.get("status") and "traversal bound" in hit["text"] for hit in hits
        ), hits
        assert loop in calls, calls


def test_a_dotdot_after_a_traversed_link_still_walks_the_chain(tmp_path):
    """`alias/../file` agrees lexically even though the kernel follows `alias` first.

    resolve() and abspath() agree on the final path, so the canonical-path shortcut must not
    apply: the intermediate hop is the only evidence that the path traverses the tree.
    """
    old = tmp_path / "old-checkout"
    (old / "other").mkdir(parents=True)
    (old / "alias").symlink_to(old / "other", target_is_directory=True)
    traversing = old / "alias" / ".." / "app.service"
    _write(traversing, "[Unit]\n")

    assert os.path.abspath(traversing) == str(traversing.resolve())

    hits = audit._link_hits(traversing, str(old))

    assert any(
        not hit.get("status") and "traverses" in hit["text"] and "alias" in hit["text"]
        for hit in hits
    ), hits


def test_a_chain_through_the_tree_ending_outside_still_walks_the_chain(tmp_path):
    """real != lexical with `target` unset and no `..`: only the chain walk sees the hop.

    `entry -> old/inner`, `old/inner/out -> tmp_path`, path `entry/out/landing` ends at
    an ordinary file outside the tree. Dropping the `real == lexical` guard would
    short-circuit this path to clean.
    """
    old = tmp_path / "old-checkout"
    inner = old / "inner"
    inner.mkdir(parents=True)
    landing = _write(tmp_path / "landing", "keep\n")
    (inner / "out").symlink_to(tmp_path, target_is_directory=True)
    entry = tmp_path / "entry"
    entry.symlink_to(inner, target_is_directory=True)

    under = audit._link_hits(entry / "out" / "landing", str(old))

    assert under and not under[0].get("status"), under
    assert "traverses" in under[0]["text"] and str(entry) in under[0]["text"], under
    assert landing.exists()


def test_a_relative_core_worktree_is_resolved_against_the_git_dir(tmp_path):
    """`core.worktree` is relative to the git directory, which git confirms with rev-parse."""
    root = tmp_path / "workspace"
    root.mkdir()
    clone = _repo_with_commit(root / "survivor")
    (root / "old").mkdir()
    _git(clone, "config", "core.worktree", "../../old")

    empty = tmp_path / "empty"
    empty.mkdir()
    completed = _run_cli(
        "--path",
        str(root / "old"),
        "--repos-root",
        str(root),
        "--units-dir",
        str(empty),
        "--cron-dir",
        str(empty),
        "--proc-root",
        str(empty),
        "--no-crontab",
        "--home",
        str(empty),
        "--json",
    )
    report = json.loads(completed.stdout)

    assert completed.returncode == 1, (completed.returncode, report)
    assert any(
        "worktree" in hit.get("text", "").lower()
        for section in ("repos", "units", "cron", "processes", "dotfiles")
        for hit in report[section]
    ), report


def test_a_tilde_hooks_path_into_the_tree_is_a_reference(tmp_path, monkeypatch):
    """`~/old/hooks` is an absolute path spelled with a tilde; discarding it left it uninspected."""
    home = tmp_path / "home"
    home.mkdir()
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    clone = _repo_with_commit(workspace / "survivor")
    (home / "old").mkdir()
    _git(clone, "config", "core.hooksPath", "~/old/hooks")

    empty = tmp_path / "empty"
    empty.mkdir()
    monkeypatch.setenv("HOME", str(home))
    completed = _run_cli(
        "--path",
        str(home / "old"),
        "--repos-root",
        str(workspace),
        "--units-dir",
        str(empty),
        "--cron-dir",
        str(empty),
        "--proc-root",
        str(empty),
        "--no-crontab",
        "--home",
        str(empty),
        "--json",
    )
    report = json.loads(completed.stdout)

    assert completed.returncode == 1, (completed.returncode, report)
    assert any(
        "hookspath" in hit.get("text", "").lower()
        for section in ("repos", "units", "cron", "processes", "dotfiles")
        for hit in report[section]
    ), report


def test_a_hooks_path_behind_a_symlinked_parent_is_a_reference(tmp_path):
    """`hooksPath -> /opt/alias/hooks` where `/opt/alias` is a link into the tree."""
    root = tmp_path / "workspace"
    root.mkdir()
    clone = _repo_with_commit(root / "survivor")
    deploy = tmp_path / "old-checkout" / "deploy"
    deploy.mkdir(parents=True)
    (tmp_path / "alias").symlink_to(deploy)
    _git(clone, "config", "core.hooksPath", str(tmp_path / "alias" / "hooks"))

    empty = tmp_path / "empty"
    empty.mkdir()
    completed = _run_cli(
        "--path",
        str(tmp_path / "old-checkout"),
        "--repos-root",
        str(root),
        "--units-dir",
        str(empty),
        "--cron-dir",
        str(empty),
        "--proc-root",
        str(empty),
        "--no-crontab",
        "--home",
        str(empty),
        "--json",
    )
    report = json.loads(completed.stdout)

    assert completed.returncode == 1, (completed.returncode, report)
    assert report["total"] >= 1, report


def test_a_linked_default_hooks_directory_is_a_reference(tmp_path):
    """`.git/hooks` linked into the tree, with no `core.hooksPath` configured at all."""
    root = tmp_path / "workspace"
    root.mkdir()
    clone = _repo_with_commit(root / "survivor")
    old_hooks = tmp_path / "old-checkout" / "hooks"
    old_hooks.mkdir(parents=True)
    _write(old_hooks / "post-commit", "#!/bin/sh\n")
    hooks = clone / ".git" / "hooks"
    if hooks.exists():
        for entry in list(hooks.iterdir()):
            entry.unlink()
        hooks.rmdir()
    hooks.symlink_to(old_hooks)

    empty = tmp_path / "empty"
    empty.mkdir()
    completed = _run_cli(
        "--path",
        str(tmp_path / "old-checkout"),
        "--repos-root",
        str(root),
        "--units-dir",
        str(empty),
        "--cron-dir",
        str(empty),
        "--proc-root",
        str(empty),
        "--no-crontab",
        "--home",
        str(empty),
        "--json",
    )
    report = json.loads(completed.stdout)

    assert completed.returncode == 1, (completed.returncode, report)
    assert report["total"] >= 1, report


def test_a_configured_hook_that_calls_into_the_tree_is_a_reference(tmp_path):
    """The configured hooks directory is outside the roots; only its contents show the dependency."""
    root = tmp_path / "workspace"
    root.mkdir()
    clone = _repo_with_commit(root / "survivor")
    hooks = tmp_path / "elsewhere" / "hooks"
    hooks.mkdir(parents=True)
    _write(hooks / "post-commit", f"#!/bin/sh\n{tmp_path / 'old-checkout'}/bin/notify\n")
    _git(clone, "config", "core.hooksPath", str(hooks))

    empty = tmp_path / "empty"
    empty.mkdir()
    completed = _run_cli(
        "--path",
        str(tmp_path / "old-checkout"),
        "--repos-root",
        str(root),
        "--units-dir",
        str(empty),
        "--cron-dir",
        str(empty),
        "--proc-root",
        str(empty),
        "--no-crontab",
        "--home",
        str(empty),
        "--json",
    )
    report = json.loads(completed.stdout)

    assert completed.returncode == 1, (completed.returncode, report)
    assert report["total"] >= 1, report


def test_a_global_configuration_file_linked_into_the_tree_is_a_reference(tmp_path, monkeypatch):
    """A global config that is a symlink into the tree carries no checkout path of its own."""
    home = tmp_path / "home"
    home.mkdir()
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    _repo_with_commit(workspace / "survivor")
    inside = _write(tmp_path / "old-checkout" / "gitconfig", "[core]\n\tquiet = true\n")
    (home / ".gitconfig").symlink_to(inside)

    empty = tmp_path / "empty"
    empty.mkdir()
    monkeypatch.setenv("HOME", str(home))
    completed = _run_cli(
        "--path",
        str(tmp_path / "old-checkout"),
        "--repos-root",
        str(workspace),
        "--units-dir",
        str(empty),
        "--cron-dir",
        str(empty),
        "--proc-root",
        str(empty),
        "--no-crontab",
        "--home",
        str(empty),
        "--json",
    )
    report = json.loads(completed.stdout)

    assert completed.returncode == 1, (completed.returncode, report)
    assert report["total"] >= 1, report


def test_a_relative_hooks_path_is_judged_from_the_git_dir_too(tmp_path):
    """Push hooks run from the Git directory, so a relative value names a second place."""
    clone = _repo_with_commit(tmp_path / "survivor")
    (clone / "old").mkdir()
    _git(clone, "config", "core.hooksPath", "../old/hooks")

    empty = tmp_path / "empty"
    empty.mkdir()
    completed = _run_cli(
        "--path",
        str(clone / "old"),
        "--repos-root",
        str(tmp_path),
        "--units-dir",
        str(empty),
        "--cron-dir",
        str(empty),
        "--proc-root",
        str(empty),
        "--no-crontab",
        "--home",
        str(empty),
        "--json",
    )
    report = json.loads(completed.stdout)

    assert completed.returncode == 1, (completed.returncode, report)
    assert any(
        "hookspath" in hit.get("text", "").lower()
        for section in ("repos", "units", "cron", "processes", "dotfiles")
        for hit in report[section]
    ), report


def test_a_linked_refs_directory_is_a_reference(tmp_path):
    """`.git/refs` linked into the tree: no other pass looks at reference metadata."""
    clone = _repo_with_commit(tmp_path / "survivor")
    old_refs = tmp_path / "old-checkout" / "refs"
    old_refs.mkdir(parents=True)
    _write(old_refs / "heads-main", "0000\n")
    refs = clone / ".git" / "refs"
    if refs.exists():
        for entry in sorted(refs.iterdir(), reverse=True):
            if entry.is_dir():
                for sub in entry.iterdir():
                    sub.unlink()
                entry.rmdir()
            else:
                entry.unlink()
        refs.rmdir()
    refs.symlink_to(old_refs)

    empty = tmp_path / "empty"
    empty.mkdir()
    completed = _run_cli(
        "--path",
        str(tmp_path / "old-checkout"),
        "--repos-root",
        str(tmp_path),
        "--units-dir",
        str(empty),
        "--cron-dir",
        str(empty),
        "--proc-root",
        str(empty),
        "--no-crontab",
        "--home",
        str(empty),
        "--json",
    )
    report = json.loads(completed.stdout)

    assert completed.returncode == 1, (completed.returncode, report)
    assert report["total"] >= 1, report


def test_the_git_dir_relative_hooks_base_is_inspected_too(tmp_path):
    """Only candidates[0] used to receive link inspection; the second base can be a link into the tree."""
    oldtree = tmp_path / "oldtree"
    (oldtree / "hooks").mkdir(parents=True)
    ws = tmp_path / "ws"
    ws.mkdir()
    clone = _repo_with_commit(ws / "survivor")
    # The link lives OUTSIDE the repository's worktree, so the working-tree scan cannot catch it:
    # only the Git-directory-relative candidate walks through it.
    #   worktree base:  ws/survivor/../../outside  = tmp/outside        (clean, does not exist)
    #   git dir base:   ws/survivor/.git/../../outside = ws/outside -> oldtree
    (ws / "outside").symlink_to(oldtree, target_is_directory=True)
    _git(clone, "config", "core.hooksPath", "../../outside/hooks")

    empty = tmp_path / "empty"
    empty.mkdir()
    completed = _run_cli(
        "--path",
        str(oldtree),
        "--repos-root",
        str(tmp_path),
        "--units-dir",
        str(empty),
        "--cron-dir",
        str(empty),
        "--proc-root",
        str(empty),
        "--no-crontab",
        "--home",
        str(empty),
        "--json",
    )
    report = json.loads(completed.stdout)

    assert completed.returncode == 1, (completed.returncode, report)
    assert report["total"] >= 1, report


def test_a_link_nested_under_refs_heads_is_a_reference(tmp_path):
    """A ref file symlinked below heads/ must be walked, not skipped because the parent is a directory."""
    oldtree = tmp_path / "oldtree"
    refs = oldtree / "refs"
    refs.mkdir(parents=True)
    _write(refs / "main", "ref: refs/heads/main\n")
    clone = _repo_with_commit(tmp_path / "survivor")
    heads = clone / ".git" / "refs" / "heads"
    heads.mkdir(parents=True, exist_ok=True)
    for entry in list(heads.iterdir()):
        entry.unlink()
    (heads / "main").symlink_to(refs / "main")

    empty = tmp_path / "empty"
    empty.mkdir()
    completed = _run_cli(
        "--path",
        str(oldtree),
        "--repos-root",
        str(tmp_path),
        "--units-dir",
        str(empty),
        "--cron-dir",
        str(empty),
        "--proc-root",
        str(empty),
        "--no-crontab",
        "--home",
        str(empty),
        "--json",
    )
    report = json.loads(completed.stdout)

    assert completed.returncode == 1, (completed.returncode, report)
    assert report["total"] >= 1, report


def test_a_nested_symlinked_ref_is_reported_once(tmp_path):
    """`_scan_tree` judged the link itself and then asked `scan_file` to judge it again."""
    oldtree = tmp_path / "oldtree"
    refs = oldtree / "refs"
    refs.mkdir(parents=True)
    _write(refs / "main", "ref: refs/heads/main\n")
    clone = _repo_with_commit(tmp_path / "survivor")
    heads = clone / ".git" / "refs" / "heads"
    heads.mkdir(parents=True, exist_ok=True)
    for entry in list(heads.iterdir()):
        entry.unlink()
    link = heads / "main"
    link.symlink_to(refs / "main")

    hits = audit.scan_git_refs(clone, str(oldtree))

    link_hits = [hit for hit in hits if hit["file"] == str(link)]
    assert len(link_hits) == 1, hits


def test_a_linked_refs_heads_directory_is_not_silently_clean(tmp_path):
    """`.git/refs/heads` -> external dir whose `main` links into the tree: never certified clean."""
    oldtree = tmp_path / "oldtree"
    (oldtree / "refs").mkdir(parents=True)
    _write(oldtree / "refs" / "main", "ref: refs/heads/main\n")
    external = tmp_path / "external-heads"
    external.mkdir()
    (external / "main").symlink_to(oldtree / "refs" / "main")
    clone = _repo_with_commit(tmp_path / "survivor")
    heads = clone / ".git" / "refs" / "heads"
    if heads.exists():
        for entry in list(heads.iterdir()):
            entry.unlink()
        heads.rmdir()
    heads.symlink_to(external, target_is_directory=True)

    empty = tmp_path / "empty"
    empty.mkdir()
    completed = _run_cli(
        "--path",
        str(oldtree),
        "--repos-root",
        str(tmp_path),
        "--units-dir",
        str(empty),
        "--cron-dir",
        str(empty),
        "--proc-root",
        str(empty),
        "--no-crontab",
        "--home",
        str(empty),
        "--json",
    )
    report = json.loads(completed.stdout)

    assert completed.returncode == 6, (completed.returncode, report)
    assert any("linked directory not traversed" in str(note) for note in report.get("notes", [])), report


def test_a_ref_below_the_depth_bound_is_reported_not_dropped(tmp_path):
    """A valid deep branch namespace must not end as a clean audit because of the depth bound."""
    oldtree = tmp_path / "oldtree"
    refs = oldtree / "refs"
    refs.mkdir(parents=True)
    _write(refs / "main", "ref: refs/heads/main\n")
    clone = _repo_with_commit(tmp_path / "survivor")
    deep = clone / ".git" / "refs"
    for number in range(40):
        deep = deep / f"d{number}"
    deep.mkdir(parents=True, exist_ok=True)
    (deep / "main").symlink_to(refs / "main")

    empty = tmp_path / "empty"
    empty.mkdir()
    completed = _run_cli(
        "--path",
        str(oldtree),
        "--repos-root",
        str(tmp_path),
        "--units-dir",
        str(empty),
        "--cron-dir",
        str(empty),
        "--proc-root",
        str(empty),
        "--no-crontab",
        "--home",
        str(empty),
        "--json",
    )
    report = json.loads(completed.stdout)

    assert completed.returncode == 6, (completed.returncode, report)
    assert any("depth exceeded" in str(note) for note in report.get("notes", [])), report


def _cli_against_oldtree(tmp_path, *, path):
    empty = tmp_path / "empty"
    empty.mkdir(exist_ok=True)
    return _run_cli(
        "--path",
        str(path),
        "--repos-root",
        str(tmp_path),
        "--units-dir",
        str(empty),
        "--cron-dir",
        str(empty),
        "--proc-root",
        str(empty),
        "--no-crontab",
        "--home",
        str(empty),
        "--json",
    )


def _linked_worktree(tmp_path):
    survivor = _repo_with_commit(tmp_path / "survivor")
    worktree = tmp_path / "worktree"
    _git(survivor, "worktree", "add", "-q", str(worktree), "-b", "wt-branch")
    gitdir = survivor / ".git" / "worktrees" / "worktree"
    assert (gitdir / "commondir").exists()
    return worktree, gitdir


def test_a_symlinked_commondir_marker_is_reported(tmp_path):
    """A worktree's `commondir` symlinked into the audited tree is a shared-metadata dependency."""
    oldtree = tmp_path / "oldtree"
    oldtree.mkdir()
    target = oldtree / "shared-commondir"
    target.write_text("../..\n")
    worktree, gitdir = _linked_worktree(tmp_path)
    marker = gitdir / "commondir"
    marker.unlink()
    marker.symlink_to(target)

    completed = _cli_against_oldtree(tmp_path, path=oldtree)
    report = json.loads(completed.stdout)

    assert completed.returncode == 1, (completed.returncode, report)


def test_a_commondir_naming_shared_metadata_inside_the_checkout_is_reported(tmp_path):
    """An external Git directory whose `commondir` lexically names a path inside the checkout."""
    oldtree = tmp_path / "oldtree"
    (oldtree / "shared-git").mkdir(parents=True)
    worktree, gitdir = _linked_worktree(tmp_path)
    (gitdir / "commondir").write_text(str(oldtree / "shared-git") + "\n")

    completed = _cli_against_oldtree(tmp_path, path=oldtree)
    report = json.loads(completed.stdout)

    assert completed.returncode == 1, (completed.returncode, report)


def test_an_oversized_ignored_file_is_reported_not_scanned(tmp_path):
    """A multi-gigabyte ignored log must be excluded with a status note, not scanned whole."""
    oldtree = tmp_path / "oldtree"
    oldtree.mkdir()
    repo = _repo_with_commit(tmp_path / "survivor")
    _write(repo / ".gitignore", "*.log\n")
    line = f"{oldtree}/src/thing.py\n"
    (repo / "huge.log").write_text(line * 120_000)

    completed = _cli_against_oldtree(tmp_path, path=oldtree)
    report = json.loads(completed.stdout)

    assert completed.returncode == 6, (completed.returncode, report)
    assert any("larger than" in str(note) for note in report.get("notes", [])), report


def test_oversized_binary_inventory_entries_are_not_reported(tmp_path):
    """A tracked PNG or ignored binary over the cap is data, not an unaudited text file."""
    oldtree = tmp_path / "oldtree"
    oldtree.mkdir()
    repo = _repo_with_commit(tmp_path / "survivor")
    blob = b"\x89PNG\r\n\x1a\n\x00" + b"x" * audit.MAX_SCAN_BYTES
    (repo / "image.png").write_bytes(blob)
    _write(repo / ".gitignore", "*.bin\n")
    (repo / "artifact.bin").write_bytes(blob)
    _git(repo, "add", ".")

    completed = _cli_against_oldtree(tmp_path, path=oldtree)
    report = json.loads(completed.stdout)

    assert completed.returncode == 0, (completed.returncode, report)
    assert report["notes"] == [], report


def test_grep_output_over_the_bound_is_an_incomplete_audit(tmp_path):
    """Two files under the file bound can still produce more output than the capture limit."""
    oldtree = tmp_path / "oldtree"
    oldtree.mkdir()
    repo = _repo_with_commit(tmp_path / "survivor")
    line = f"{oldtree}/src/thing.py " + "a" * 40 + "\n"
    # Each file stays below MAX_SCAN_BYTES (2 MB); together their grep output clears the 2 MB
    # capture bound. The count is derived from the line, whose length depends on tmp_path.
    count = 1_900_000 // len(line)
    for name in ("one.txt", "two.txt"):
        _write(repo / name, line * count)
    _git(repo, "add", ".")
    _git(repo, "commit", "-qm", "big")

    completed = _cli_against_oldtree(tmp_path, path=oldtree)
    report = json.loads(completed.stdout)

    assert completed.returncode == 6, (completed.returncode, report)
    assert any("output exceeded" in str(note) for note in report.get("notes", [])), report


def test_a_symlinked_pack_directory_is_reported(tmp_path):
    """`.git/objects/pack` linked into the audited tree removes the packed history on deletion."""
    oldtree = tmp_path / "oldtree"
    (oldtree / "packs").mkdir(parents=True)
    repo = _repo_with_commit(tmp_path / "survivor")
    pack = repo / ".git" / "objects" / "pack"
    if pack.is_dir():
        for entry in sorted(pack.iterdir()):
            entry.unlink()
        pack.rmdir()
    pack.symlink_to(oldtree / "packs", target_is_directory=True)

    completed = _cli_against_oldtree(tmp_path, path=oldtree)
    report = json.loads(completed.stdout)

    assert completed.returncode == 1, (completed.returncode, report)


def test_the_grep_child_is_killed_once_the_output_bound_is_crossed(monkeypatch):
    """A short read after the fact is not a bound: the child must die while it is still writing."""
    import io

    killed: list[bool] = []

    class FakeProcess:
        def __init__(self) -> None:
            self.stdout = io.BytesIO(b"a" * 4096)
            self.stderr = io.BytesIO(b"")
            self.returncode: int | None = None

        def kill(self) -> None:
            killed.append(True)

        def wait(self, timeout=None) -> int:
            self.returncode = -9
            return -9

    monkeypatch.setattr(audit.subprocess, "Popen", lambda *args, **kwargs: FakeProcess())

    returncode, out, _err, truncated = audit._run_git_grep(["git", "grep"], limit=1024)

    assert truncated is True, (returncode, len(out))
    assert killed, "the child was not killed at the bound"
    assert len(out) == 1024, len(out)


def test_a_global_config_file_inside_the_tree_is_reported_even_with_clean_hooks(tmp_path, monkeypatch):
    """GIT_CONFIG_GLOBAL names a config file inside the checkout: the origin is the dependency.

    Its `core.hooksPath` points at a clean external directory, which used to set `inspected` and skip
    the origin check — exit 0 although deleting the tree removes the surviving repo's global config.
    """
    oldtree = tmp_path / "oldtree"
    oldtree.mkdir()
    hooks = tmp_path / "outside-hooks"
    hooks.mkdir()
    (oldtree / "global.cfg").write_text(f"[core]\n\thooksPath = {hooks}\n")
    repo = _repo_with_commit(tmp_path / "survivor")
    assert _git(repo, "config", "core.hooksPath").returncode == 1

    monkeypatch.setenv("GIT_CONFIG_GLOBAL", str(oldtree / "global.cfg"))
    completed = _cli_against_oldtree(tmp_path, path=oldtree)
    report = json.loads(completed.stdout)

    assert completed.returncode == 1, (completed.returncode, report)


def test_a_relative_config_origin_is_resolved_against_the_repository(tmp_path):
    """`git -C` reports the local config as `file:.git/config`; resolve it against the repo."""
    oldtree = tmp_path / "oldtree"
    oldtree.mkdir()
    target = _write(oldtree / "config", "[core]\n\tquiet = true\n")
    repo = _repo_with_commit(tmp_path / "survivor")
    config = repo / ".git" / "config"
    config.unlink()
    config.symlink_to(target)

    hits = audit.scan_git_config_semantics(repo, str(oldtree))

    assert any(
        not hit.get("status")
        and hit["file"] == str(config)
        and "symlink" in hit.get("text", "")
        for hit in hits
    ), hits


def test_a_loose_object_directory_symlinked_into_the_tree_is_reported(tmp_path):
    """`.git/objects/ab` symlinked into the old checkout corrupts the repository on deletion."""
    oldtree = tmp_path / "oldtree"
    (oldtree / "hidden-objects").mkdir(parents=True)
    repo = _repo_with_commit(tmp_path / "survivor")
    objects = repo / ".git" / "objects"
    loose = sorted(
        d for d in objects.iterdir() if d.is_dir() and not d.is_symlink() and d.name not in {"info", "pack"}
    )
    assert loose, "expected loose object directories after a commit"
    victim = loose[0]
    for entry in sorted(victim.iterdir()):
        entry.unlink()
    victim.rmdir()
    victim.symlink_to(oldtree / "hidden-objects", target_is_directory=True)

    completed = _cli_against_oldtree(tmp_path, path=oldtree)
    report = json.loads(completed.stdout)

    assert completed.returncode == 1, (completed.returncode, report)


def test_a_pack_file_symlinked_inside_a_linked_pack_directory_is_reported(tmp_path):
    """`objects/pack` -> external dir whose pack file symlinks into the tree must not read as clean."""
    oldtree = tmp_path / "oldtree"
    pack_target = _write(oldtree / "pack-target.pack", "x")
    external = tmp_path / "external-pack"
    external.mkdir()
    (external / "pack-1.pack").symlink_to(pack_target)
    repo = _repo_with_commit(tmp_path / "survivor")
    pack = repo / ".git" / "objects" / "pack"
    if pack.exists():
        for entry in sorted(pack.iterdir()):
            entry.unlink()
        pack.rmdir()
    pack.symlink_to(external, target_is_directory=True)

    completed = _cli_against_oldtree(tmp_path, path=oldtree)
    report = json.loads(completed.stdout)

    assert completed.returncode == 1, (completed.returncode, report)


def test_the_grep_stderr_reader_keeps_draining_after_the_kept_bound(monkeypatch):
    """A reader that stops at MAX_GREP_STDERR blocks the child once the pipe fills up."""
    import io

    class FakeStderr(io.BytesIO):
        def __init__(self) -> None:
            super().__init__(b"e" * (audit.MAX_GREP_STDERR + 5_000))
            self.drained_to_eof = False

        def read1(self, size: int = -1) -> bytes:
            chunk = super().read1(size)
            if not chunk:
                self.drained_to_eof = True
            return chunk

    class FakeProcess:
        def __init__(self) -> None:
            self.stdout = io.BytesIO(b"")
            self.stderr = FakeStderr()

        def kill(self) -> None:
            pass

        def wait(self, timeout=None) -> int:
            return 0

    fake = FakeProcess()
    monkeypatch.setattr(audit.subprocess, "Popen", lambda *args, **kwargs: fake)

    code, out, err, truncated = audit._run_git_grep(["git", "grep"], limit=1024)

    assert code == 0
    assert truncated is False
    assert len(err) == audit.MAX_GREP_STDERR, len(err)
    assert fake.stderr.drained_to_eof, "stderr was not drained to EOF"


def test_the_excluded_subtree_pathspec_is_literal_not_a_glob(tmp_path):
    """An audited directory named `old[1]` must not exclude the sibling `old1` as a glob.

    The pathspec glob class `[1]` matches the sibling file `old1`, so its reference to the audited
    path was excluded from both inventories and `git grep`, and the CLI exited 0.
    """
    repo = _repo_with_commit(tmp_path / "survivor")
    oldtree = repo / "old[1]"
    oldtree.mkdir()
    _write(oldtree / "clean.txt", "nothing here\n")
    _write(repo / "old1", f"ref: {oldtree}\n")

    completed = _cli_against_oldtree(tmp_path, path=oldtree)
    report = json.loads(completed.stdout)

    assert completed.returncode == 1, (completed.returncode, report)


def test_a_symlinked_index_in_the_git_dir_is_reported(tmp_path):
    """`.git/index` symlinked into the audited checkout removes the surviving checkout's index."""
    oldtree = tmp_path / "oldtree"
    oldtree.mkdir()
    repo = _repo_with_commit(tmp_path / "survivor")
    index = repo / ".git" / "index"
    saved = _write(oldtree / "saved-index", "")
    saved.write_bytes(index.read_bytes())
    index.unlink()
    index.symlink_to(saved)

    completed = _cli_against_oldtree(tmp_path, path=oldtree)
    report = json.loads(completed.stdout)

    assert completed.returncode == 1, (completed.returncode, report)


def test_an_oversized_git_pointer_is_not_read_whole(tmp_path, monkeypatch):
    """A malformed `.git` pointer must be read bounded, not slurped before the size limit applies."""
    worktree, gitdir = _linked_worktree(tmp_path)
    pointer = worktree / ".git"
    pointer.write_text(f"gitdir: {gitdir}\n" + "x" * (audit.MAX_GITFILE_BYTES * 10))
    real_read_bytes = Path.read_bytes

    def refuse(self):
        if self == pointer:
            raise AssertionError("the .git pointer was read whole")
        return real_read_bytes(self)

    monkeypatch.setattr(Path, "read_bytes", refuse)

    assert audit._git_dir(worktree) == gitdir


def test_a_linked_worktree_local_head_symlinked_into_the_tree_is_reported(tmp_path):
    """The worktree-local HEAD can be a link into the audited tree while the common HEAD is clean."""
    oldtree = tmp_path / "oldtree"
    oldtree.mkdir()
    worktree, gitdir = _linked_worktree(tmp_path)
    saved = _write(oldtree / "worktree-HEAD", "")
    saved.write_text((gitdir / "HEAD").read_text())
    (gitdir / "HEAD").unlink()
    (gitdir / "HEAD").symlink_to(saved)

    completed = _cli_against_oldtree(tmp_path, path=oldtree)
    report = json.loads(completed.stdout)

    assert completed.returncode == 1, (completed.returncode, report)


def test_an_oversized_git_config_is_reported_not_read_whole(tmp_path):
    """A huge Git configuration must be bounded and reported partial, not slurped into memory."""
    oldtree = tmp_path / "oldtree"
    oldtree.mkdir()
    repo = _repo_with_commit(tmp_path / "survivor")
    config = repo / ".git" / "config"
    limit = getattr(audit, "MAX_METADATA_BYTES", 2 * 1024 * 1024)
    config.write_text(config.read_text() + "#" + "x" * (limit * 2))

    completed = _cli_against_oldtree(tmp_path, path=oldtree)
    report = json.loads(completed.stdout)

    assert completed.returncode == 6, (completed.returncode, report)
    assert any("NOT fully audited" in str(note) for note in report.get("notes", [])), report


def test_an_oversized_alternates_file_is_reported_not_read_whole(tmp_path):
    """A huge objects/info/alternates file must be bounded and reported partial."""
    oldtree = tmp_path / "oldtree"
    oldtree.mkdir()
    repo = _repo_with_commit(tmp_path / "survivor")
    alternates = repo / ".git" / "objects" / "info" / "alternates"
    alternates.parent.mkdir(parents=True, exist_ok=True)
    limit = getattr(audit, "MAX_METADATA_BYTES", 2 * 1024 * 1024)
    alternates.write_text("#" + "x" * (limit * 2) + "\n")

    completed = _cli_against_oldtree(tmp_path, path=oldtree)
    report = json.loads(completed.stdout)

    assert completed.returncode == 6, (completed.returncode, report)
    assert any("NOT fully audited" in str(note) for note in report.get("notes", [])), report


def test_git_config_output_over_the_bound_is_an_incomplete_audit(tmp_path, monkeypatch):
    """A `git config --list` output past the bound must be killed and reported, not captured whole."""
    import io

    class FakeProcess:
        def __init__(self, data: bytes) -> None:
            self.stdout = io.BytesIO(data)
            self.stderr = io.BytesIO(b"")
            self.args: list[str] = []
            self.killed = False

        def kill(self) -> None:
            self.killed = True

        def wait(self, timeout=None) -> int:
            return 0

        def poll(self) -> int:
            return 0

        def communicate(self, input=None, timeout=None):
            return ("", "")

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

    repo = _repo_with_commit(tmp_path / "survivor")
    monkeypatch.setattr(audit, "MAX_GIT_CONFIG_OUTPUT", 64, raising=False)
    data = b"file:/x/config\0core.worktree\n/clean\0" * 10
    process = FakeProcess(data)
    monkeypatch.setattr(audit.subprocess, "Popen", lambda *args, **kwargs: process)

    hits = audit.scan_git_config_semantics(repo, "/srv/old-checkout")

    assert process.killed
    assert any(hit.get("status") and "exceeded" in str(hit.get("text")) for hit in hits), hits


def test_a_hook_helper_in_a_subdirectory_is_inspected(tmp_path):
    """A hook can invoke a relative helper in hooks/tools; skipping that subtree read as clean."""
    oldtree = tmp_path / "oldtree"
    oldtree.mkdir()
    repo = _repo_with_commit(tmp_path / "survivor")
    hooks = tmp_path / "outside-hooks"
    (hooks / "tools").mkdir(parents=True)
    _write(hooks / "pre-commit", "#!/bin/sh\nexec tools/helper.sh\n")
    _write(hooks / "tools" / "helper.sh", f"echo {oldtree}/deploy\n")
    _git(repo, "config", "core.hooksPath", str(hooks))

    completed = _cli_against_oldtree(tmp_path, path=oldtree)
    report = json.loads(completed.stdout)

    assert completed.returncode == 1, (completed.returncode, report)


def test_the_file_inventories_are_bounded_and_report_truncation(tmp_path, monkeypatch):
    """A checkout with more paths than the inventory bound must be reported, not captured whole."""
    repo = _repo_with_commit(tmp_path / "survivor")
    for index in range(40):
        _write(repo / f"file-{index:03d}.txt", "x\n")
    monkeypatch.setattr(audit, "MAX_INVENTORY_OUTPUT", 64, raising=False)

    hits = audit.scan_repos(tmp_path, str(tmp_path / "old-checkout"))
    texts = [str(hit.get("text", "")) for hit in hits if hit.get("status")]

    assert any("file list NOT fully inventoried" in text for text in texts), hits
    assert any("symlinks NOT fully audited" in text for text in texts), hits


def test_a_commondir_with_a_symlinked_dotdot_component_is_reported(tmp_path):
    """`/opt/alias/../shared` traverses alias before `..`; normalising loses the hop."""
    oldtree = tmp_path / "oldtree"
    (oldtree / "sub").mkdir(parents=True)
    (oldtree / "shared").mkdir()
    opt = tmp_path / "opt"
    opt.mkdir()
    (opt / "alias").symlink_to(oldtree / "sub", target_is_directory=True)
    worktree, gitdir = _linked_worktree(tmp_path)
    (gitdir / "commondir").write_text(f"{opt}/alias/../shared\n")

    completed = _cli_against_oldtree(tmp_path, path=oldtree)
    report = json.loads(completed.stdout)

    assert completed.returncode == 1, (completed.returncode, report)


def test_a_trigger_prefixed_condition_path_is_inspected(tmp_path, capsys):
    """`ConditionPathExists=|/opt/active` uses the supported `|` trigger prefix."""
    old = tmp_path / "old-checkout"
    old.mkdir()
    active = tmp_path / "active"
    active.symlink_to(old, target_is_directory=True)
    units = tmp_path / "units"
    unit = _write(units / "app.service", f"[Service]\nConditionPathExists=|{active}\n")
    empty = tmp_path / "empty"
    empty.mkdir()

    code = audit.main([
        "--path", str(old), "--units-dir", str(units), "--cron-dir", str(empty),
        "--proc-root", str(empty), "--home", str(empty), "--repos-root", str(empty),
        "--no-crontab", "--json",
    ])
    report = json.loads(capsys.readouterr().out)

    assert code == 1, report
    assert any(hit["file"] == str(unit) for hit in report["units"]), report


def test_a_double_prefixed_sandbox_path_is_inspected(tmp_path, capsys):
    """`ReadWritePaths=-+/opt/active` carries both the `-` and `+` prefixes."""
    old = tmp_path / "old-checkout"
    old.mkdir()
    active = tmp_path / "active"
    active.symlink_to(old, target_is_directory=True)
    units = tmp_path / "units"
    unit = _write(units / "app.service", f"[Service]\nReadWritePaths=-+{active}\n")
    empty = tmp_path / "empty"
    empty.mkdir()

    code = audit.main([
        "--path", str(old), "--units-dir", str(units), "--cron-dir", str(empty),
        "--proc-root", str(empty), "--home", str(empty), "--repos-root", str(empty),
        "--no-crontab", "--json",
    ])
    report = json.loads(capsys.readouterr().out)

    assert code == 1, report
    assert any(hit["file"] == str(unit) for hit in report["units"]), report


def test_a_crontab_command_path_through_a_symlink_is_reported(tmp_path):
    """`0 4 * * * /opt/active/run.sh` reaches the tree through the /opt/active symlink."""
    old = tmp_path / "old-checkout"
    old.mkdir()
    _write(old / "run.sh", "#!/bin/sh\n")
    active = tmp_path / "active"
    active.symlink_to(old, target_is_directory=True)

    hits = audit.scan_cron([], [f"0 4 * * * {active}/run.sh"], str(old))

    assert any(hit["file"] == "crontab" for hit in hits), hits


@pytest.mark.parametrize("operator", ["2>", "1>", "2>>", ">>", ">"])
def test_a_cron_redirect_target_through_a_symlink_is_reported(tmp_path, operator):
    """`... 2>/opt/active/err.log` names a path whose symlink hop must be link-checked."""
    old = tmp_path / "old-checkout"
    old.mkdir()
    active = tmp_path / "active"
    active.symlink_to(old, target_is_directory=True)
    line = f"0 4 * * * /usr/bin/wrapper {operator}{active}/err.log"

    paths = audit._cron_command_paths(line)
    assert f"{active}/err.log" in paths, paths
    hits = audit.scan_cron([], [line], str(old))
    assert any(
        not hit.get("status") and hit["file"] == "crontab" for hit in hits
    ), hits
    cron = tmp_path / "cron"
    job = _write(cron / "job", line + "\n")
    empty = tmp_path / "empty"
    empty.mkdir()
    completed = _run_cli(
        "--path",
        str(old),
        "--units-dir",
        str(empty),
        "--cron-dir",
        str(cron),
        "--proc-root",
        str(empty),
        "--no-crontab",
        "--repos-root",
        str(empty),
        "--home",
        str(empty),
        "--json",
    )

    assert completed.returncode == 1, (
        completed.returncode,
        completed.stderr[-300:],
        completed.stdout[-300:],
    )
    report = json.loads(completed.stdout)
    assert any(
        not hit.get("status") and hit["file"] == str(job)
        for hit in report["cron"]
    ), report["cron"]


def test_a_crontab_command_external_script_is_content_scanned(tmp_path):
    """A cron script outside the roots that invokes the audited tree is a live dependency."""
    old = tmp_path / "old-checkout"
    old.mkdir()
    script = _write(tmp_path / "opt" / "run.sh", f"#!/bin/sh\nexec {old}/real.sh\n")

    hits = audit.scan_cron([], [f"0 4 * * * {script}"], str(old))

    assert any(
        not hit.get("status") and hit["file"] == str(script)
        for hit in hits
    ), hits


@pytest.mark.parametrize("layout", ["file", "directory"])
def test_a_system_crontab_job_external_script_is_reported(
    tmp_path, monkeypatch, capsys, layout
):
    """`/etc/crontab` and `/etc/cron.d/*` put a username between schedule and command."""
    old = tmp_path / "old-checkout"
    old.mkdir()
    owner_home = tmp_path / "var" / "root"
    script = _write(owner_home / "opt" / "start.sh", f"#!/bin/sh\nexec {old}/run.sh\n")
    cron_root = tmp_path / ("crontab" if layout == "file" else "cron.d")
    _write(
        cron_root if layout == "file" else cron_root / "job",
        "0 4 * * * root ~/opt/start.sh\n",
    )
    empty = tmp_path / "empty"
    empty.mkdir()
    # The job owner's passwd home, not the process HOME, resolves the `~` command path.
    monkeypatch.setenv("HOME", str(tmp_path / "proc-home"))
    _fake_passwd_home(monkeypatch, owner_home, "root")

    code = audit.main([
        "--path",
        str(old),
        "--units-dir",
        str(empty),
        "--cron-dir",
        str(cron_root),
        "--proc-root",
        str(empty),
        "--home",
        str(empty),
        "--repos-root",
        str(empty),
        "--no-crontab",
        "--json",
    ])
    report = json.loads(capsys.readouterr().out)

    assert code == 1, (code, report)
    assert any(
        not hit.get("status") and hit["file"] == str(script)
        for hit in report["cron"]
    ), report


def test_a_reboot_macro_job_external_script_is_reported(tmp_path):
    """`@reboot /opt/start.sh` has no five schedule fields, but its command still runs at boot."""
    old = tmp_path / "old-checkout"
    old.mkdir()
    script = _write(tmp_path / "opt" / "boot.sh", f"#!/bin/sh\nexec {old}/run.sh\n")
    result = _run_with_crontab(
        tmp_path,
        f"#!/bin/sh\necho '@reboot {script}'\nexit 0\n",
    )

    assert result.returncode == 1, (result.returncode, result.stdout[-400:])
    assert str(script) in result.stdout


def test_a_reboot_macro_command_path_through_a_symlink_is_reported(tmp_path):
    """`@reboot /opt/active/run.sh` traverses the symlink into the tree like a five-field job."""
    old = tmp_path / "old-checkout"
    old.mkdir()
    _write(old / "run.sh", "#!/bin/sh\n")
    active = tmp_path / "active"
    active.symlink_to(old, target_is_directory=True)

    hits = audit.scan_cron([], [f"@reboot {active}/run.sh"], str(old))

    assert any(hit["file"] == "crontab" for hit in hits), hits


def test_a_non_utf8_symlink_name_is_still_inspected(tmp_path):
    """A symlink name with a non-UTF-8 byte must not be mangled into a different, missing path."""
    repo = tmp_path / "repo"
    repo.mkdir()
    subprocess.run(["git", "init", "-q", str(repo)], check=True)
    name = os.fsencode(str(repo)) + b"/bad-\xff-link.conf"
    os.symlink(NEEDLE + "/missing.conf", name)
    subprocess.run(["git", "-C", str(repo), "add", "-A"], check=True)

    hits = audit.scan_repos(tmp_path, NEEDLE)

    assert any(not hit.get("status") and "bad-" in hit.get("file", "") for hit in hits), hits


def test_cli_reports_a_non_utf8_symlink_without_crashing(tmp_path):
    """A lone surrogate in a hit must not raise UnicodeEncodeError on text stdout."""
    old = tmp_path / "old-checkout"
    old.mkdir()
    (old / "deploy.sh").write_text("#!/bin/sh\n")
    repo = tmp_path / "repo"
    repo.mkdir()
    subprocess.run(["git", "init", "-q", str(repo)], check=True)
    name = os.fsencode(str(repo)) + b"/bad-\xff-link.conf"
    os.symlink(str(old / "deploy.sh"), name)
    subprocess.run(["git", "-C", str(repo), "add", "-A"], check=True)
    empty = tmp_path / "empty"
    empty.mkdir()

    completed = _run_cli(
        "--path",
        str(old),
        "--repos-root",
        str(tmp_path),
        "--units-dir",
        str(empty),
        "--cron-dir",
        str(empty),
        "--proc-root",
        str(empty),
        "--home",
        str(empty),
        "--no-crontab",
    )

    assert completed.returncode == 1, (completed.returncode, completed.stdout, completed.stderr)
    assert "Traceback" not in completed.stderr
    assert "reference(s) found" in completed.stdout
    assert "bad-" in completed.stdout


def test_cli_reports_a_non_utf8_colon_path_without_crashing(tmp_path):
    """The output boundary sanitises surrogates from a verbatim grep path (text and JSON)."""
    old = tmp_path / "old-checkout"
    old.mkdir()
    repo = _repo_with_commit(tmp_path / "repo")
    raw = os.fsencode(str(repo)) + b"/caf\xe9:old.md"
    with open(raw, "wb") as handle:
        handle.write(f"see {old}\n".encode())
    _git(repo, "add", ".")
    empty = tmp_path / "empty"
    empty.mkdir()
    args = [
        "--path",
        str(old),
        "--repos-root",
        str(tmp_path),
        "--units-dir",
        str(empty),
        "--cron-dir",
        str(empty),
        "--proc-root",
        str(empty),
        "--home",
        str(empty),
        "--no-crontab",
    ]

    text_run = _run_cli(*args)
    assert text_run.returncode == 1, (text_run.returncode, text_run.stdout, text_run.stderr)
    assert "Traceback" not in text_run.stderr
    assert "reference(s) found" in text_run.stdout
    assert "caf" in text_run.stdout
    assert all(not 0xD800 <= ord(char) <= 0xDFFF for char in text_run.stdout)

    json_run = _run_cli(*args, "--json")
    assert json_run.returncode == 1, (json_run.returncode, json_run.stdout, json_run.stderr)
    assert "Traceback" not in json_run.stderr
    assert all(not 0xD800 <= ord(char) <= 0xDFFF for char in json_run.stdout)
    report = json.loads(json_run.stdout)
    hits = [hit for hit in report["repos"] if not hit.get("status")]
    assert len(hits) == 1, report
    assert hits[0]["line"] == 1
    assert "caf" in hits[0]["file"] and hits[0]["file"].endswith(":old.md")


def test_cli_prints_a_non_utf8_note_without_crashing(tmp_path):
    """A lone surrogate in a status note must not raise UnicodeEncodeError on text stdout."""
    old = tmp_path / "old-checkout"
    old.mkdir()
    home = tmp_path / "home"
    home.mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()
    os.symlink(
        str(outside),
        os.fsencode(str(home)) + b"/bad-\xff-dir",
        target_is_directory=True,
    )
    empty = tmp_path / "empty"
    empty.mkdir()

    completed = _run_cli(
        "--path",
        str(old),
        "--home",
        str(home),
        "--repos-root",
        str(empty),
        "--units-dir",
        str(empty),
        "--cron-dir",
        str(empty),
        "--proc-root",
        str(empty),
        "--no-crontab",
    )

    assert completed.returncode == 6, (completed.returncode, completed.stdout, completed.stderr)
    assert "Traceback" not in completed.stderr
    assert "NOT SCANNED" in completed.stdout


def test_the_object_store_inventory_streams_lazily(tmp_path, monkeypatch):
    """A directory with millions of loose objects must not be materialised before the budget bites."""
    store = tmp_path / "objects"
    big = store / "big"
    target = _write(tmp_path / "outside-object", "x")
    for index in range(30):
        big.mkdir(parents=True, exist_ok=True)
        (big / f"object-{index:02d}").symlink_to(target)
    monkeypatch.setattr(audit, "MAX_OBJECT_ENTRIES", 5)

    real_scandir = os.scandir
    counts: dict[str, int] = {}

    class CountingScandir:
        def __init__(self, path):
            self._inner = real_scandir(path)
            self._key = str(path)
            counts.setdefault(self._key, 0)

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            self._inner.close()
            return False

        def __iter__(self):
            return self

        def __next__(self):
            entry = next(self._inner)
            counts[self._key] += 1
            return entry

        def close(self):
            self._inner.close()

    monkeypatch.setattr(audit.os, "scandir", lambda path: CountingScandir(path))

    hits = audit._scan_object_subtrees(store, NEEDLE)

    assert counts.get(str(big), 0) <= audit.MAX_OBJECT_ENTRIES, counts
    assert any("NOT fully audited" in str(hit.get("text", "")) for hit in hits), hits


def test_a_dotdot_after_a_symlinked_alias_keeps_the_traversal(tmp_path):
    """`alias/../external.service` traverses the tree before leaving it; normpath lost that hop."""
    outside = _write(tmp_path / "outside" / "external.service", "[Unit]\n")
    deploy = tmp_path / "old-checkout" / "deploy"
    subdir = deploy / "subdir"
    subdir.mkdir(parents=True)
    (deploy / "external.service").symlink_to(outside)
    (tmp_path / "alias").symlink_to(subdir)
    units = tmp_path / "units"
    units.mkdir()
    link = units / "app.service"
    link.symlink_to(tmp_path / "alias" / ".." / "external.service")

    hits = audit.scan_file(link, str(tmp_path / "old-checkout"))

    assert any(not hit.get("status") for hit in hits), hits


def test_an_oversized_symlink_target_keeps_the_dependency_hit(tmp_path, monkeypatch):
    """An oversized target's incomplete note must not discard the link's dependency hit."""
    oldtree = tmp_path / "old-checkout"
    big = oldtree / "big.service"
    big.parent.mkdir(parents=True)
    monkeypatch.setattr(audit, "MAX_SCAN_BYTES", 16)
    big.write_text("x" * 100)
    units = tmp_path / "units"
    units.mkdir()
    link = units / "app.service"
    link.symlink_to(big)

    hits = audit.scan_file(link, str(oldtree))

    assert any(not hit.get("status") for hit in hits), hits
    assert any(hit.get("status") and "larger than" in hit["text"] for hit in hits), hits


def test_an_oversized_symlink_target_still_exits_one(tmp_path, monkeypatch, capsys):
    """A known dependency stays exit 1 even when its target is too large to scan."""
    oldtree = tmp_path / "old-checkout"
    big = oldtree / "big.service"
    big.parent.mkdir(parents=True)
    monkeypatch.setattr(audit, "MAX_SCAN_BYTES", 16)
    big.write_text("x" * 100)
    units = tmp_path / "units"
    units.mkdir()
    (units / "app.service").symlink_to(big)
    empty = tmp_path / "empty"
    empty.mkdir()

    code = audit.main([
        "--path", str(oldtree), "--units-dir", str(units), "--cron-dir", str(empty),
        "--proc-root", str(empty), "--home", str(empty), "--repos-root", str(empty),
        "--no-crontab", "--json",
    ])
    report = json.loads(capsys.readouterr().out)

    assert code == 1, report


def test_a_fifo_commondir_does_not_block_the_audit(tmp_path):
    """A `commondir` FIFO with no writer must be refused before open(), not block the audit."""
    repo = tmp_path / "repo"
    gitdir = repo / ".git"
    gitdir.mkdir(parents=True)
    fifo = gitdir / "commondir"
    os.mkfifo(fifo)
    code = (
        "import sys\n"
        "from pathlib import Path\n"
        f"sys.path.insert(0, {str(SCRIPTS_DIR)!r})\n"
        "import audit_legacy_references as audit\n"
        "gitdir = Path(sys.argv[1])\n"
        "fifo = Path(sys.argv[2])\n"
        "print(audit._common_git_dir(gitdir))\n"
        "try:\n"
        "    audit._read_metadata(fifo)\n"
        "except OSError:\n"
        "    pass\n"
        "else:\n"
        "    raise SystemExit('_read_metadata accepted a FIFO')\n"
        "hits = audit.scan_git_common_dir(gitdir.parent, '/srv/old-checkout')\n"
        "assert any('commondir could not be read' in hit.get('text', '') for hit in hits), hits\n"
    )
    completed = subprocess.run(
        [sys.executable, "-c", code, str(gitdir), str(fifo)],
        capture_output=True,
        text=True,
        timeout=15,
    )

    assert completed.returncode == 0, completed.stderr
    assert completed.stdout.strip() == str(gitdir)


def test_a_file_that_grows_past_the_cap_is_not_read_in_full(tmp_path, monkeypatch):
    """The stat size is a snapshot: a log that grows before the read must hit the bound."""
    oldtree = tmp_path / "old-checkout"
    target = oldtree / "app.log"
    target.parent.mkdir(parents=True)
    target.write_text("x" * 8 + "\n")
    units = tmp_path / "units"
    units.mkdir()
    link = units / "app.service"
    link.symlink_to(target)
    monkeypatch.setattr(audit, "MAX_SCAN_BYTES", 16)
    real_probe = audit._is_probably_text

    def grow(path):
        if path == link:
            with link.open("ab") as handle:
                handle.write(b"y" * 100 + b"\n" + NEEDLE.encode() + b"\n")
        return real_probe(path)

    monkeypatch.setattr(audit, "_is_probably_text", grow)
    real_open = Path.open
    reads: list[int] = []

    class ReadSpy:
        def __init__(self, inner):
            self._inner = inner

        def read(self, size=-1):
            reads.append(size)
            return self._inner.read(size)

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return self._inner.__exit__(*exc)

    def watched_open(self, *args, **kwargs):
        handle = real_open(self, *args, **kwargs)
        mode = args[0] if args else kwargs.get("mode", "r")
        if self == link and mode == "rb":
            return ReadSpy(handle)
        return handle

    monkeypatch.setattr(Path, "open", watched_open)

    hits = audit.scan_file(link, str(oldtree))

    assert reads, "the bounded read must go through the scanner's handle"
    assert all(0 < size <= audit.MAX_SCAN_BYTES + 1 for size in reads), reads
    assert any(not hit.get("status") for hit in hits), hits
    assert any(hit.get("status") and "larger than" in hit["text"] for hit in hits), hits
    assert not any(hit.get("line") for hit in hits), hits


@pytest.mark.parametrize(
    "line",
    [
        "WorkingDirectory={alias}",
        "EnvironmentFile=-{alias}/env",
        "ExecStart=-{alias}/bin/run --flag",
        "ReadWritePaths=-{alias}",
        "ConditionPathExists=!{alias}",
        "StandardOutput=append:{alias}/log",
        "PathExists={alias}/data",
        "PathChanged={alias}/data",
        "PathModified={alias}/data",
        "PathExistsGlob={alias}/data/*",
        "DirectoryNotEmpty={alias}/data",
        "What={alias}/image",
        "Where={alias}/mnt",
    ],
)
def test_a_unit_directive_path_through_a_link_is_a_reference(tmp_path, line):
    """A unit can depend on the tree through a path its literal text never spells."""
    old = tmp_path / "old-checkout"
    active = old / "active"
    active.mkdir(parents=True)
    alias = tmp_path / "alias"
    alias.symlink_to(active, target_is_directory=True)
    units = tmp_path / "units"
    unit = _write(units / "app.service", "[Service]\n" + line.format(alias=alias) + "\n")

    hits = audit.scan_units([units], str(old))

    assert any(not hit.get("status") and hit.get("file") == str(unit) for hit in hits), hits


def test_a_unit_directive_path_through_a_link_exits_one(tmp_path, capsys):
    """With otherwise clean roots a linked directive path must still make the CLI exit 1."""
    old = tmp_path / "old-checkout"
    active = old / "active"
    active.mkdir(parents=True)
    alias = tmp_path / "alias"
    alias.symlink_to(active, target_is_directory=True)
    units = tmp_path / "units"
    _write(units / "app.service", f"[Service]\nWorkingDirectory={alias}\n")
    empty = tmp_path / "empty"
    empty.mkdir()

    code = audit.main([
        "--path", str(old), "--units-dir", str(units), "--cron-dir", str(empty),
        "--proc-root", str(empty), "--home", str(empty), "--repos-root", str(empty),
        "--no-crontab", "--json",
    ])
    report = json.loads(capsys.readouterr().out)

    assert code == 1, report
    assert any("WorkingDirectory" in hit["text"] for hit in report["units"]), report


def test_a_binding_directive_resolves_its_source(tmp_path):
    """`BindPaths=source:destination` names the source path, not one colon-joined filename."""
    old = tmp_path / "old-checkout"
    (old / "data").mkdir(parents=True)
    active = tmp_path / "active"
    active.mkdir()
    source = active / "data"
    source.symlink_to(old / "data", target_is_directory=True)
    units = tmp_path / "units"
    unit = _write(units / "app.service", f"[Service]\nBindPaths={source}:/mnt/data\n")

    hits = audit.scan_units([units], str(old))

    assert any(not hit.get("status") and hit.get("file") == str(unit) for hit in hits), hits


def test_a_bind_readonly_paths_destination_is_resolved(tmp_path):
    """The destination of `BindReadOnlyPaths=source:destination:options` is a path too."""
    old = tmp_path / "old-checkout"
    (old / "store").mkdir(parents=True)
    mnt = tmp_path / "mnt"
    mnt.mkdir()
    destination = mnt / "ro"
    destination.symlink_to(old / "store", target_is_directory=True)
    units = tmp_path / "units"
    unit = _write(
        units / "app.service", f"[Service]\nBindReadOnlyPaths=/var/lib/src:{destination}:rbind\n"
    )

    hits = audit.scan_units([units], str(old))

    assert any(not hit.get("status") and hit.get("file") == str(unit) for hit in hits), hits


def test_a_dotdot_after_a_symlinked_directive_component_is_traversed(tmp_path):
    """`alias/../runtime` traverses the alias link before `..`; collapsing it lost the dependency."""
    old = tmp_path / "old-checkout"
    (old / "subdir").mkdir(parents=True)
    outside = tmp_path / "outside"
    outside.mkdir()
    (old / "runtime").symlink_to(outside, target_is_directory=True)
    opt = tmp_path / "opt"
    opt.mkdir()
    (opt / "alias").symlink_to(old / "subdir", target_is_directory=True)
    units = tmp_path / "units"
    unit = _write(units / "app.service", f"[Service]\nWorkingDirectory={opt}/alias/../runtime\n")

    hits = audit.scan_units([units], str(old))

    assert any(not hit.get("status") and hit.get("file") == str(unit) for hit in hits), hits


@pytest.mark.parametrize("middle", ["", "# systemd ignores comments in a continuation\n"])
def test_a_continued_unit_directive_resolves_its_continuation_path(tmp_path, capsys, middle):
    """A backslash-continued ExecStart carries its script path on the next physical line."""
    old = tmp_path / "old-checkout"
    active = old / "active"
    active.mkdir(parents=True)
    alias = tmp_path / "active-link"
    alias.symlink_to(active, target_is_directory=True)
    units = tmp_path / "units"
    unit = _write(
        units / "app.service",
        f"[Service]\nExecStart=/usr/bin/python3 \\\n{middle}    {alias}/run.py\n",
    )
    empty = tmp_path / "empty"
    empty.mkdir()

    code = audit.main([
        "--path", str(old), "--units-dir", str(units), "--cron-dir", str(empty),
        "--proc-root", str(empty), "--home", str(empty), "--repos-root", str(empty),
        "--no-crontab", "--json",
    ])
    report = json.loads(capsys.readouterr().out)

    assert code == 1, report
    assert any(hit["file"] == str(unit) and hit["line"] == 2 for hit in report["units"]), report


def test_a_glob_before_a_linked_component_is_expanded(tmp_path):
    """`PathExistsGlob=/opt/act*/data` watches paths under the linked `/opt/active`, not a literal `*`."""
    old = tmp_path / "old-checkout"
    (old / "active" / "data").mkdir(parents=True)
    opt = tmp_path / "opt"
    opt.mkdir()
    (opt / "active").symlink_to(old / "active", target_is_directory=True)
    units = tmp_path / "units"
    unit = _write(units / "watch.path", f"[Path]\nPathExistsGlob={opt}/act*/data\n")

    hits = audit.scan_units([units], str(old))

    assert any(not hit.get("status") and hit.get("file") == str(unit) for hit in hits), hits


def test_an_unexpandable_glob_is_not_certified_clean(tmp_path, monkeypatch):
    """Exhausting the glob expansion budget reports incomplete coverage, not a clean unit."""
    old = tmp_path / "old-checkout"
    old.mkdir()
    many = tmp_path / "many"
    many.mkdir()
    for index in range(5):
        (many / f"entry{index}").mkdir()
    monkeypatch.setattr(audit, "MAX_GLOB_ENTRIES", 2)
    units = tmp_path / "units"
    _write(units / "watch.path", f"[Path]\nPathExistsGlob={many}/entry*\n")

    hits = audit.scan_units([units], str(old))

    assert any(
        hit.get("status") and "glob" in hit["text"] and "incomplete" in hit["text"]
        for hit in hits
    ), hits


def test_a_systemd_escaped_directive_path_is_decoded(tmp_path, capsys):
    """`WorkingDirectory=/opt/active\\x20dir` names `/opt/active dir`, not `activex20dir`."""
    old = tmp_path / "old-checkout"
    active = old / "active"
    active.mkdir(parents=True)
    alias = tmp_path / "active dir"
    alias.symlink_to(active, target_is_directory=True)
    escaped = str(alias).replace(" ", "\\x20")
    units = tmp_path / "units"
    unit = _write(units / "app.service", f"[Service]\nWorkingDirectory={escaped}\n")
    empty = tmp_path / "empty"
    empty.mkdir()

    code = audit.main([
        "--path", str(old), "--units-dir", str(units), "--cron-dir", str(empty),
        "--proc-root", str(empty), "--home", str(empty), "--repos-root", str(empty),
        "--no-crontab", "--json",
    ])
    report = json.loads(capsys.readouterr().out)

    assert code == 1, report
    assert any(hit["file"] == str(unit) and hit["line"] == 2 for hit in report["units"]), report


def test_an_out_of_range_unicode_escape_is_kept_raw(tmp_path):
    """`\\UFFFFFFFF` exceeds U+10FFFF; chr() raised ValueError and aborted the scan."""
    assert audit._decode_systemd_escapes(r"/opt/\UFFFFFFFF/app") == r"/opt/\UFFFFFFFF/app"
    assert audit._decode_systemd_escapes(r"\U0010FFFF") == "\U0010FFFF"
    units = tmp_path / "units"
    _write(
        units / "app.service",
        "[Service]\nWorkingDirectory=/opt/\\UFFFFFFFF/app\n",
    )

    hits = audit.scan_units([units], NEEDLE)

    assert not any(not hit.get("status") for hit in hits), hits


@pytest.mark.parametrize("relative", [False, True])
def test_a_collapsed_dotdot_in_hooks_path_keeps_the_traversal(tmp_path, relative):
    """`core.hooksPath=…/alias/../hooks` traverses the alias link before `..`."""
    root = tmp_path / "workspace"
    root.mkdir()
    clone = _repo_with_commit(root / "survivor")
    old = tmp_path / "old-checkout"
    (old / "deploy").mkdir(parents=True)
    outside = tmp_path / "outside-hooks"
    outside.mkdir()
    (old / "hooks").symlink_to(outside, target_is_directory=True)
    if relative:
        opt = root / "opt"
        opt.mkdir()
        (opt / "alias").symlink_to(old / "deploy")
        _git(clone, "config", "core.hooksPath", "../opt/alias/../hooks")
    else:
        opt = tmp_path / "opt"
        opt.mkdir()
        (opt / "alias").symlink_to(old / "deploy")
        _git(clone, "config", "core.hooksPath", f"{opt}/alias/../hooks")
    empty = tmp_path / "empty"
    empty.mkdir()

    completed = _run_cli(
        "--path", str(old), "--repos-root", str(root), "--units-dir", str(empty),
        "--cron-dir", str(empty), "--proc-root", str(empty), "--no-crontab",
        "--home", str(empty), "--json",
    )
    report = json.loads(completed.stdout)

    assert completed.returncode == 1, (completed.returncode, report)


def test_a_systemd_escaped_needle_is_reported(tmp_path, capsys):
    """`WorkingDirectory=/srv/old\\x2dcheckout` decodes to the needle; the literal scan misses it."""
    old = tmp_path / "old-checkout"
    old.mkdir()
    units = tmp_path / "units"
    escaped = str(old).replace("-", "\\x2d")
    unit = _write(units / "app.service", f"[Service]\nWorkingDirectory={escaped}\n")
    empty = tmp_path / "empty"
    empty.mkdir()

    code = audit.main([
        "--path", str(old), "--units-dir", str(units), "--cron-dir", str(empty),
        "--proc-root", str(empty), "--home", str(empty), "--repos-root", str(empty),
        "--no-crontab", "--json",
    ])
    report = json.loads(capsys.readouterr().out)

    assert code == 1, report
    assert any(
        hit["file"] == str(unit) and "decodes to" in hit["text"] for hit in report["units"]
    ), report


def test_a_systemd_specifier_directive_is_reported_unaudited(tmp_path, capsys):
    """`WorkingDirectory=%h/old-checkout` needs user context; it must not be silently dropped."""
    old = tmp_path / "old-checkout"
    old.mkdir()
    units = tmp_path / "units"
    unit = _write(units / "app.service", "[Service]\nWorkingDirectory=%h/old-checkout\n")
    empty = tmp_path / "empty"
    empty.mkdir()

    code = audit.main([
        "--path", str(old), "--units-dir", str(units), "--cron-dir", str(empty),
        "--proc-root", str(empty), "--home", str(empty), "--repos-root", str(empty),
        "--no-crontab", "--json",
    ])
    report = json.loads(capsys.readouterr().out)

    assert code == 6, report
    assert any(
        hit.get("status") and "specifier" in hit["text"] and hit["file"] == str(unit)
        for hit in report["notes"]
    ), report


def test_a_home_directory_unit_path_is_reported_unaudited(tmp_path, capsys):
    """`WorkingDirectory=~` resolves through User= at runtime; it must not be dropped as clean."""
    old = tmp_path / "old-checkout"
    old.mkdir()
    units = tmp_path / "units"
    unit = _write(
        units / "app.service", "[Service]\nUser=flip\nWorkingDirectory=~\n"
    )
    empty = tmp_path / "empty"
    empty.mkdir()

    code = audit.main([
        "--path", str(old), "--units-dir", str(units), "--cron-dir", str(empty),
        "--proc-root", str(empty), "--home", str(empty), "--repos-root", str(empty),
        "--no-crontab", "--json",
    ])
    report = json.loads(capsys.readouterr().out)

    assert code == 6, report
    assert any(
        hit.get("status") and "home-directory" in hit["text"] and hit["file"] == str(unit)
        for hit in report["notes"]
    ), report


@pytest.mark.parametrize("exec_form", ["executable", "argument"])
def test_an_external_exec_script_is_content_scanned(tmp_path, capsys, exec_form):
    """The executable or an absolute ExecStart argument is content-scanned for the audited tree."""
    old = tmp_path / "old-checkout"
    old.mkdir()
    script = _write(
        tmp_path / "opt" / "start.sh", f"#!/bin/sh\nexec {old}/run.sh\n"
    )
    directive = f"ExecStart={script}" if exec_form == "executable" else f"ExecStart=/bin/sh {script}"
    units = tmp_path / "units"
    _write(units / "app.service", f"[Service]\n{directive}\n")
    empty = tmp_path / "empty"
    empty.mkdir()

    code = audit.main([
        "--path", str(old), "--units-dir", str(units), "--cron-dir", str(empty),
        "--proc-root", str(empty), "--home", str(empty), "--repos-root", str(empty),
        "--no-crontab", "--json",
    ])
    report = json.loads(capsys.readouterr().out)

    assert code == 1, report
    assert any(
        not hit.get("status") and hit["file"] == str(script) and hit["line"] == 2
        for hit in report["units"]
    ), report


def test_an_exec_script_symlink_alias_content_is_reported(tmp_path, capsys):
    """Issue #338: script content naming /opt/active/run.sh through a tree alias must not exit clean."""
    old = tmp_path / "old-checkout"
    old.mkdir()
    _write(old / "run.sh", "#!/bin/sh\necho real\n")
    opt = tmp_path / "opt"
    opt.mkdir()
    active = opt / "active"
    active.symlink_to(old, target_is_directory=True)
    script = _write(
        opt / "start.sh", f"#!/bin/sh\nexec {active}/run.sh\n"
    )
    units = tmp_path / "units"
    _write(units / "app.service", f"[Service]\nExecStart={script}\n")
    empty = tmp_path / "empty"
    empty.mkdir()

    code = audit.main([
        "--path", str(old), "--units-dir", str(units), "--cron-dir", str(empty),
        "--proc-root", str(empty), "--home", str(empty), "--repos-root", str(empty),
        "--no-crontab", "--json",
    ])
    report = json.loads(capsys.readouterr().out)

    assert code == 1, report
    assert any(
        not hit.get("status")
        and hit["file"] == str(script)
        and hit["line"] == 2
        and "resolves to" in hit["text"]
        for hit in report["units"]
    ), report


def test_an_exec_script_literal_path_is_still_reported(tmp_path):
    """A literal audited-tree path in script content keeps the existing line hit."""
    old = tmp_path / "old-checkout"
    old.mkdir()
    script = _write(
        tmp_path / "opt" / "start.sh", f"#!/bin/sh\nexec {old}/run.sh\n"
    )
    units = tmp_path / "units"
    _write(units / "app.service", f"[Service]\nExecStart={script}\n")

    hits = audit.scan_units([units], str(old))

    assert any(
        not hit.get("status") and hit["file"] == str(script) and hit["line"] == 2
        for hit in hits
    ), hits
    assert not any(hit.get("status") for hit in hits), hits


def test_an_exec_script_path_outside_tree_aliases_is_not_reported(tmp_path):
    """Ordinary paths, comments and format-string words in a script are not new hits."""
    old = tmp_path / "old-checkout"
    old.mkdir()
    opt = tmp_path / "opt"
    opt.mkdir()
    (opt / "active").symlink_to(old, target_is_directory=True)
    other = tmp_path / "other"
    other.mkdir()
    _write(other / "run.sh", "#!/bin/sh\necho ok\n")
    script = _write(
        opt / "start.sh",
        "#!/bin/sh\n"
        f"# exec {opt}/active/run.sh\n"
        "PATH=/usr/bin:/bin\n"
        "date +%Y/%m/%d >/dev/null\n"
        "printf %s hello\n"
        f"exec {other}/run.sh --flag\n",
    )
    units = tmp_path / "units"
    _write(units / "app.service", f"[Service]\nExecStart={script}\n")

    hits = audit.scan_units([units], str(old))

    assert not any(hit["file"] == str(script) for hit in hits), hits


def test_an_alternate_with_dotdot_after_a_symlink_keeps_the_traversal(tmp_path):
    """`alternates` entry `/opt/alias/../objects` traverses the alias link before `..`."""
    old = tmp_path / "old-checkout"
    (old / "subdir").mkdir(parents=True)
    outside = tmp_path / "outside-store"
    outside.mkdir()
    (old / "objects").symlink_to(outside, target_is_directory=True)
    opt = tmp_path / "opt"
    opt.mkdir()
    (opt / "alias").symlink_to(old / "subdir", target_is_directory=True)
    (opt / "objects").mkdir()
    clone = _repo_with_commit(tmp_path / "survivor")
    alternates = clone / ".git" / "objects" / "info" / "alternates"
    alternates.parent.mkdir(parents=True, exist_ok=True)
    alternates.write_text(f"{opt}/alias/../objects\n")

    hits = audit.scan_alternates(clone, str(old))

    assert any(not hit.get("status") for hit in hits), hits


def test_an_external_environment_file_is_content_scanned(tmp_path, capsys):
    """A unit naming an external EnvironmentFile whose content references the tree must exit 1."""
    old = tmp_path / "old-checkout"
    old.mkdir()
    env_file = _write(tmp_path / "etc" / "app.env", f"MEDIA_ROOT={old}/media\n")
    units = tmp_path / "units"
    _write(units / "app.service", f"[Service]\nEnvironmentFile={env_file}\n")
    empty = tmp_path / "empty"
    empty.mkdir()

    code = audit.main([
        "--path", str(old), "--units-dir", str(units), "--cron-dir", str(empty),
        "--proc-root", str(empty), "--home", str(empty), "--repos-root", str(empty),
        "--no-crontab", "--json",
    ])
    report = json.loads(capsys.readouterr().out)

    assert code == 1, report
    assert any(
        not hit.get("status") and hit["file"] == str(env_file) and hit["line"] == 1
        for hit in report["units"]
    ), report


def test_an_environment_value_through_a_symlink_is_reported(tmp_path, capsys):
    """Environment=KEY=/opt/active must inspect /opt/active even when no literal needle appears."""
    old = tmp_path / "old-checkout"
    media = old / "media"
    media.mkdir(parents=True)
    active = tmp_path / "opt" / "active"
    active.parent.mkdir()
    active.symlink_to(media, target_is_directory=True)
    units = tmp_path / "units"
    unit = _write(
        units / "app.service", f"[Service]\nEnvironment=MEDIA_ROOT={active}\n"
    )
    empty = tmp_path / "empty"
    empty.mkdir()

    code = audit.main([
        "--path", str(old), "--units-dir", str(units), "--cron-dir", str(empty),
        "--proc-root", str(empty), "--home", str(empty), "--repos-root", str(empty),
        "--no-crontab", "--json",
    ])
    report = json.loads(capsys.readouterr().out)

    assert code == 1, report
    assert any(
        not hit.get("status") and hit["file"] == str(unit) and hit["line"] == 2
        for hit in report["units"]
    ), report


def test_an_environment_file_assignment_through_a_symlink_is_reported(tmp_path, capsys):
    """KEY=/opt/active in an EnvironmentFile must inspect the link like a unit directive."""
    old = tmp_path / "old-checkout"
    media = old / "media"
    media.mkdir(parents=True)
    active = tmp_path / "opt" / "active"
    active.parent.mkdir()
    active.symlink_to(media, target_is_directory=True)
    env_file = _write(tmp_path / "etc" / "app.env", f"MEDIA_ROOT={active}\n")
    units = tmp_path / "units"
    _write(units / "app.service", f"[Service]\nEnvironmentFile={env_file}\n")
    empty = tmp_path / "empty"
    empty.mkdir()

    code = audit.main([
        "--path", str(old), "--units-dir", str(units), "--cron-dir", str(empty),
        "--proc-root", str(empty), "--home", str(empty), "--repos-root", str(empty),
        "--no-crontab", "--json",
    ])
    report = json.loads(capsys.readouterr().out)

    assert code == 1, report
    assert any(
        not hit.get("status") and hit["file"] == str(env_file) and hit["line"] == 1
        for hit in report["units"]
    ), report


def test_environment_file_directory_contents_are_scanned(tmp_path, capsys):
    old = tmp_path / "old-checkout"
    old.mkdir()
    env_dir = tmp_path / "etc" / "app" / "env.d"
    _write(env_dir / "media.conf", f"MEDIA_ROOT={old}/media\n")
    units = tmp_path / "units"
    _write(units / "app.service", f"[Service]\nEnvironmentFile={env_dir}\n")
    empty = tmp_path / "empty"
    empty.mkdir()

    code = audit.main([
        "--path", str(old), "--units-dir", str(units), "--cron-dir", str(empty),
        "--proc-root", str(empty), "--home", str(empty), "--repos-root", str(empty),
        "--no-crontab", "--json",
    ])
    report = json.loads(capsys.readouterr().out)

    assert code == 1, report
    assert any(
        not hit.get("status")
        and hit["file"] == str(env_dir / "media.conf")
        and hit["line"] == 1
        for hit in report["units"]
    ), report


def test_an_environment_file_glob_matching_a_directory_is_scanned(tmp_path, capsys):
    old = tmp_path / "old-checkout"
    old.mkdir()
    env_dir = tmp_path / "env-one"
    _write(env_dir / "media.env", f"MEDIA_ROOT={old}/media\n")
    units = tmp_path / "units"
    _write(units / "app.service", f"[Service]\nEnvironmentFile={tmp_path}/env-*\n")
    empty = tmp_path / "empty"
    empty.mkdir()

    code = audit.main([
        "--path", str(old), "--units-dir", str(units), "--cron-dir", str(empty),
        "--proc-root", str(empty), "--home", str(empty), "--repos-root", str(empty),
        "--no-crontab", "--json",
    ])
    report = json.loads(capsys.readouterr().out)

    assert code == 1, report
    assert any(
        not hit.get("status")
        and hit["file"] == str(env_dir / "media.env")
        and hit["line"] == 1
        for hit in report["units"]
    ), report


def test_an_environment_file_glob_matching_a_link_is_expanded(tmp_path, capsys):
    """`EnvironmentFile=/opt/env*/app.env` must expand and inspect a matching symlink."""
    old = tmp_path / "old-checkout"
    old.mkdir()
    target = old / "app.env"
    target.write_text("OK=1\n")
    matching = tmp_path / "env-one"
    matching.mkdir()
    (matching / "app.env").symlink_to(target)
    units = tmp_path / "units"
    unit = _write(units / "app.service", f"[Service]\nEnvironmentFile={tmp_path}/env*/app.env\n")
    empty = tmp_path / "empty"
    empty.mkdir()

    code = audit.main([
        "--path", str(old), "--units-dir", str(units), "--cron-dir", str(empty),
        "--proc-root", str(empty), "--home", str(empty), "--repos-root", str(empty),
        "--no-crontab", "--json",
    ])
    report = json.loads(capsys.readouterr().out)

    assert code == 1, report
    assert any(
        not hit.get("status") and hit["file"] == str(unit) and hit["line"] == 2
        for hit in report["units"]
    ), report


def test_an_environment_file_symlink_loop_is_not_clean(tmp_path, capsys):
    """A looping EnvironmentFile cannot be read; the audit must be incomplete, not clean."""
    old = tmp_path / "old-checkout"
    old.mkdir()
    envs = tmp_path / "etc"
    envs.mkdir()
    first = envs / "a.env"
    second = envs / "b.env"
    first.symlink_to(second)
    second.symlink_to(first)
    units = tmp_path / "units"
    _write(units / "app.service", f"[Service]\nEnvironmentFile={first}\n")
    empty = tmp_path / "empty"
    empty.mkdir()

    code = audit.main([
        "--path", str(old), "--units-dir", str(units), "--cron-dir", str(empty),
        "--proc-root", str(empty), "--home", str(empty), "--repos-root", str(empty),
        "--no-crontab", "--json",
    ])
    report = json.loads(capsys.readouterr().out)

    assert code == 6, report
    assert report["notes"], report


@pytest.mark.parametrize(
    "relative",
    [
        "deploy/app.service",
        "deploy/app.service.d/override.conf",
        "deploy/service.d/override.conf",
    ],
)
def test_an_escaped_directive_in_a_tracked_repository_unit_is_reported(tmp_path, relative):
    """`git grep` searches the literal needle; a tracked unit with `\\x2d` needs semantic scanning."""
    old = tmp_path / "old-checkout"
    old.mkdir()
    repo = tmp_path / "repo"
    repo.mkdir()
    subprocess.run(["git", "init", "-q", str(repo)], check=True)
    escaped = str(old).replace("-", "\\x2d")
    _write(repo / relative, f"[Service]\nWorkingDirectory={escaped}\n")
    subprocess.run(["git", "-C", str(repo), "add", "."], check=True)

    hits = audit.scan_repos(repo, str(old))

    assert any(
        not hit.get("status")
        and "decodes to" in hit.get("text", "")
        and str(hit.get("file", "")).endswith(relative)
        for hit in hits
    ), hits


def test_a_collapsed_gitdir_pointer_keeps_the_link_traversal(tmp_path):
    """`gitdir: /opt/alias/../metadata` traverses alias into the tree before `..`."""
    old = tmp_path / "old-checkout"
    (old / "subdir").mkdir(parents=True)
    external = tmp_path / "external-metadata"
    external.mkdir()
    (old / "metadata").symlink_to(external, target_is_directory=True)
    opt = tmp_path / "opt"
    opt.mkdir()
    (opt / "alias").symlink_to(old / "subdir", target_is_directory=True)
    (opt / "metadata").mkdir()
    (opt / "metadata" / "config").write_text("[core]\n")
    worktree = tmp_path / "survivor"
    worktree.mkdir()
    pointer = _write(worktree / ".git", f"gitdir: {opt}/alias/../metadata\n")

    hits = audit.scan_git_pointer(worktree, str(old))

    assert any(
        not hit.get("status") and hit["file"] == str(pointer) and "gitdir" in hit["text"]
        for hit in hits
    ), hits
    assert audit._git_dir(worktree) == Path(f"{opt}/alias/../metadata")


def test_a_dotdot_normalized_unit_path_is_reported(tmp_path, capsys):
    """`WorkingDirectory=/srv/x/../old` resolves to the tree without any literal needle or link."""
    old = tmp_path / "old"
    old.mkdir()
    (tmp_path / "x").mkdir()
    units = tmp_path / "units"
    unit = _write(units / "app.service", f"[Service]\nWorkingDirectory={tmp_path}/x/../old\n")
    empty = tmp_path / "empty"
    empty.mkdir()

    code = audit.main([
        "--path", str(old), "--units-dir", str(units), "--cron-dir", str(empty),
        "--proc-root", str(empty), "--home", str(empty), "--repos-root", str(empty),
        "--no-crontab", "--json",
    ])
    report = json.loads(capsys.readouterr().out)

    assert code == 1, report
    assert any(
        hit["file"] == str(unit) and "normalizes to" in hit["text"] for hit in report["units"]
    ), report


def test_an_embedded_chdir_argument_is_reported(tmp_path, capsys):
    """`ExecStart=env --chdir=/opt/active true` names a path inside an assignment-style arg."""
    old = tmp_path / "old"
    old.mkdir()
    active = tmp_path / "active"
    active.symlink_to(old, target_is_directory=True)
    units = tmp_path / "units"
    unit = _write(
        units / "app.service",
        f"[Service]\nExecStart=/usr/bin/env --chdir={active} /usr/bin/true\n",
    )
    empty = tmp_path / "empty"
    empty.mkdir()

    code = audit.main([
        "--path", str(old), "--units-dir", str(units), "--cron-dir", str(empty),
        "--proc-root", str(empty), "--home", str(empty), "--repos-root", str(empty),
        "--no-crontab", "--json",
    ])
    report = json.loads(capsys.readouterr().out)

    assert code == 1, report
    assert any(
        hit["file"] == str(unit) and ("symlink" in hit["text"] or "resolves" in hit["text"])
        for hit in report["units"]
    ), report


def test_a_plus_prefixed_sandbox_path_is_reported(tmp_path, capsys):
    """`ReadWritePaths=+/opt/active`: systemd accepts the `+` prefix; the path must be inspected."""
    old = tmp_path / "old"
    old.mkdir()
    active = tmp_path / "active"
    active.symlink_to(old, target_is_directory=True)
    units = tmp_path / "units"
    unit = _write(units / "app.service", f"[Service]\nReadWritePaths=+{active}\n")
    empty = tmp_path / "empty"
    empty.mkdir()

    code = audit.main([
        "--path", str(old), "--units-dir", str(units), "--cron-dir", str(empty),
        "--proc-root", str(empty), "--home", str(empty), "--repos-root", str(empty),
        "--no-crontab", "--json",
    ])
    report = json.loads(capsys.readouterr().out)

    assert code == 1, report
    assert any(
        hit["file"] == str(unit) and ("symlink" in hit["text"] or "resolves" in hit["text"])
        for hit in report["units"]
    ), report


def test_truncated_file_inventories_are_reported_with_a_nonzero_exit(tmp_path, monkeypatch):
    """A killed inventory returns non-zero and truncated=True; both reports must still appear."""
    repo = _repo_with_commit(tmp_path / "survivor")
    _write(repo / "tracked.txt", "x\n")
    real_capture = audit._run_capture_bounded

    def capped(argv, limit, timeout=120.0, errors="replace"):
        if "ls-files" in argv:
            return 1, "tracked.txt\0", "", True
        return real_capture(argv, limit, timeout=timeout, errors=errors)

    monkeypatch.setattr(audit, "_run_capture_bounded", capped)

    hits = audit.scan_repos(tmp_path, str(tmp_path / "old-checkout"))
    texts = [str(hit.get("text", "")) for hit in hits if hit.get("status")]

    assert any("file list NOT fully inventoried" in text for text in texts), hits
    assert any("symlinks NOT fully audited" in text for text in texts), hits


def test_both_needle_spellings_are_searched_for_a_symlinked_path_prefix(tmp_path):
    real = tmp_path / "var" / "home"
    old = real / "old-checkout"
    (old / "bin").mkdir(parents=True)
    home = tmp_path / "home"
    home.symlink_to(real, target_is_directory=True)
    supplied = str(home / "old-checkout")
    resolved = str(old)

    for spelling in (supplied, resolved):
        assert audit._matches(f"WorkingDirectory={spelling}/bin/app", supplied)
    assert not audit._matches(f"/backup{resolved}/bin/app", supplied)
    assert not audit._matches(f"{resolved}-loop/bin/app", supplied)


def test_a_symlinked_needle_finds_resolved_unit_references(tmp_path, capsys):
    real = tmp_path / "var" / "home"
    old = real / "old-checkout"
    old.mkdir(parents=True)
    home = tmp_path / "home"
    home.symlink_to(real, target_is_directory=True)
    supplied = str(home / "old-checkout")
    resolved = str(old)
    units = tmp_path / "units"
    unit = _write(units / "app.service", f"[Service]\nWorkingDirectory={resolved}/bin\n")
    empty = tmp_path / "empty"
    empty.mkdir()

    code = audit.main([
        "--path", supplied, "--units-dir", str(units), "--cron-dir", str(empty),
        "--proc-root", str(empty), "--home", str(empty), "--repos-root", str(empty),
        "--no-crontab", "--json",
    ])
    report = json.loads(capsys.readouterr().out)

    assert code == 1, report
    assert any(
        not hit.get("status") and hit["file"] == str(unit) and hit["line"] == 2
        for hit in report["units"]
    ), report


def test_a_symlinked_needle_finds_resolved_repository_references(tmp_path):
    real = tmp_path / "var" / "home"
    old = real / "old-checkout"
    old.mkdir(parents=True)
    home = tmp_path / "home"
    home.symlink_to(real, target_is_directory=True)
    supplied = str(home / "old-checkout")
    repo = _repo_with_commit(tmp_path / "repos" / "survivor")
    _write(repo / "notes.md", f"path {old}/bin/run\n")

    hits = audit.scan_repos(tmp_path / "repos", supplied)

    assert any(
        not hit.get("status") and hit.get("file", "").endswith("notes.md") for hit in hits
    ), hits


def test_a_symlinked_needle_matches_links_and_decoded_or_normalized_directives(tmp_path):
    real = tmp_path / "var" / "home"
    old = real / "old-checkout"
    old.mkdir(parents=True)
    home = tmp_path / "home"
    home.symlink_to(real, target_is_directory=True)
    supplied = str(home / "old-checkout")
    link = tmp_path / "service.link"
    link.symlink_to(old)

    link_hits = audit._link_hits(link, supplied)
    assert link_hits and not link_hits[0].get("status"), link_hits

    escaped = str(old).replace("-", "\\x2d")
    units = tmp_path / "units"
    unit = _write(
        units / "app.service",
        f"[Service]\nWorkingDirectory={escaped}\nWorkingDirectory={real}/./old-checkout\n",
    )
    hits = audit.scan_units([units], supplied)
    decoded = [
        hit for hit in hits
        if hit["file"] == str(unit) and hit["line"] == 2 and not hit.get("status")
    ]
    normalized = [
        hit for hit in hits
        if hit["file"] == str(unit) and hit["line"] == 3 and not hit.get("status")
    ]

    assert decoded and "decodes to" in decoded[0]["text"], hits
    assert normalized and "normalizes to" in normalized[0]["text"], hits


def test_a_root_symlink_needle_matches_both_spellings(tmp_path):
    target = tmp_path / "checkout"
    (target / "bin").mkdir(parents=True)
    link = tmp_path / "old-checkout"
    link.symlink_to(target, target_is_directory=True)
    units = tmp_path / "units"
    target_unit = _write(
        units / "target.service", f"[Service]\nWorkingDirectory={target}/bin\n"
    )
    link_unit = _write(
        units / "link.service", f"[Service]\nWorkingDirectory={link}/bin\n"
    )

    hits = audit.scan_units([units], str(link))

    assert any(
        not hit.get("status") and hit.get("file") == str(target_unit) for hit in hits
    ), hits
    assert any(
        not hit.get("status") and hit.get("file") == str(link_unit) for hit in hits
    ), hits


def test_a_double_slash_needle_is_collapsed(tmp_path, capsys):
    assert audit.normalize_needle("//home/flip/oelala") == "/home/flip/oelala"
    assert audit.normalize_needle("////srv//old-checkout//") == "/srv/old-checkout"
    old = tmp_path / "old-checkout"
    old.mkdir()
    units = tmp_path / "units"
    unit = _write(units / "app.service", f"[Service]\nWorkingDirectory={old}/bin\n")
    empty = tmp_path / "empty"
    empty.mkdir()
    double_slash = "//" + str(old).lstrip("/")

    code = audit.main([
        "--path", double_slash, "--units-dir", str(units), "--cron-dir", str(empty),
        "--proc-root", str(empty), "--home", str(empty), "--repos-root", str(empty),
        "--no-crontab", "--json",
    ])
    report = json.loads(capsys.readouterr().out)

    assert code == 1, report
    assert any(
        not hit.get("status") and hit["file"] == str(unit) and hit["line"] == 2
        for hit in report["units"]
    ), report


def test_a_quoted_shell_argument_with_an_escaped_path_is_reported(tmp_path, capsys):
    old = tmp_path / "old-checkout"
    old.mkdir()
    escaped = str(old).replace("old-checkout", "old\\x2dcheckout")
    units = tmp_path / "units"
    shell_unit = _write(
        units / "shell.service",
        f"[Service]\nExecStart=/bin/sh -c 'cd {escaped} && run'\n",
    )
    directive_unit = _write(
        units / "directive.service", f"[Service]\nWorkingDirectory={escaped}\n"
    )
    empty = tmp_path / "empty"
    empty.mkdir()

    code = audit.main([
        "--path", str(old), "--units-dir", str(units), "--cron-dir", str(empty),
        "--proc-root", str(empty), "--home", str(empty), "--repos-root", str(empty),
        "--no-crontab", "--json",
    ])
    report = json.loads(capsys.readouterr().out)

    assert code == 1, report
    shell_hits = [
        hit for hit in report["units"]
        if hit["file"] == str(shell_unit) and hit["line"] == 2 and not hit.get("status")
    ]
    directive_hits = [
        hit for hit in report["units"]
        if hit["file"] == str(directive_unit) and hit["line"] == 2 and not hit.get("status")
    ]
    assert len(shell_hits) == 1 and "decodes to" in shell_hits[0]["text"], report
    assert len(directive_hits) == 1 and "decodes to" in directive_hits[0]["text"], report


def test_surrogate_systemd_escapes_are_kept_raw_and_do_not_crash_unit_scans(tmp_path):
    assert audit._decode_systemd_escapes(r"/opt/\uD800/app") == r"/opt/\uD800/app"
    assert audit._decode_systemd_escapes(r"/opt/\U0000DFFF/app") == r"/opt/\U0000DFFF/app"
    assert audit._decode_systemd_escapes(r"\U0010FFFF") == "\U0010FFFF"
    units = tmp_path / "units"
    _write(
        units / "app.service",
        "[Service]\nWorkingDirectory=/opt/\\uD800/app\nExecStart=/opt/\\U0000DFFF/app\n",
    )

    hits = audit.scan_units([units], NEEDLE)

    assert not any(not hit.get("status") for hit in hits), hits


def test_a_symlinked_hooks_subdirectory_is_reported_not_traversed(tmp_path):
    old = tmp_path / "old-checkout"
    old.mkdir()
    external = tmp_path / "external-hooks"
    inner = external / "inner"
    inner.mkdir(parents=True)
    _write(inner / "marker.sh", f"#!/bin/sh\necho {old}/bin/notify\n")
    repo = _repo_with_commit(tmp_path / "survivor")
    hooks = repo / ".git" / "hooks"
    (hooks / "linked").symlink_to(external, target_is_directory=True)
    empty = tmp_path / "empty"
    empty.mkdir()

    completed = _run_cli(
        "--path", str(old), "--repos-root", str(tmp_path), "--units-dir", str(empty),
        "--cron-dir", str(empty), "--proc-root", str(empty), "--home", str(empty),
        "--no-crontab", "--json",
    )
    report = json.loads(completed.stdout)

    assert completed.returncode == 6, (completed.returncode, report)
    assert report["total"] == 0, report
    assert any(
        "linked directory not traversed" in str(note)
        for note in report.get("notes", [])
    ), report


def test_a_symlinked_configured_hooks_directory_is_reported_not_traversed(tmp_path):
    old = tmp_path / "old-checkout"
    old.mkdir()
    external = tmp_path / "external-hooks"
    external.mkdir()
    _write(external / "post-commit", f"#!/bin/sh\necho {old}/bin/notify\n")
    link = tmp_path / "hooks-link"
    link.symlink_to(external, target_is_directory=True)
    repo = _repo_with_commit(tmp_path / "survivor")
    _git(repo, "config", "core.hooksPath", str(link))
    empty = tmp_path / "empty"
    empty.mkdir()

    completed = _run_cli(
        "--path", str(old), "--repos-root", str(tmp_path), "--units-dir", str(empty),
        "--cron-dir", str(empty), "--proc-root", str(empty), "--home", str(empty),
        "--no-crontab", "--json",
    )
    report = json.loads(completed.stdout)

    assert completed.returncode == 6, (completed.returncode, report)
    assert report["total"] == 0, report
    assert any(
        "linked directory not traversed" in str(note)
        for note in report.get("notes", [])
    ), report


def test_an_unreadable_unit_path_is_reported_unaudited(tmp_path, monkeypatch, capsys):
    old = tmp_path / "old-checkout"
    old.mkdir()
    protected = Path("/home/other/oelala")
    real_lstat = Path.lstat

    def deny(self):
        if self == protected:
            raise PermissionError(13, "Permission denied", str(self))
        return real_lstat(self)

    monkeypatch.setattr(Path, "lstat", deny)
    units = tmp_path / "units"
    unit = _write(
        units / "app.service", f"[Service]\nWorkingDirectory={protected}\n"
    )
    empty = tmp_path / "empty"
    empty.mkdir()

    code = audit.main([
        "--path", str(old), "--units-dir", str(units), "--cron-dir", str(empty),
        "--proc-root", str(empty), "--home", str(empty), "--repos-root", str(empty),
        "--no-crontab", "--json",
    ])
    report = json.loads(capsys.readouterr().out)

    assert code == 6, report
    assert any(
        hit.get("status")
        and hit["file"] == str(unit)
        and "NOT audited" in str(hit.get("text", ""))
        for hit in report["notes"]
    ), report


def test_an_unreadable_link_chain_is_reported_unaudited(tmp_path, monkeypatch):
    link = tmp_path / "service-link"
    link.symlink_to("/home/other/oelala")
    protected = Path("/home/other/oelala")
    real_lstat = Path.lstat

    def deny(self):
        if self == protected:
            raise PermissionError(13, "Permission denied", str(self))
        return real_lstat(self)

    monkeypatch.setattr(Path, "lstat", deny)

    hits = audit._link_hits(link, NEEDLE)

    assert any(
        hit.get("status") and "NOT audited" in str(hit.get("text", ""))
        for hit in hits
    ), hits


def test_an_unreadable_configured_hooks_path_is_reported_unaudited(tmp_path, monkeypatch):
    old = tmp_path / "old-checkout"
    old.mkdir()
    repo = _repo_with_commit(tmp_path / "survivor")
    _git(repo, "config", "core.hooksPath", "/root/hooks")
    protected = Path("/root/hooks")
    real_lstat = Path.lstat

    def deny(self):
        if self == protected:
            raise PermissionError(13, "Permission denied", str(self))
        return real_lstat(self)

    monkeypatch.setattr(Path, "lstat", deny)

    hits = audit.scan_git_config_semantics(repo, str(old))

    assert any(
        hit.get("status") and "NOT audited" in str(hit.get("text", ""))
        for hit in hits
    ), hits


def test_a_quoted_shell_exec_specifier_is_reported_unaudited(tmp_path, capsys):
    old = tmp_path / "old-checkout"
    old.mkdir()
    units = tmp_path / "units"
    unit = _write(
        units / "app.service",
        "[Service]\nExecStart=/bin/sh -c 'cd %h/oelala && exec ./run'\n",
    )
    empty = tmp_path / "empty"
    empty.mkdir()

    code = audit.main([
        "--path", str(old), "--units-dir", str(units), "--cron-dir", str(empty),
        "--proc-root", str(empty), "--home", str(empty), "--repos-root", str(empty),
        "--no-crontab", "--json",
    ])
    report = json.loads(capsys.readouterr().out)

    assert code == 6, report
    assert any(
        hit.get("status")
        and hit["file"] == str(unit)
        and "specifier" in str(hit.get("text", ""))
        for hit in report["notes"]
    ), report


def test_a_specifier_environment_value_is_reported_unaudited(tmp_path, capsys):
    old = tmp_path / "old-checkout"
    old.mkdir()
    units = tmp_path / "units"
    unit = _write(
        units / "app.service", "[Service]\nEnvironment=MEDIA_ROOT=%h/oelala\n"
    )
    empty = tmp_path / "empty"
    empty.mkdir()

    code = audit.main([
        "--path", str(old), "--units-dir", str(units), "--cron-dir", str(empty),
        "--proc-root", str(empty), "--home", str(empty), "--repos-root", str(empty),
        "--no-crontab", "--json",
    ])
    report = json.loads(capsys.readouterr().out)

    assert code == 6, report
    assert any(
        hit.get("status")
        and hit["file"] == str(unit)
        and "specifier" in str(hit.get("text", ""))
        for hit in report["notes"]
    ), report


def test_pid_1_is_part_of_the_ancestor_walk(monkeypatch):
    monkeypatch.setattr(audit.os, "getppid", lambda: 1)
    reads: list[str] = []

    def fake_read_text(self, *args, **kwargs):
        reads.append(str(self))
        if str(self) == "/proc/1/stat":
            return "1 (container-init) S 0 1 1 0 0 0"
        raise AssertionError(f"unexpected read: {self}")

    monkeypatch.setattr(Path, "read_text", fake_read_text)

    assert audit._ancestor_pids() == {1}
    assert reads == ["/proc/1/stat"]


def test_ancestor_stat_tolerates_undecodable_comm(monkeypatch):
    """A non-UTF-8 process name must not abort the import-time ancestor walk."""
    monkeypatch.setattr(audit.os, "getppid", lambda: 1)
    raw = b"1 (bad\xffname) S 0 1 1 0 0 0"

    def fake_read_text(self, *args, **kwargs):
        if str(self) != "/proc/1/stat":
            raise AssertionError(f"unexpected read: {self}")
        return raw.decode("utf-8", errors=kwargs.get("errors", "strict"))

    monkeypatch.setattr(Path, "read_text", fake_read_text)

    assert audit._ancestor_pids() == {1}


def test_structured_directives_handle_the_inverse_symlink_spelling(tmp_path):
    real = tmp_path / "var" / "home"
    old = real / "old-checkout"
    (old / "bin").mkdir(parents=True)
    home = tmp_path / "home"
    home.symlink_to(real, target_is_directory=True)
    units = tmp_path / "units"
    unit = _write(
        units / "app.service",
        f"[Service]\nWorkingDirectory={home}/old-checkout/bin\n",
    )

    hits = audit.scan_units([units], str(old))

    assert any(
        not hit.get("status") and hit["file"] == str(unit) for hit in hits
    ), hits


def test_a_shared_configured_hooks_path_is_scanned_once_across_repositories(
    tmp_path, monkeypatch
):
    old = tmp_path / "old-checkout"
    old.mkdir()
    hooks = tmp_path / "shared-hooks"
    hooks.mkdir()
    marker = _write(hooks / "pre-commit", f"#!/bin/sh\necho {old}/bin/notify\n")
    root = tmp_path / "repos"
    for name in ("one", "two"):
        repo = _repo_with_commit(root / name)
        _git(repo, "config", "core.hooksPath", str(hooks))
    real_scan = audit._scan_directory
    scanned: list[str] = []

    def spy(path, needle):
        scanned.append(str(path))
        return real_scan(path, needle)

    monkeypatch.setattr(audit, "_scan_directory", spy)

    hits = audit.scan_repos(root, str(old))
    marker_hits = [hit for hit in hits if hit.get("file") == str(marker)]

    assert len(marker_hits) == 1, hits
    assert scanned.count(str(hooks)) == 1, scanned


def test_a_shared_global_config_origin_is_reported_once_across_repositories(
    tmp_path, monkeypatch
):
    """A global origin naming the audited tree is one dependency, not one per checkout.

    `git config --list --show-origin` includes system and global config for every repository,
    so the same origin produced the same hit once per checkout. The second repository's own
    local config keeps the literal `file:.git/config` origin of every repo, so the shared
    dedupe must not swallow it.
    """
    old = tmp_path / "old-checkout"
    (old / "hooks").mkdir(parents=True)
    global_config = tmp_path / "global.gitconfig"
    global_config.write_text(f"[core]\n\thooksPath = {old / 'hooks'}\n")
    root = tmp_path / "repos"
    first = _repo_with_commit(root / "one")
    second = _repo_with_commit(root / "two")
    _git(first, "config", "core.excludesFile", str(old / "ignore"))
    _git(second, "config", "core.excludesFile", str(old / "ignore"))

    monkeypatch.setenv("GIT_CONFIG_GLOBAL", str(global_config))

    hits = audit.scan_repos(root, str(old))

    shared = [
        hit
        for hit in hits
        if hit.get("file") == f"file:{global_config}"
        and str(old / "hooks") in str(hit.get("text", ""))
    ]
    local = [
        hit
        for hit in hits
        if hit.get("file") == "file:.git/config"
        and str(old / "ignore") in str(hit.get("text", ""))
    ]
    assert len(shared) == 1, hits
    # Both repositories' own local configs are distinct files, even though Git prints the
    # same literal origin `file:.git/config` for each; the shared dedupe must keep both hits.
    assert len(local) == 2, hits


def test_a_shared_global_config_symlink_origin_is_reported_once_across_repositories(
    tmp_path, monkeypatch
):
    """A global config that is itself a symlink into the tree keeps one hit across repos."""
    old = tmp_path / "old-checkout"
    target = _write(old / "gitconfig", "[core]\n\tquiet = true\n")
    global_link = tmp_path / "global.gitconfig"
    global_link.symlink_to(target)
    root = tmp_path / "repos"
    for name in ("one", "two"):
        _repo_with_commit(root / name)

    monkeypatch.setenv("GIT_CONFIG_GLOBAL", str(global_link))

    hits = audit.scan_repos(root, str(old))
    origin_hits = [hit for hit in hits if hit.get("file") == str(global_link)]

    assert len(origin_hits) == 1, hits
    assert "symlink ->" in origin_hits[0].get("text", ""), origin_hits


def test_a_clean_shared_origin_does_not_suppress_a_later_repositorys_hit(
    tmp_path, monkeypatch
):
    """A clean shared origin records no findings, so a later repository's value is still judged.

    A shared global `core.hooksPath = relative-hooks` resolves against each checkout. The clean
    repository reports nothing for it, so a later repository's hooks directory must still be
    scanned.
    """
    old = tmp_path / "old-checkout"
    old.mkdir()
    global_config = tmp_path / "global.gitconfig"
    global_config.write_text("[core]\n\thooksPath = relative-hooks\n")
    clean = _repo_with_commit(tmp_path / "repos" / "clean")
    (clean / "relative-hooks").mkdir()
    dirty = _repo_with_commit(tmp_path / "repos" / "dirty")
    marker = _write(
        dirty / "relative-hooks" / "pre-commit",
        f"#!/bin/sh\necho {old}/bin/notify\n",
    )

    monkeypatch.setenv("GIT_CONFIG_GLOBAL", str(global_config))
    seen_origins: set[str] = set()

    first = audit.scan_git_config_semantics(clean, str(old), seen_origins=seen_origins)
    second = audit.scan_git_config_semantics(dirty, str(old), seen_origins=seen_origins)

    assert not any(hit.get("file") == str(marker) for hit in first), first
    assert any(hit.get("file") == str(marker) for hit in second), second


def test_a_shared_origin_reports_each_repositories_own_relative_hooks_hit(
    tmp_path, monkeypatch
):
    """Both repositories' hooks under their own relative hook dir are reported.

    A shared global `core.hooksPath = relative-hooks` resolves to a different directory in each
    checkout. Once the first repository's hit is reported, deduping the whole shared origin would
    drop the second repository's hook, letting the gate certify a tree still referenced by it.
    """
    old = tmp_path / "old-checkout"
    old.mkdir()
    global_config = tmp_path / "global.gitconfig"
    global_config.write_text("[core]\n\thooksPath = relative-hooks\n")
    root = tmp_path / "repos"
    markers: list[Path] = []
    repos: list[Path] = []
    for name in ("one", "two"):
        repo = _repo_with_commit(root / name)
        repos.append(repo)
        markers.append(
            _write(
                repo / "relative-hooks" / "pre-commit",
                f"#!/bin/sh\necho {old}/bin/notify\n",
            )
        )

    monkeypatch.setenv("GIT_CONFIG_GLOBAL", str(global_config))
    seen_origins: set[str] = set()

    for repo, marker in zip(repos, markers):
        hits = audit.scan_git_config_semantics(
            repo, str(old), seen_origins=seen_origins
        )
        marker_hits = [hit for hit in hits if hit.get("file") == str(marker)]
        assert len(marker_hits) == 1, (repo, hits)


def test_duplicate_records_from_one_shared_origin_are_reported_once(
    tmp_path, monkeypatch
):
    """One scan that lists the same shared finding twice still reports it once."""
    old = tmp_path / "old-checkout"
    (old / "hooks").mkdir(parents=True)
    global_config = tmp_path / "global.gitconfig"
    global_config.write_text(
        f"[core]\n\thooksPath = {old / 'hooks'}\n\thooksPath = {old / 'hooks'}\n"
    )
    root = tmp_path / "repos"
    _repo_with_commit(root / "one")

    monkeypatch.setenv("GIT_CONFIG_GLOBAL", str(global_config))

    hits = audit.scan_repos(root, str(old))
    shared = [
        hit
        for hit in hits
        if hit.get("file") == f"file:{global_config}"
        and str(old / "hooks") in str(hit.get("text", ""))
    ]

    assert len(shared) == 1, hits


def test_two_identical_references_on_different_lines_are_both_reported(
    tmp_path, monkeypatch
):
    """Dedupe must keep distinct lines of one scanned hook, not collapse them."""
    old = tmp_path / "old-checkout"
    old.mkdir()
    hooks = tmp_path / "shared-hooks"
    hooks.mkdir()
    hook = _write(
        hooks / "pre-commit",
        f"#!/bin/sh\necho {old}/bin/notify\necho {old}/bin/notify\n",
    )
    global_config = tmp_path / "global.gitconfig"
    global_config.write_text(f"[core]\n\thooksPath = {hooks}\n")
    root = tmp_path / "repos"
    _repo_with_commit(root / "one")

    monkeypatch.setenv("GIT_CONFIG_GLOBAL", str(global_config))

    hits = audit.scan_repos(root, str(old))
    lines = sorted(hit.get("line") for hit in hits if hit.get("file") == str(hook))

    assert lines == [2, 3], hits


def test_a_tilde_dotfile_reference_is_reported(tmp_path, capsys):
    home = tmp_path / "home"
    old = home / "oelala"
    (old / ".venv" / "bin").mkdir(parents=True)
    _write(home / ".bashrc", "source ~/oelala/.venv/bin/activate\n")
    empty = tmp_path / "empty"
    empty.mkdir()

    code = audit.main([
        "--path", str(old), "--home", str(home), "--units-dir", str(empty),
        "--cron-dir", str(empty), "--proc-root", str(empty), "--repos-root", str(empty),
        "--no-crontab", "--json",
    ])
    report = json.loads(capsys.readouterr().out)

    assert code == 1, report
    assert any(
        not hit.get("status") and hit["file"] == str(home / ".bashrc")
        for hit in report["dotfiles"]
    ), report


def test_tilde_user_spellings_are_derived_for_home_roots():
    """A shell `~user/...` spelling must be searched when the home root is /home/<user>."""
    assert "~alice/oelala" in audit._expand_needle(
        "/home/alice/oelala", home_root="/home/alice"
    )
    assert "~alice" in audit._expand_needle("/home/alice", home_root="/home/alice")
    assert "~alice/oelala" in audit._expand_needle(
        "/Users/alice/oelala", home_root="/Users/alice"
    )
    assert not any(
        spelling.startswith("~alice")
        for spelling in audit._expand_needle(
            "/tmp/home/alice/oelala", home_root="/tmp/home/alice"
        )
    )


def test_repeated_tuple_needle_matches_use_the_cached_expansion():
    cache = audit._expand_tuple_needle_with_homes
    cache.cache_clear()
    needles = audit._expand_needle(NEEDLE)
    try:
        assert audit._matches(f"WorkingDirectory={NEEDLE}/bin", needles)
        first = cache.cache_info()
        assert first.misses == 1
        assert first.hits == 0

        assert audit._matches(f"ExecStart=-{NEEDLE}/app", needles)
        second = cache.cache_info()
        assert second.misses == 1
        assert second.hits == 1
    finally:
        cache.cache_clear()


def test_tuple_needle_cache_is_keyed_on_the_home_roots(tmp_path, monkeypatch):
    home_alpha = tmp_path / "home-alpha"
    home_beta = tmp_path / "home-beta"
    home_alpha.mkdir()
    home_beta.mkdir()
    needle = (str(home_alpha / "oelala"),)
    cache = audit._expand_tuple_needle_with_homes
    cache.cache_clear()
    monkeypatch.setattr(audit, "_AUDITED_HOME", "")
    try:
        monkeypatch.setenv("HOME", str(home_alpha))
        assert audit._matches("WorkingDirectory=~/oelala/bin", needle)
        first = cache.cache_info()
        assert first.misses == 1
        assert first.hits == 0

        monkeypatch.setenv("HOME", str(home_beta))
        assert not audit._matches("WorkingDirectory=~/oelala/bin", needle)
        second = cache.cache_info()
        assert second.misses == 2
        assert second.hits == 0

        monkeypatch.setenv("HOME", str(home_alpha))
        assert audit._matches("ExecStart=~/oelala/bin/app", needle)
        third = cache.cache_info()
        assert third.misses == 2
        assert third.hits == 1
    finally:
        cache.cache_clear()


def _reference_matches(text, needle):
    """The pre-#351 per-call expansion and regex build, kept as the equivalence oracle."""
    for one in audit._expand_needle(needle):
        escaped = re.escape(one)
        trailing = r"(?![A-Za-z0-9_\-]|\.+[A-Za-z0-9_\-/])"
        if re.search(r"(?<![A-Za-z0-9_.\-])" + escaped + trailing, text):
            return True
        if re.search(r"(?<![A-Za-z0-9_.\-])-" + escaped + trailing, text) is not None:
            return True
    return False


def test_matches_equals_the_per_line_reference_across_needle_shapes(
    tmp_path, monkeypatch
):
    """Cached compiled patterns must not change any match decision.

    Covers single strings, tuples of spellings, `--path` symlink spellings, home-root
    `~`/`$HOME` expansion, escaped slash spellings and regex metacharacters in a path.
    """
    real_home = tmp_path / "real" / "home" / "alice"
    old = real_home / "oelala"
    (old / "bin").mkdir(parents=True)
    home = tmp_path / "home-alias"
    home.symlink_to(real_home, target_is_directory=True)
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setattr(audit, "_AUDITED_HOME", "")

    metachar = "/srv/old[1]+(test).dir"
    shapes = (
        NEEDLE,
        (NEEDLE, "/srv/alias-checkout", "/opt/other"),
        audit._expand_needle(NEEDLE),
        str(home / "oelala"),
        str(old),
        metachar,
    )
    texts = (
        f"WorkingDirectory={NEEDLE}/bin",
        f"ExecStart=-{NEEDLE}/app",
        f"EnvironmentFile=-{NEEDLE}/.env",
        f"see {NEEDLE}.",
        f"see {NEEDLE}...",
        f"literal {NEEDLE}.. directory",
        f"/backup{NEEDLE}",
        f"{NEEDLE}-loop/bin",
        f"{NEEDLE}.bak",
        f"{NEEDLE}..bak",
        f"{NEEDLE}./bin",
        f"x-{NEEDLE}/bin",
        "export PATH=/usr/local/bin:/usr/bin:/bin",
        NEEDLE.replace("/", "\\/") + "/bin",
        f"alias={home / 'oelala'}/bin",
        f"real={old}/bin",
        str(old).replace("/", "\\/") + "/bin",
        "WorkingDirectory=~/oelala/bin",
        "old=$HOME/oelala",
        "old=${HOME}/oelala",
        "WorkingDirectory=/backup/home/alice/oelala",
        f"tool={metachar}/run",
        f"tool={metachar}.bak",
        "no reference at all",
    )
    seen = set()
    for needle in shapes:
        for text in texts:
            expected = _reference_matches(text, needle)
            assert audit._matches(text, needle) is expected, (needle, text)
            seen.add(expected)
    assert seen == {True, False}


def test_matches_equals_the_reference_on_random_boundary_texts():
    rng = random.Random(351)
    needles = (
        NEEDLE,
        (NEEDLE, "/srv/alternate"),
        "/srv/old[1]+(test).dir",
        audit._expand_needle(NEEDLE),
    )
    fragments = (
        NEEDLE,
        "/srv/old",
        "/backup",
        "-",
        ".",
        "..",
        "\\/",
        "\\/srv\\/old-checkout",
        "/",
        "x",
        "_",
        " ",
        "=",
        "a-b",
        "/srv/alternate",
        "/srv/old[1]+(test).dir",
    )
    for _ in range(200):
        text = "".join(rng.choice(fragments) for _ in range(rng.randint(1, 12)))
        for needle in needles:
            assert audit._matches(text, needle) is _reference_matches(text, needle), (
                needle,
                text,
            )


def test_repeated_matches_reuse_compiled_patterns(monkeypatch):
    cache = audit._needle_patterns
    cache.cache_clear()
    escapes = []
    compiles = []
    searches = []
    real_escape = re.escape
    real_compile = re.compile
    real_search = re.search
    monkeypatch.setattr(
        audit.re,
        "escape",
        lambda pattern: escapes.append(pattern) or real_escape(pattern),
    )
    monkeypatch.setattr(
        audit.re,
        "compile",
        lambda pattern, flags=0: (
            compiles.append(pattern) or real_compile(pattern, flags)
        ),
    )
    monkeypatch.setattr(
        audit.re,
        "search",
        lambda pattern, string, flags=0: (
            searches.append(pattern) or real_search(pattern, string, flags)
        ),
    )
    needles = audit._expand_needle(NEEDLE)
    expanded = audit._expand_needle(needles)
    try:
        assert audit._matches(f"WorkingDirectory={NEEDLE}/bin", needles)
        first = cache.cache_info()
        assert first.misses == 1
        assert first.hits == 0
        assert len(compiles) == 2 * len(expanded)
        assert len(escapes) == len(expanded)
        assert searches == []

        compiles.clear()
        escapes.clear()
        assert not audit._matches("export PATH=/usr/bin:/bin", needles)
        assert audit._matches(f"ExecStart=-{NEEDLE}/app", needles)
        second = cache.cache_info()
        assert second.misses == 1
        assert second.hits == 2
        assert compiles == []
        assert escapes == []
        assert searches == []
    finally:
        cache.cache_clear()


def test_compiled_pattern_cache_is_keyed_on_expanded_spellings(tmp_path, monkeypatch):
    home_alpha = tmp_path / "home-alpha"
    home_beta = tmp_path / "home-beta"
    home_alpha.mkdir()
    home_beta.mkdir()
    needle = (str(home_alpha / "oelala"),)
    cache = audit._needle_patterns
    cache.cache_clear()
    monkeypatch.setattr(audit, "_AUDITED_HOME", "")
    try:
        monkeypatch.setenv("HOME", str(home_alpha))
        assert audit._matches("WorkingDirectory=~/oelala/bin", needle)
        first = cache.cache_info()
        assert first.misses == 1

        monkeypatch.setenv("HOME", str(home_beta))
        assert not audit._matches("WorkingDirectory=~/oelala/bin", needle)
        second = cache.cache_info()
        assert second.misses == 2
        assert second.hits == 0

        monkeypatch.setenv("HOME", str(home_alpha))
        assert audit._matches("ExecStart=~/oelala/bin/app", needle)
        third = cache.cache_info()
        assert third.misses == 2
        assert third.hits == 1
    finally:
        cache.cache_clear()


def test_a_tilde_user_crontab_reference_is_reported():
    home = "/home/alice"
    old = home + "/oelala"
    needles = audit._expand_needle(old, home_root=home)
    line = "0 4 * * * ~alice/oelala/run.sh"

    assert audit._matches(line, needles)
    hits = audit.scan_cron([], [line], needles)

    assert any(not hit.get("status") and hit.get("file") == "crontab" for hit in hits), hits


def test_tilde_matches_both_supplied_and_resolved_needle_spellings(
    tmp_path, monkeypatch, capsys
):
    real_home = tmp_path / "var" / "home" / "flip"
    old = real_home / "oelala"
    (old / "bin").mkdir(parents=True)
    home = tmp_path / "home"
    home.symlink_to(real_home, target_is_directory=True)
    monkeypatch.setenv("HOME", str(home))

    assert "~/oelala" in audit._expand_needle(str(home / "oelala"))
    assert "~/oelala" in audit._expand_needle(str(old))

    units = tmp_path / "units"
    unit = _write(
        units / "app.service", "[Service]\nWorkingDirectory=~/oelala/bin\n"
    )
    empty = tmp_path / "empty"
    empty.mkdir()
    code = audit.main([
        "--path", str(old), "--home", str(home), "--units-dir", str(units),
        "--cron-dir", str(empty), "--proc-root", str(empty), "--repos-root", str(empty),
        "--no-crontab", "--json",
    ])
    report = json.loads(capsys.readouterr().out)

    assert code == 1, report
    assert any(
        not hit.get("status") and hit["file"] == str(unit)
        for hit in report["units"]
    ), report


def test_a_tilde_crontab_reference_and_cron_command_paths(tmp_path, monkeypatch):
    home = tmp_path / "home"
    old = home / "oelala"
    old.mkdir(parents=True)
    monkeypatch.setenv("HOME", str(home))
    line = "0 4 * * * ~/oelala/run.sh"

    assert audit._cron_command_paths(line) == ["~/oelala/run.sh"]
    hits = audit.scan_cron([], [line], str(old))

    assert any(
        not hit.get("status") and hit.get("file") == "crontab" for hit in hits
    ), hits


def test_a_tilde_crontab_file_reference_uses_the_audited_home_root(tmp_path, capsys):
    home = tmp_path / "home"
    old = home / "oelala"
    old.mkdir(parents=True)
    cron = tmp_path / "cron"
    job = _write(cron / "job", "0 4 * * * ~/oelala/run.sh\n")
    empty = tmp_path / "empty"
    empty.mkdir()

    code = audit.main([
        "--path", str(old), "--home", str(home), "--cron-dir", str(cron),
        "--units-dir", str(empty), "--proc-root", str(empty), "--repos-root", str(empty),
        "--no-crontab", "--json",
    ])
    report = json.loads(capsys.readouterr().out)

    assert code == 1, report
    assert any(
        not hit.get("status") and hit["file"] == str(job) for hit in report["cron"]
    ), report


def test_a_tilde_git_config_value_is_reported(tmp_path, monkeypatch):
    home = tmp_path / "home"
    old = home / "oelala"
    old.mkdir(parents=True)
    repo = _repo_with_commit(tmp_path / "survivor")
    _git(repo, "config", "core.hooksPath", "~/oelala/hooks")
    monkeypatch.setenv("HOME", str(home))

    config_hits = audit.scan_git_config(repo, str(old))
    semantic_hits = audit.scan_git_config_semantics(repo, str(old))

    assert any(
        not hit.get("status") and "hookspath" in str(hit.get("text", "")).lower()
        for hit in config_hits
    ), config_hits
    assert any(
        not hit.get("status") and "hookspath" in str(hit.get("text", "")).lower()
        for hit in semantic_hits
    ), semantic_hits


def test_a_tilde_git_config_value_uses_the_audited_home_root(tmp_path, capsys):
    real_home = tmp_path / "var" / "home" / "flip"
    old = real_home / "oelala"
    old.mkdir(parents=True)
    home = tmp_path / "home"
    home.symlink_to(real_home, target_is_directory=True)
    repos = tmp_path / "repos"
    repo = _repo_with_commit(repos / "survivor")
    _git(repo, "config", "core.hooksPath", "~/oelala/hooks")
    empty = tmp_path / "empty"
    empty.mkdir()

    code = audit.main([
        "--path", str(old), "--home", str(home), "--repos-root", str(repos),
        "--units-dir", str(empty), "--cron-dir", str(empty), "--proc-root", str(empty),
        "--no-crontab", "--json",
    ])
    report = json.loads(capsys.readouterr().out)

    assert code == 1, report
    assert any(
        not hit.get("status") and "hookspath" in str(hit.get("text", "")).lower()
        for hit in report["repos"]
    ), report


def test_a_tilde_repository_file_reference_searches_git_grep_for_tilde(
    tmp_path, monkeypatch, capsys
):
    home = tmp_path / "home"
    old = home / "oelala"
    old.mkdir(parents=True)
    repos = tmp_path / "repos"
    repo = _repo_with_commit(repos / "survivor")
    _write(repo / "notes.md", "source ~/oelala/.venv/bin/activate\n")
    empty = tmp_path / "empty"
    empty.mkdir()
    real_grep = audit._run_git_grep
    seen: list[list[str]] = []

    def spy(argv, limit, timeout=120.0):
        if "grep" in argv:
            seen.append(argv)
        return real_grep(argv, limit, timeout=timeout)

    monkeypatch.setattr(audit, "_run_git_grep", spy)
    code = audit.main([
        "--path", str(old), "--home", str(home), "--repos-root", str(repos),
        "--units-dir", str(empty), "--cron-dir", str(empty), "--proc-root", str(empty),
        "--no-crontab", "--json",
    ])
    report = json.loads(capsys.readouterr().out)

    assert code == 1, report
    assert any(
        not hit.get("status") and "notes.md" in str(hit.get("file", ""))
        for hit in report["repos"]
    ), report
    assert any("-e" in command and "~/oelala" in command for command in seen), seen


def test_an_unreadable_loose_object_directory_is_reported_not_skipped(tmp_path):
    if os.geteuid() == 0:
        pytest.skip("DAC override makes a 0400 directory searchable")
    old = tmp_path / "old-checkout"
    old.mkdir()
    target = _write(old / "object", "x")
    store = tmp_path / "objects"
    loose = store / "ab"
    loose.mkdir(parents=True)
    hidden = loose / "entry"
    hidden.symlink_to(target)
    readable = store / "cd"
    readable.mkdir()
    readable_link = readable / "link"
    readable_link.symlink_to(target)
    loose.chmod(0o400)

    try:
        hits = audit._scan_object_subtrees(store, str(old))
    finally:
        loose.chmod(0o700)

    assert any(
        hit.get("status")
        and hit["file"] == str(hidden)
        and "NOT audited" in str(hit.get("text", ""))
        for hit in hits
    ), hits
    assert any(
        not hit.get("status") and hit.get("file") == str(readable_link)
        for hit in hits
    ), hits


def test_colon_separated_environment_values_are_inspected(tmp_path):
    old = tmp_path / "old-checkout"
    media = old / "media"
    media.mkdir(parents=True)
    active = tmp_path / "opt" / "active"
    active.parent.mkdir()
    active.symlink_to(media, target_is_directory=True)
    units = tmp_path / "units"
    unit = _write(
        units / "app.service",
        "[Service]\n"
        f"Environment=PATH=/usr/bin:{active}\n"
        f"Environment=MEDIA_ROOT={active}:/usr/bin\n"
        "Environment=FLAGS=one:two\n",
    )
    env_file = _write(
        tmp_path / "etc" / "app.env",
        f"PATH={active}:/usr/bin\nOTHER=one:two\n",
    )
    _write(units / "envy.service", f"[Service]\nEnvironmentFile={env_file}\n")
    line = f"0 4 * * * PATH=/usr/bin:{active} /usr/bin/env"

    hits = audit.scan_units([units], str(old))
    cron_hits = audit.scan_cron([], [line], str(old))

    assert any(
        not hit.get("status") and hit["file"] == str(unit) and hit["line"] == 2
        for hit in hits
    ), hits
    assert any(
        not hit.get("status") and hit["file"] == str(unit) and hit["line"] == 3
        for hit in hits
    ), hits
    assert not any(
        hit["file"] == str(unit) and hit["line"] == 4 for hit in hits
    ), hits
    assert any(
        not hit.get("status") and hit["file"] == str(env_file) and hit["line"] == 1
        for hit in hits
    ), hits
    assert not any(
        hit["file"] == str(env_file) and hit["line"] == 2 for hit in hits
    ), hits
    assert any(
        not hit.get("status") and hit["file"] == "crontab" and hit["line"] == 1
        for hit in cron_hits
    ), cron_hits


def test_cron_expanded_and_normalized_paths_are_matched(tmp_path, monkeypatch):
    old = tmp_path / "srv" / "old"
    old.mkdir(parents=True)
    dotted = f"0 4 * * * {tmp_path}/x/../srv/old/run.sh"
    literal = f"0 4 * * * {old}/run.sh"

    dotted_hits = audit.scan_cron([], [dotted], str(old))
    literal_hits = audit.scan_cron([], [literal], str(old))

    assert any(
        not hit.get("status")
        and hit["file"] == "crontab"
        and "normalizes to" in str(hit.get("text", ""))
        for hit in dotted_hits
    ), dotted_hits
    assert len([
        hit for hit in literal_hits
        if not hit.get("status") and hit["file"] == "crontab" and hit["line"] == 1
    ]) == 1, literal_hits

    real_expanduser = Path.expanduser

    def fake_expanduser(self):
        text = str(self)
        if text.startswith("~bob/"):
            return Path("/home/bob") / text[len("~bob/") :]
        return real_expanduser(self)

    monkeypatch.setattr(Path, "expanduser", fake_expanduser)
    bob_hits = audit.scan_cron([], ["0 4 * * * ~bob/oelala/run.sh"], "/home/bob/oelala")

    assert any(
        not hit.get("status")
        and hit["file"] == "crontab"
        and "expands to" in str(hit.get("text", ""))
        for hit in bob_hits
    ), bob_hits


def test_mount_images_and_load_credential_symlinks_are_reported(tmp_path):
    old = tmp_path / "old-checkout"
    media = old / "media"
    media.mkdir(parents=True)
    active = tmp_path / "opt" / "active"
    active.parent.mkdir()
    active.symlink_to(media, target_is_directory=True)
    units = tmp_path / "units"
    unit = _write(
        units / "app.service",
        "[Service]\n"
        f"MountImages={active}:/mnt/img\n"
        f"ExtensionImages={active}:/mnt/ext\n"
        f"ExtensionDirectories={active}\n"
        f"LoadCredential=cred:{active}\n"
        "LoadCredential=idonly\n",
    )

    hits = audit.scan_units([units], str(old))

    for line in (2, 3, 4, 5):
        assert any(
            not hit.get("status") and hit["file"] == str(unit) and hit["line"] == line
            for hit in hits
        ), (line, hits)
    assert not any(hit["line"] == 6 for hit in hits), hits


def test_a_plain_object_directory_at_the_depth_bound_is_reported(tmp_path):
    old = tmp_path / "old-checkout"
    old.mkdir()
    target = _write(old / "object", "x")
    store = tmp_path / "objects"
    bound = store / "pack" / "x" / "y"
    bound.mkdir(parents=True)
    link = bound / "link"
    link.symlink_to(target)

    hits = audit._scan_object_subtrees(store, str(old))

    assert any(
        hit.get("status")
        and hit["file"] == str(bound)
        and "depth bound" in str(hit.get("text", ""))
        and "NOT audited" in str(hit.get("text", ""))
        for hit in hits
    ), hits
    assert not any(
        not hit.get("status") and hit.get("file") == str(link) for hit in hits
    ), hits


def test_an_unsearchable_explicit_root_does_not_escape_validation(tmp_path, capsys):
    if os.geteuid() == 0:
        pytest.skip("DAC override makes a 0000 directory searchable")
    old = tmp_path / "old-checkout"
    old.mkdir()
    blocked = tmp_path / "blocked"
    blocked.mkdir()
    blocked.chmod(0o000)
    home = blocked / "home"
    empty = tmp_path / "empty"
    empty.mkdir()
    try:
        code = audit.main([
            "--path", str(old), "--home", str(home), "--units-dir", str(empty),
            "--cron-dir", str(empty), "--repos-root", str(empty),
            "--proc-root", str(empty), "--no-crontab", "--json",
        ])
        report = json.loads(capsys.readouterr().out)
    finally:
        blocked.chmod(0o700)

    assert code == 6, report
    assert report["notes"], report


def test_permission_errors_in_tree_and_hook_probes_become_status_notes(
    tmp_path, monkeypatch
):
    old = tmp_path / "old-checkout"
    old.mkdir()
    root = tmp_path / "tree"
    entry = _write(root / "entry.txt", "plain\n")
    repo = _repo_with_commit(tmp_path / "repo")
    hooks = repo / ".git" / "hooks"
    hooks.mkdir(exist_ok=True)
    real_lstat = Path.lstat
    denied = {entry, hooks}

    def fake_lstat(self):
        if self in denied:
            raise PermissionError("denied")
        return real_lstat(self)

    monkeypatch.setattr(Path, "lstat", fake_lstat)

    tree_hits = audit._scan_tree(root, str(old))
    directory_hits = audit._scan_directory(root, str(old))
    hook_hits = audit.scan_git_hooks(repo, str(old))

    for hits, expected in (
        (tree_hits, entry),
        (directory_hits, entry),
        (hook_hits, hooks),
    ):
        assert any(
            hit.get("status")
            and hit.get("file") == str(expected)
            and "NOT audited" in str(hit.get("text", ""))
            for hit in hits
        ), hits


def test_scan_tree_dirname_probe_permission_error_is_reported(tmp_path, monkeypatch):
    old = tmp_path / "old-checkout"
    old.mkdir()
    root = tmp_path / "home"
    child = root / "child"
    child.mkdir(parents=True)
    real_lstat = Path.lstat

    def fake_lstat(self):
        if self == child:
            raise PermissionError("denied")
        return real_lstat(self)

    monkeypatch.setattr(Path, "lstat", fake_lstat)

    hits = audit.scan_tree(root, str(old))

    assert any(
        hit.get("status") and "unreadable directories" in str(hit.get("file", ""))
        for hit in hits
    ), hits


def test_expand_unit_glob_literal_probe_permission_error_is_incomplete(
    tmp_path, monkeypatch
):
    blocked = tmp_path / "blocked"
    blocked.mkdir()
    real_lstat = Path.lstat

    def fake_lstat(self):
        if self == blocked:
            raise PermissionError("denied")
        return real_lstat(self)

    monkeypatch.setattr(Path, "lstat", fake_lstat)

    matches, _intermediates, incomplete = audit._expand_unit_glob(
        f"{blocked}/*", [100]
    )

    assert matches == []
    assert incomplete is True


def test_standalone_crontab_env_lines_are_inspected(tmp_path):
    old = tmp_path / "old-checkout"
    media = old / "media"
    media.mkdir(parents=True)
    active = tmp_path / "opt" / "active"
    active.parent.mkdir()
    active.symlink_to(media, target_is_directory=True)
    forward = f"PATH={active}/bin:/usr/bin"
    reverse = f"PATH=/usr/bin:{active}/bin"
    cron_file = _write(
        tmp_path / "cron" / "jobs",
        f"{forward}\n{reverse}\n# just a comment\nshort line\n",
    )

    assert audit._cron_command_paths(forward) == [f"{active}/bin", "/usr/bin"]
    assert audit._cron_command_paths("short line") == []
    cron_hits = audit.scan_cron([cron_file], [], str(old))
    crontab_hits = audit.scan_cron([], [forward], str(old))

    for line in (1, 2):
        assert any(
            not hit.get("status")
            and hit["file"] == str(cron_file)
            and hit["line"] == line
            for hit in cron_hits
        ), cron_hits
    assert not any(hit["line"] in (3, 4) for hit in cron_hits), cron_hits
    assert any(
        not hit.get("status") and hit["file"] == "crontab" and hit["line"] == 1
        for hit in crontab_hits
    ), crontab_hits


def test_shell_embedded_exec_paths_are_inspected(tmp_path):
    old = tmp_path / "old-checkout"
    media = old / "media"
    media.mkdir(parents=True)
    active = tmp_path / "opt" / "active"
    active.parent.mkdir()
    active.symlink_to(media, target_is_directory=True)
    units = tmp_path / "units"
    unit = _write(
        units / "app.service",
        "[Service]\n"
        f"ExecStart=/bin/sh -c 'cd {active} && ./run'\n"
        f"ExecStart=/bin/bash -c 'cd {tmp_path}/x/../old-checkout && ./run'\n"
        "ExecStart=/bin/sh -c 'cd %h/oelala && ./run'\n",
    )

    hits = audit.scan_units([units], str(old))

    assert any(
        not hit.get("status") and hit["file"] == str(unit) and hit["line"] == 2
        for hit in hits
    ), hits
    assert any(
        not hit.get("status")
        and hit["file"] == str(unit)
        and hit["line"] == 3
        and "normalizes to" in str(hit.get("text", ""))
        for hit in hits
    ), hits
    assert any(
        hit.get("status")
        and hit["file"] == str(unit)
        and hit["line"] == 4
        and "specifier" in str(hit.get("text", ""))
        for hit in hits
    ), hits


def test_editable_install_pointer_files_in_pruned_dirs_are_inspected(tmp_path):
    old = tmp_path / "old-checkout"
    media = old / "media"
    media.mkdir(parents=True)
    active = tmp_path / "opt" / "active"
    active.parent.mkdir()
    active.symlink_to(media, target_is_directory=True)
    home = tmp_path / "home"
    site = home / "venvs" / "gpu" / "lib" / "python3.14" / "site-packages"
    pth = _write(site / "oelala.pth", f"{active}/src\n")
    dist = site / "pkg-1.0.dist-info"
    direct_url = _write(
        dist / "direct_url.json", json.dumps({"url": f"file://{active}"})
    )
    pyvenv = _write(
        home / "venvs" / "gpu" / "pyvenv.cfg",
        f"home = /usr/bin\ncommand = /usr/bin/python3 -m venv {active}\n",
    )
    local_pth = _write(
        home / ".local" / "lib" / "python3.14" / "site-packages" / "local.pth",
        f"{active}/src\n",
    )

    hits = audit.scan_tree(home, str(old))

    for pointer in (pth, direct_url, pyvenv, local_pth):
        assert any(
            not hit.get("status") and hit["file"] == str(pointer)
            for hit in hits
        ), (pointer, hits)

    linked_home = tmp_path / "linked-home"
    (linked_home / "venvs").mkdir(parents=True)
    linked = linked_home / "venvs" / "gpu"
    linked.symlink_to(media, target_is_directory=True)
    linked_hits = audit.scan_tree(linked_home, str(old))
    assert any(
        not hit.get("status") and hit["file"] == str(linked)
        for hit in linked_hits
    ), linked_hits


def test_deeply_nested_direct_url_json_is_not_a_recursion_error(monkeypatch):
    """A deeply nested direct_url.json is malformed metadata, not a RecursionError."""
    deeply_nested = "[" * 2000 + "]" * 2000

    values, error = audit._direct_url_path_values(deeply_nested)

    # Which marker wins depends on the interpreter: some CPython builds trip the C
    # recursion guard inside json.loads(), while others parse the document and the
    # iterative walk then crosses MAX_DIRECT_URL_DEPTH. Either way the payload is
    # reported as malformed metadata and no RecursionError escapes.
    assert values == []
    assert error in {"RecursionError", "nesting depth exceeded"}, error

    def raise_recursion_error(*_args, **_kwargs):
        raise RecursionError("maximum recursion depth exceeded")

    monkeypatch.setattr(audit.json, "loads", raise_recursion_error)
    assert audit._direct_url_path_values("{}") == ([], "RecursionError")


def test_direct_url_iterative_walk_reports_depth_marker_without_recursing(monkeypatch):
    """A parser-accepted document past MAX_DIRECT_URL_DEPTH reports the depth marker."""
    nested: list = []
    current = nested
    for _ in range(audit.MAX_DIRECT_URL_DEPTH + 2):
        child: list = []
        current.append(child)
        current = child

    monkeypatch.setattr(audit.json, "loads", lambda _text: nested)
    assert audit._direct_url_path_values("{}") == ([], "nesting depth exceeded")


def test_malformed_direct_url_json_parse_errors_are_not_swallowed():
    """Malformed direct_url.json payloads report a marker instead of reading clean."""
    assert audit._direct_url_path_values('{"url": "file:///srv/old%20tree') == (
        [],
        "ValueError",
    )
    assert audit._direct_url_path_values(None) == ([], "TypeError")


def test_a_deeply_nested_direct_url_json_is_reported_unaudited(tmp_path):
    """The CLI must exit 6 with a JSON note, not a RecursionError traceback, on deep JSON."""
    old = tmp_path / "old-checkout"
    old.mkdir()
    repo = _repo_with_commit(tmp_path / "repos" / "project")
    deep = _write(repo / "direct_url.json", "[" * 2000 + "]" * 2000)
    _git(repo, "add", "direct_url.json")
    _git(repo, "commit", "-qm", "deep direct_url")
    empty = tmp_path / "empty"
    empty.mkdir()

    completed = _run_cli(
        "--path",
        str(old),
        "--units-dir",
        str(empty),
        "--cron-dir",
        str(empty),
        "--proc-root",
        str(empty),
        "--no-crontab",
        "--repos-root",
        str(tmp_path / "repos"),
        "--home",
        str(empty),
        "--json",
    )

    assert completed.returncode == 6, (
        completed.returncode,
        completed.stderr[-300:],
        completed.stdout[-300:],
    )
    assert "Traceback" not in completed.stderr
    report = json.loads(completed.stdout)
    assert any(
        hit.get("status")
        and hit["file"] == str(deep)
        and "NOT audited" in hit.get("text", "")
        for hit in report["notes"]
    ), report["notes"]


def test_malformed_percent_encoded_direct_url_json_in_pruned_venv_is_not_audited(
    tmp_path,
):
    """A malformed pointer hiding a percent-encoded path must exit 6, not read clean."""
    old = tmp_path / "old tree" / "checkout"
    old.mkdir(parents=True)
    home = tmp_path / "home"
    site = home / "venvs" / "gpu" / "lib" / "python3.14" / "site-packages"
    direct_url = _write(
        site / "pkg-1.0.dist-info" / "direct_url.json",
        '{"url": "file://' + str(old).replace(" ", "%20") + '"',
    )
    empty = tmp_path / "empty"
    empty.mkdir()

    completed = _run_cli(
        "--path",
        str(old),
        "--units-dir",
        str(empty),
        "--cron-dir",
        str(empty),
        "--proc-root",
        str(empty),
        "--no-crontab",
        "--repos-root",
        str(empty),
        "--home",
        str(home),
        "--json",
    )

    assert completed.returncode == 6, (
        completed.returncode,
        completed.stderr[-300:],
        completed.stdout[-300:],
    )
    assert "Traceback" not in completed.stderr
    report = json.loads(completed.stdout)
    assert any(
        hit.get("status")
        and hit["file"] == str(direct_url)
        and "direct_url.json could not be parsed" in hit.get("text", "")
        and "ValueError" in hit.get("text", "")
        and "NOT audited" in hit.get("text", "")
        for hit in report["notes"]
    ), report["notes"]


def test_line_containing_returns_zero_when_the_value_is_in_no_line():
    """A decoded value absent from every raw line is unknown (0), never line 1 (#357)."""
    lines = ["{", f'  "url": "file://{NEEDLE.replace("-", "%2D")}"', "}"]
    assert audit._line_containing(lines, NEEDLE) == 0
    assert audit._line_containing([], NEEDLE) == 0


def test_line_containing_returns_the_line_holding_the_value():
    lines = ["{", f'  "url": "file://{NEEDLE}"', "}"]
    assert audit._line_containing(lines, NEEDLE) == 2


def test_percent_encoded_direct_url_hit_reports_an_unknown_line(tmp_path):
    """The percent-encoded URL decodes to the needle but is not printed on any line (#357)."""
    direct_url = _write(
        tmp_path / "direct_url.json",
        json.dumps(
            {"url": f"file://{NEEDLE.replace('-', '%2D')}"}, indent=2
        )
        + "\n",
    )
    assert audit._direct_url_path_values(direct_url.read_text()) == ([NEEDLE], "")

    hits = audit._scan_pointer_file(direct_url, NEEDLE)

    assert hits, "the decoded path still matches the needle"
    hit = hits[0]
    assert not hit.get("status"), hit
    assert hit["file"] == str(direct_url)
    assert hit["line"] == 0, hit
    assert "%2D" in hit["text"], hit
    assert hit["text"].endswith(f" — {NEEDLE}"), hit


def test_direct_url_hit_keeps_the_line_holding_the_value(tmp_path):
    """A literal URL still reports the line it is printed on (not an unknown line)."""
    direct_url = _write(
        tmp_path / "direct_url.json",
        json.dumps({"url": f"file://{NEEDLE}"}, indent=2) + "\n",
    )

    hits = audit._scan_pointer_file(direct_url, NEEDLE)

    assert hits, hits
    assert any(not hit.get("status") and hit["line"] == 2 for hit in hits), hits
    assert all(hit["line"] != 0 for hit in hits), hits


def test_cli_percent_encoded_direct_url_reports_unknown_line_in_text_and_json(tmp_path):
    """Both CLI formats show line 0 for an unknown line, never the line-1 fallback (#357)."""
    old = tmp_path / "old tree" / "old-checkout"
    old.mkdir(parents=True)
    home = tmp_path / "home"
    site = home / "venvs" / "gpu" / "lib" / "python3.14" / "site-packages"
    encoded = str(old).replace(" ", "%20").replace("-", "%2D")
    direct_url = _write(
        site / "pkg-1.0.dist-info" / "direct_url.json",
        json.dumps({"url": f"file://{encoded}"}, indent=2) + "\n",
    )
    empty = tmp_path / "empty"
    empty.mkdir()
    common = (
        "--path",
        str(old),
        "--units-dir",
        str(empty),
        "--cron-dir",
        str(empty),
        "--proc-root",
        str(empty),
        "--no-crontab",
        "--repos-root",
        str(empty),
        "--home",
        str(home),
    )

    completed = _run_cli(*common, "--json")
    assert completed.returncode == 1, (
        completed.returncode,
        completed.stderr[-300:],
        completed.stdout[-300:],
    )
    report = json.loads(completed.stdout)
    hits = [hit for hit in report["dotfiles"] if hit.get("file") == str(direct_url)]
    assert hits, report["dotfiles"]
    assert [hit["line"] for hit in hits] == [0], hits

    text = _run_cli(*common)
    assert text.returncode == 1, (
        text.returncode,
        text.stderr[-300:],
        text.stdout[-300:],
    )
    assert f"{direct_url}:0" in text.stdout, text.stdout
    assert f"{direct_url}:1" not in text.stdout, text.stdout


def test_local_user_scripts_and_desktop_entries_are_content_scanned(tmp_path):
    """`~/.local/bin` scripts and `~/.local/share/applications` entries name live paths."""
    old = tmp_path / "old-checkout"
    old.mkdir()
    home = tmp_path / "home"
    script = _write(
        home / ".local" / "bin" / "start", f"#!/bin/sh\nexec {old}/bin/app\n"
    )
    desktop = _write(
        home / ".local" / "share" / "applications" / "app.desktop",
        f"[Desktop Entry]\nExec={old}/bin/app\n",
    )
    _write(
        home / ".local" / "lib" / "python3.14" / "site-packages" / "pkg" / "data.txt",
        f"{old}/data\n",
    )

    hits = audit.scan_tree(home, str(old))

    assert any(
        not hit.get("status") and hit["file"] == str(script) and hit["line"] == 2
        for hit in hits
    ), hits
    assert any(
        not hit.get("status") and hit["file"] == str(desktop) and hit["line"] == 2
        for hit in hits
    ), hits
    assert not any(
        str(hit.get("file", "")).endswith("site-packages/pkg/data.txt") for hit in hits
    ), hits


def test_a_symlinked_local_script_target_is_content_scanned(tmp_path):
    """`~/.local/bin/deploy -> /opt/tools/deploy.sh` must content-scan the target script."""
    old = tmp_path / "old-checkout"
    old.mkdir()
    target = _write(
        tmp_path / "opt" / "tools" / "deploy.sh",
        f"#!/bin/sh\nexec {old}/bin/app\n",
    )
    home = tmp_path / "home"
    link = home / ".local" / "bin" / "deploy"
    link.parent.mkdir(parents=True)
    link.symlink_to(target)

    hits = audit.scan_tree(home, str(old))

    assert any(
        not hit.get("status") and hit["file"] == str(link) and hit["line"] == 2
        for hit in hits
    ), hits


def test_broken_and_nonregular_local_links_do_not_crash(tmp_path):
    """Broken links, FIFOs and FIFO links in `.local/bin` are skipped without hanging."""
    old = tmp_path / "old-checkout"
    old.mkdir()
    home = tmp_path / "home"
    bin_dir = home / ".local" / "bin"
    bin_dir.mkdir(parents=True)
    (bin_dir / "broken").symlink_to(tmp_path / "missing-target")
    os.mkfifo(bin_dir / "fifo")
    (bin_dir / "fifo-link").symlink_to(bin_dir / "fifo")
    (bin_dir / "dir-link").symlink_to(tmp_path, target_is_directory=True)

    hits = audit.scan_tree(home, str(old))

    assert not any(
        not hit.get("status") and not hit.get("policy") for hit in hits
    ), hits


def test_a_linked_directory_in_local_bin_is_reported_unaudited(tmp_path):
    """`~/.local/bin/tools -> /opt/tools` is reported NOT audited, never silently clean."""
    old = tmp_path / "old-checkout"
    old.mkdir()
    _write(
        tmp_path / "opt" / "tools" / "deploy.sh",
        f"#!/bin/sh\nexec {old}/bin/app\n",
    )
    home = tmp_path / "home"
    bin_dir = home / ".local" / "bin"
    bin_dir.mkdir(parents=True)
    linked = bin_dir / "tools"
    linked.symlink_to(tmp_path / "opt" / "tools", target_is_directory=True)
    loop = bin_dir / "loop"
    loop.symlink_to(bin_dir, target_is_directory=True)

    hits = audit.scan_tree(home, str(old))

    for path in (linked, loop):
        assert any(
            hit.get("status")
            and hit["file"] == str(path)
            and "NOT audited" in str(hit.get("text", ""))
            for hit in hits
        ), (path, hits)


def test_repo_venv_pointer_files_are_inspected(tmp_path):
    old = tmp_path / "old-checkout"
    media = old / "media"
    media.mkdir(parents=True)
    active = tmp_path / "opt" / "active"
    active.parent.mkdir()
    active.symlink_to(media, target_is_directory=True)
    repos = tmp_path / "repos"
    repo = _repo_with_commit(repos / "consumer")
    pth = repo / ".venv" / "lib" / "site-packages" / "editable.pth"
    _write(pth, f"{active}/src\n")
    _git(repo, "add", "-f", str(pth.relative_to(repo)))

    hits = audit.scan_repos(repos, str(old))

    assert any(
        not hit.get("status") and hit["file"] == str(pth) for hit in hits
    ), hits


def test_unreadable_pruned_pointer_coverage_is_reported(tmp_path):
    if os.geteuid() == 0:
        pytest.skip("DAC override makes a 0000 directory searchable")
    old = tmp_path / "old-checkout"
    old.mkdir()
    home = tmp_path / "home"
    venv = home / ".venv"
    venv.mkdir(parents=True)
    venv.chmod(0o000)
    try:
        hits = audit.scan_tree(home, str(old))
    finally:
        venv.chmod(0o700)

    assert any(
        hit.get("status") and "pointer" in str(hit.get("text", "")).lower()
        for hit in hits
    ), hits


def test_default_cron_roots_include_other_users_spools():
    assert "/var/spool/cron/crontabs" in audit.DEFAULT_CRON_ROOTS
    assert "/var/spool/cron" in audit.DEFAULT_CRON_ROOTS


def test_a_per_user_cron_spool_file_is_scanned(tmp_path):
    old = tmp_path / "old-checkout"
    media = old / "media"
    media.mkdir(parents=True)
    active = tmp_path / "opt" / "active"
    active.parent.mkdir()
    active.symlink_to(media, target_is_directory=True)
    spool = tmp_path / "spool" / "cron" / "crontabs"
    job = _write(spool / "bob", f"0 4 * * * cd {active} && run\n")

    hits = audit.scan_cron([str(spool)], [], str(old))

    assert any(
        not hit.get("status") and hit["file"] == str(job) for hit in hits
    ), hits


def _fake_passwd_home(monkeypatch, home, user):
    """Make ``_safe_expanduser("~user")`` return ``home`` like a passwd lookup would."""
    real_safe_expanduser = audit._safe_expanduser

    def fake_expanduser(value):
        if str(value) == "~" + user:
            return home, None
        return real_safe_expanduser(value)

    monkeypatch.setattr(audit, "_safe_expanduser", fake_expanduser)


def test_a_per_user_cron_spool_resolves_tilde_against_the_owner_home(
    tmp_path, monkeypatch
):
    """`~` in www-data's spool is www-data's home, not the auditor's `$HOME`."""
    home = tmp_path / "var" / "www"
    old = home / "oelala"
    old.mkdir(parents=True)
    monkeypatch.setenv("HOME", str(tmp_path / "proc-home"))
    _fake_passwd_home(monkeypatch, home, "www-data")
    spool = tmp_path / "spool" / "cron" / "crontabs"
    job = _write(spool / "www-data", "0 4 * * * ~/oelala/run.sh\n")

    hits = audit.scan_cron([str(spool)], [], str(old))

    assert any(
        not hit.get("status") and hit["file"] == str(job) and hit["line"] == 1
        for hit in hits
    ), hits


def test_a_system_crontab_username_resolves_tilde_against_that_users_home(
    tmp_path, monkeypatch
):
    """`0 4 * * * www-data ~/oelala/run.sh` uses www-data's passwd home."""
    home = tmp_path / "var" / "www"
    old = home / "oelala"
    old.mkdir(parents=True)
    monkeypatch.setenv("HOME", str(tmp_path / "proc-home"))
    _fake_passwd_home(monkeypatch, home, "www-data")
    cron_d = tmp_path / "etc" / "cron.d"
    job = _write(cron_d / "app", "0 4 * * * www-data ~/oelala/run.sh\n")

    hits = audit.scan_cron([str(cron_d)], [], str(old))

    assert any(
        not hit.get("status") and hit["file"] == str(job) and hit["line"] == 1
        for hit in hits
    ), hits


def test_an_unresolvable_cron_owner_home_is_reported_unaudited(
    tmp_path, monkeypatch
):
    """A known spool owner without a passwd home must not resolve `~` against the auditor's."""
    old = tmp_path / "old-checkout"
    old.mkdir()
    monkeypatch.setenv("HOME", str(tmp_path / "proc-home"))
    spool = tmp_path / "spool" / "cron" / "crontabs"
    job = _write(spool / "ghost", "0 4 * * * ~/oelala/run.sh\n")

    hits = audit.scan_cron([str(spool)], [], str(old))

    assert any(
        hit.get("status")
        and hit["file"] == str(job)
        and "NOT audited" in str(hit.get("text", ""))
        for hit in hits
    ), hits


def test_tilde_user_home_uses_the_passwd_database(tmp_path, monkeypatch):
    """`~www-data/...` resolves via passwd, not only synthetic `/home/<user>` paths."""
    home = tmp_path / "var" / "www"
    old = home / "oelala"
    old.mkdir(parents=True)
    monkeypatch.setenv("HOME", str(tmp_path / "proc-home"))
    _fake_passwd_home(monkeypatch, home, "www-data")

    resolved = audit._resolve_tilde_path("~www-data/oelala/run.sh", ())

    assert str(old / "run.sh") in resolved, resolved
    hits = audit.scan_cron([], ["0 4 * * * ~www-data/oelala/run.sh"], str(old))
    assert any(
        not hit.get("status") and hit["file"] == "crontab" for hit in hits
    ), hits


def test_an_unreadable_cron_spool_root_is_incomplete(tmp_path, capsys):
    if os.geteuid() == 0:
        pytest.skip("DAC override makes a 0000 directory searchable")
    old = tmp_path / "old-checkout"
    old.mkdir()
    spool = tmp_path / "spool" / "cron" / "crontabs"
    spool.mkdir(parents=True)
    spool.chmod(0o000)
    empty = tmp_path / "empty"
    empty.mkdir()
    try:
        code = audit.main([
            "--path", str(old), "--units-dir", str(empty), "--cron-dir", str(spool),
            "--proc-root", str(empty), "--home", str(empty), "--repos-root", str(empty),
            "--no-crontab", "--json",
        ])
        payload = json.loads(capsys.readouterr().out)
    finally:
        spool.chmod(0o700)

    assert code == 6, payload
    assert payload["notes"], payload


def test_a_typo_tilde_path_is_a_usage_error(tmp_path):
    result = _run_cli(
        "--path", "~flpi/oelala", "--no-crontab", "--json"
    )

    assert result.returncode == 2, result.stdout + result.stderr
    assert "Traceback" not in result.stderr
    assert "could not be expanded" in result.stderr


def test_a_typo_tilde_home_is_an_incomplete_audit_not_a_traceback(
    tmp_path, capsys
):
    old = tmp_path / "old-checkout"
    old.mkdir()
    empty = tmp_path / "empty"
    empty.mkdir()

    code = audit.main([
        "--path", str(old), "--units-dir", str(empty), "--cron-dir", str(empty),
        "--proc-root", str(empty), "--home", "~flpi", "--repos-root", str(empty),
        "--no-crontab", "--json",
    ])
    payload = json.loads(capsys.readouterr().out)

    assert code == 6, payload
    assert any("flpi" in note.get("text", "") for note in payload["notes"]), payload


def test_typo_tilde_roots_are_guarded_in_normalisation_and_scanners():
    with pytest.raises(ValueError):
        audit.normalize_needle("~flpi/oelala")
    unit_hits = audit.scan_units(["~flpi"], NEEDLE)
    cron_hits = audit.scan_cron(["~flpi"], [], NEEDLE)
    assert any(hit.get("status") for hit in unit_hits), unit_hits
    assert any(hit.get("status") for hit in cron_hits), cron_hits


def test_home_variable_spellings_cover_bare_and_rest():
    """`$HOME` and `${HOME}` spellings are searched for literal scans and git grep."""
    values = audit._expand_needle("/home/alice/oelala", home_root="/home/alice")
    assert "$HOME/oelala" in values
    assert "${HOME}/oelala" in values

    bare = audit._expand_needle("/home/alice", home_root="/home/alice")
    assert "$HOME" in bare
    assert "${HOME}" in bare


def test_a_home_variable_dotfile_reference_is_reported(tmp_path, capsys):
    home = tmp_path / "home"
    old = home / "oelala"
    old.mkdir(parents=True)
    dotfile = _write(home / ".bashrc", "source $HOME/oelala/.venv/bin/activate\n")
    empty = tmp_path / "empty"
    empty.mkdir()

    code = audit.main([
        "--path", str(old), "--home", str(home), "--units-dir", str(empty),
        "--cron-dir", str(empty), "--proc-root", str(empty), "--repos-root", str(empty),
        "--no-crontab", "--json",
    ])
    report = json.loads(capsys.readouterr().out)

    assert code == 1, report
    assert any(
        not hit.get("status") and hit["file"] == str(dotfile)
        for hit in report["dotfiles"]
    ), report


def test_a_home_variable_crontab_reference_and_link_resolution(tmp_path, capsys):
    home = tmp_path / "home"
    old = tmp_path / "old-checkout"
    old.mkdir()
    home.mkdir()
    active = home / "active"
    active.symlink_to(old, target_is_directory=True)
    cron = tmp_path / "cron"
    job = _write(cron / "job", "0 4 * * * $HOME/active/run.sh\n")
    empty = tmp_path / "empty"
    empty.mkdir()

    assert audit._cron_command_paths("0 4 * * * $HOME/active/run.sh") == [
        "$HOME/active/run.sh"
    ]
    assert audit._cron_command_paths("PATH=$HOME/oelala/bin:/usr/bin") == [
        "$HOME/oelala/bin",
        "/usr/bin",
    ]
    code = audit.main([
        "--path", str(old), "--home", str(home), "--cron-dir", str(cron),
        "--units-dir", str(empty), "--proc-root", str(empty), "--repos-root", str(empty),
        "--no-crontab", "--json",
    ])
    report = json.loads(capsys.readouterr().out)

    assert code == 1, report
    assert any(
        not hit.get("status") and hit["file"] == str(job)
        for hit in report["cron"]
    ), report


def test_home_variable_quoted_exec_is_inspected(tmp_path, capsys):
    home = tmp_path / "home"
    old = home / "old-checkout"
    old.mkdir(parents=True)
    (home / "active").symlink_to(old, target_is_directory=True)
    units = tmp_path / "units"
    literal_unit = _write(
        units / "literal.service",
        "[Service]\nExecStart=/bin/sh -c 'cd $HOME/old-checkout && ./run'\n",
    )
    linked_unit = _write(
        units / "linked.service",
        "[Service]\nExecStart=/bin/sh -c 'cd $HOME/active && ./run'\n",
    )
    empty = tmp_path / "empty"
    empty.mkdir()

    assert audit._shell_embedded_paths("cd $HOME/active && ./run") == [
        "$HOME/active"
    ]
    assert ("ExecStart", "$HOME/active") in audit._unit_path_values(
        "ExecStart=/bin/sh -c 'cd $HOME/active && ./run'"
    )
    code = audit.main([
        "--path", str(old), "--home", str(home), "--units-dir", str(units),
        "--cron-dir", str(empty), "--proc-root", str(empty), "--repos-root", str(empty),
        "--no-crontab", "--json",
    ])
    report = json.loads(capsys.readouterr().out)

    assert code == 1, report
    assert {
        hit["file"]
        for hit in report["units"]
        if not hit.get("status")
    } >= {str(literal_unit), str(linked_unit)}, report


def test_git_grep_searches_home_variable_spellings(tmp_path, monkeypatch):
    home = tmp_path / "home"
    old = home / "oelala"
    old.mkdir(parents=True)
    monkeypatch.setenv("HOME", str(home))
    repos = tmp_path / "repos"
    repo = repos / "survivor"
    repo.mkdir(parents=True)
    subprocess.run(["git", "init", "-q", str(repo)], check=True)
    _write(repo / "notes.md", "source $HOME/oelala/app.conf\n")
    subprocess.run(["git", "-C", str(repo), "add", "."], check=True)
    seen: list[list[str]] = []
    real_grep = audit._run_git_grep

    def spy(argv, limit, timeout=120.0):
        if "grep" in argv:
            seen.append(argv)
        return real_grep(argv, limit, timeout)

    monkeypatch.setattr(audit, "_run_git_grep", spy)
    hits = audit.scan_repos(repos, audit._expand_needle(str(old)))

    arguments = [argument for command in seen for argument in command]
    assert "$HOME/oelala" in arguments, arguments
    assert "${HOME}/oelala" in arguments, arguments
    assert any(
        not hit.get("status") and hit.get("file", "").endswith("notes.md")
        for hit in hits
    ), hits


def test_nul_escapes_keep_escape_text_and_units_report_status(tmp_path, capsys):
    for escape in ("\\x00", "\\0", "\\^@", "\\u0000"):
        decoded = audit._decode_systemd_escapes("/opt/active" + escape + "x")
        assert "\x00" not in decoded
        assert escape in decoded
        assert audit._contains_nul_escape(decoded)
    units = tmp_path / "units"
    unit = _write(units / "app.service", "[Service]\nWorkingDirectory=/opt/active\\x00x\n")
    hits = audit.scan_units([units], NEEDLE)
    assert any(
        hit.get("status") and "NUL escape" in hit.get("text", "")
        for hit in hits
    ), hits

    literal_probe = audit._link_hits(Path("/opt/active\x00x"), NEEDLE)
    assert any(
        hit.get("status") and "ValueError" in hit.get("text", "")
        for hit in literal_probe
    ), literal_probe
    empty = tmp_path / "empty"
    empty.mkdir()
    code = audit.main([
        "--path", str(tmp_path / "nothing-here"), "--units-dir", str(units),
        "--cron-dir", str(empty), "--proc-root", str(empty), "--repos-root", str(empty),
        "--no-crontab", "--json",
    ])
    report = json.loads(capsys.readouterr().out)

    assert code == 6, report
    assert any(
        hit.get("status") and hit["file"] == str(unit)
        for hit in report["notes"]
    ), report


def test_pointer_budget_counts_pointer_entries_not_plain_files(tmp_path, monkeypatch):
    home = tmp_path / "home"
    old = home / "oelala"
    old.mkdir(parents=True)
    site_packages = home / "venvs" / "gpu" / "site-packages"
    site_packages.mkdir(parents=True)
    for index in range(30):
        _write(site_packages / f"module_{index}.py", "pass\n")
    _write(site_packages / "editable.pth", "/some/other/checkout\n")
    monkeypatch.setattr(audit, "MAX_POINTER_ENTRIES", 5)

    hits = audit._scan_pointer_tree(home / "venvs", str(old))

    assert not any(
        hit.get("status") and "pointer entries" in hit.get("text", "")
        for hit in hits
    ), hits


def test_pointer_budget_overflow_still_reports_not_audited(tmp_path, monkeypatch):
    home = tmp_path / "home"
    old = home / "oelala"
    old.mkdir(parents=True)
    site_packages = home / "venvs" / "gpu" / "site-packages"
    site_packages.mkdir(parents=True)
    for index in range(5):
        _write(site_packages / f"package_{index}.pth", "/some/other/checkout\n")
    monkeypatch.setattr(audit, "MAX_POINTER_ENTRIES", 2)

    hits = audit._scan_pointer_tree(home / "venvs", str(old))

    assert any(
        hit.get("status") and "pointer entries" in hit.get("text", "")
        for hit in hits
    ), hits


def test_tilde_cron_uses_audited_home_when_process_home_is_root(
    tmp_path, monkeypatch, capsys
):
    monkeypatch.setenv("HOME", "/root")
    home = tmp_path / "home"
    old = home / "oelala"
    old.mkdir(parents=True)
    (home / "active").symlink_to(old, target_is_directory=True)
    cron = tmp_path / "cron"
    job = _write(cron / "job", "0 4 * * * ~/active/run.sh\n")
    empty = tmp_path / "empty"
    empty.mkdir()

    code = audit.main([
        "--path", str(old), "--home", str(home), "--cron-dir", str(cron),
        "--units-dir", str(empty), "--proc-root", str(empty), "--repos-root", str(empty),
        "--no-crontab", "--json",
    ])
    report = json.loads(capsys.readouterr().out)

    assert code == 1, report
    assert any(
        not hit.get("status") and hit["file"] == str(job)
        for hit in report["cron"]
    ), report


def test_tilde_pointer_uses_audited_home_when_process_home_is_root(
    tmp_path, monkeypatch, capsys
):
    monkeypatch.setenv("HOME", "/root")
    home = tmp_path / "home"
    old = home / "oelala"
    old.mkdir(parents=True)
    (home / "active").symlink_to(old, target_is_directory=True)
    site = home / "venvs" / "gpu" / "lib" / "python3.14" / "site-packages"
    pth = _write(site / "oelala.pth", "~/active/src\n")
    empty = tmp_path / "empty"
    empty.mkdir()

    code = audit.main([
        "--path", str(old), "--home", str(home), "--units-dir", str(empty),
        "--cron-dir", str(empty), "--proc-root", str(empty), "--repos-root", str(empty),
        "--no-crontab", "--json",
    ])
    report = json.loads(capsys.readouterr().out)

    assert code == 1, report
    assert any(
        not hit.get("status") and hit["file"] == str(pth)
        for hit in report["dotfiles"]
    ), report


def test_tilde_git_config_and_include_use_audited_home_when_process_home_is_root(
    tmp_path, monkeypatch
):
    monkeypatch.setenv("HOME", "/root")
    home = tmp_path / "home"
    old = home / "oelala"
    old.mkdir(parents=True)
    (home / "active").symlink_to(old, target_is_directory=True)
    extra = _write(old / "extra.cfg", "[core]\n\tquiet = true\n")
    repo = _repo_with_commit(tmp_path / "survivor")
    _git(repo, "config", "core.hooksPath", "~/active/hooks")
    include_repo = _repo_with_commit(tmp_path / "include-survivor")
    _git(include_repo, "config", "include.path", "~/active/extra.cfg")
    monkeypatch.setattr(audit, "_AUDITED_HOME", str(home))

    config_hits = audit.scan_git_config(repo, str(old))
    include_hits = audit.scan_git_config(include_repo, str(old))
    semantic_hits = audit.scan_git_config_semantics(repo, str(old))

    assert any(
        not hit.get("status")
        and "hookspath" in str(hit.get("text", "")).lower()
        for hit in config_hits
    ), config_hits
    assert any(
        not hit.get("status")
        and "include" in str(hit.get("text", "")).lower()
        and str(extra) in str(hit.get("text", ""))
        for hit in include_hits
    ), include_hits
    assert any(
        not hit.get("status")
        and "hookspath" in str(hit.get("text", "")).lower()
        for hit in semantic_hits
    ), semantic_hits


@pytest.mark.parametrize("spelling", ["$HOME/", "~/"])
def test_home_shorthand_exec_script_is_content_scanned(tmp_path, monkeypatch, spelling):
    """A $HOME/~/Exec script outside --home still names the tree in its content."""
    monkeypatch.setenv("HOME", str(tmp_path / "proc-home"))
    home = tmp_path / "home"
    old = home / "oelala"
    old.mkdir(parents=True)
    script = _write(
        tmp_path / "proc-home" / "run.sh", f"#!/bin/sh\nexec {old}/bin/app\n"
    )
    units = tmp_path / "units"
    _write(
        units / "app.service",
        f"[Service]\nExecStart=/bin/sh -c '{spelling}run.sh'\n",
    )

    hits = audit.scan_units([units], str(old), home_root=home)

    assert any(
        not hit.get("status") and hit["file"] == str(script) and hit["line"] == 2
        for hit in hits
    ), hits


def test_home_variable_exec_script_exits_one_through_the_cli(
    tmp_path, monkeypatch, capsys
):
    """The exact gate trigger: HOME outside --home, script content naming the tree."""
    monkeypatch.setenv("HOME", str(tmp_path / "proc-home"))
    home = tmp_path / "home"
    old = home / "oelala"
    old.mkdir(parents=True)
    _write(tmp_path / "proc-home" / "run.sh", f"exec {old}/bin/app\n")
    units = tmp_path / "units"
    _write(units / "app.service", "[Service]\nExecStart=/bin/sh -c '$HOME/run.sh'\n")
    empty = tmp_path / "empty"
    empty.mkdir()

    code = audit.main([
        "--path", str(old), "--home", str(home), "--units-dir", str(units),
        "--cron-dir", str(empty), "--proc-root", str(empty), "--repos-root", str(empty),
        "--no-crontab", "--json",
    ])
    report = json.loads(capsys.readouterr().out)

    assert code == 1, report
    assert any(
        not hit.get("status")
        and hit["file"] == str(tmp_path / "proc-home" / "run.sh")
        for hit in report["units"]
    ), report


def test_a_tilde_environment_file_is_content_scanned(tmp_path, monkeypatch):
    """`EnvironmentFile=~/app.env` gets the same content scan as an absolute path."""
    monkeypatch.setenv("HOME", str(tmp_path / "proc-home"))
    home = tmp_path / "home"
    old = home / "oelala"
    old.mkdir(parents=True)
    env_file = _write(home / "app.env", f"MEDIA_ROOT={old}/media\n")
    units = tmp_path / "units"
    _write(units / "app.service", "[Service]\nEnvironmentFile=~/app.env\n")

    hits = audit.scan_units([units], str(old), home_root=home)

    assert any(
        not hit.get("status") and hit["file"] == str(env_file) and hit["line"] == 1
        for hit in hits
    ), hits


@pytest.mark.parametrize("spelling", ["~/", "$HOME/"])
def test_tilde_content_inside_environment_file_uses_the_audited_home(
    tmp_path, monkeypatch, spelling
):
    """Direct API callers get audited-home expansion inside EnvironmentFile content too."""
    monkeypatch.setenv("HOME", str(tmp_path / "proc-home"))
    home = tmp_path / "home"
    old = home / "oelala"
    old.mkdir(parents=True)
    env_file = _write(home / "app.env", f"MEDIA_ROOT={spelling}oelala/media\n")
    units = tmp_path / "units"
    _write(units / "app.service", "[Service]\nEnvironmentFile=~/app.env\n")

    hits = audit.scan_units([units], str(old), home_root=home)

    assert any(
        not hit.get("status") and hit["file"] == str(env_file) and hit["line"] == 1
        for hit in hits
    ), hits


@pytest.mark.parametrize("spelling", ["~/", "$HOME/"])
def test_tilde_content_inside_exec_script_uses_the_audited_home(
    tmp_path, monkeypatch, spelling
):
    """Direct API callers get audited-home expansion inside ExecStart script content too."""
    monkeypatch.setenv("HOME", str(tmp_path / "proc-home"))
    home = tmp_path / "home"
    old = home / "oelala"
    old.mkdir(parents=True)
    script = _write(home / "run.sh", f"exec {spelling}oelala/bin/app\n")
    units = tmp_path / "units"
    _write(units / "app.service", "[Service]\nExecStart=~/run.sh\n")

    hits = audit.scan_units([units], str(old), home_root=home)

    assert any(
        not hit.get("status") and hit["file"] == str(script) and hit["line"] == 1
        for hit in hits
    ), hits


def test_a_tilde_environment_file_glob_is_expanded_and_scanned(tmp_path, monkeypatch):
    """A `$HOME`/`~` glob in EnvironmentFile expands instead of being treated literally."""
    monkeypatch.setenv("HOME", str(tmp_path / "proc-home"))
    home = tmp_path / "home"
    old = home / "oelala"
    old.mkdir(parents=True)
    env_file = _write(home / "conf.d" / "app.env", f"MEDIA_ROOT={old}/media\n")
    units = tmp_path / "units"
    _write(
        units / "app.service", "[Service]\nEnvironmentFile=~/conf.d/*.env\n"
    )

    hits = audit.scan_units([units], str(old), home_root=home)

    assert any(
        not hit.get("status") and hit["file"] == str(env_file) and hit["line"] == 1
        for hit in hits
    ), hits


def test_a_tilde_glob_path_is_expanded_against_the_audited_home(
    tmp_path, monkeypatch
):
    """`PathExistsGlob=~/act*/data` watches a path under the link into the tree."""
    monkeypatch.setenv("HOME", str(tmp_path / "proc-home"))
    home = tmp_path / "home"
    old = home / "oelala"
    (old / "active" / "data").mkdir(parents=True)
    (home / "act1").symlink_to(old / "active", target_is_directory=True)
    units = tmp_path / "units"
    unit = _write(units / "watch.path", "[Path]\nPathExistsGlob=~/act*/data\n")

    hits = audit.scan_units([units], str(old), home_root=home)

    assert any(
        not hit.get("status") and hit["file"] == str(unit) and hit["line"] == 2
        for hit in hits
    ), hits


def test_a_doubled_slash_glob_path_is_expanded(tmp_path):
    """`PathExistsGlob=//opt/act*/data` is expanded instead of silently dropped."""
    old = tmp_path / "old" / "oelala"
    (old / "active" / "data").mkdir(parents=True)
    opt = tmp_path / "opt"
    opt.mkdir()
    (opt / "active").symlink_to(old / "active", target_is_directory=True)
    units = tmp_path / "units"
    unit = _write(
        units / "watch.path",
        f"[Path]\nPathExistsGlob=//{str(opt).lstrip('/')}/act*/data\n",
    )

    hits = audit.scan_units([units], str(old))

    assert any(
        not hit.get("status") and hit["file"] == str(unit) and hit["line"] == 2
        for hit in hits
    ), hits


def test_skipped_symlinked_dirs_are_policy_not_unsearched(tmp_path):
    home = tmp_path / "home"
    home.mkdir()
    external = tmp_path / "external"
    external.mkdir()
    (home / ".venv").symlink_to(external, target_is_directory=True)
    (home / ".config").mkdir()
    (home / ".config" / "app").symlink_to(external, target_is_directory=True)

    hits = audit.scan_tree(home, NEEDLE)
    status = [
        hit
        for hit in hits
        if hit.get("status")
        and "symlinked directories" in str(hit.get("file", ""))
    ]

    assert any(
        hit.get("policy") and "pruned directories" in str(hit.get("file", ""))
        for hit in hits
    ), hits
    assert status, hits
    assert ".venv" not in str(status[0].get("text", "")), status
    assert ".config/app" in str(status[0].get("text", "")), status


def test_find_repos_skips_symlinked_pruned_dirs_and_reports_others(tmp_path):
    repos = tmp_path / "repos"
    repo = _repo_with_commit(repos / "checkout")
    external = tmp_path / "external"
    external.mkdir()
    (repo / ".venv").symlink_to(external, target_is_directory=True)
    (repo / "linked").symlink_to(external, target_is_directory=True)

    hits = audit.scan_repos(repos, NEEDLE)

    assert any(
        hit.get("status")
        and "symlinked directories not searched" in str(hit.get("text", ""))
        and "linked" in str(hit.get("text", ""))
        for hit in hits
    ), hits
    assert not any(
        hit.get("status") and ".venv" in str(hit.get("text", ""))
        for hit in hits
    ), hits
    assert any(
        hit.get("policy") and "pruned directories" in str(hit.get("file", ""))
        for hit in hits
    ), hits


def test_json_escaped_slashes_are_searched_literally_and_by_git_grep(
    tmp_path, monkeypatch
):
    escaped = NEEDLE.replace("/", "\\/")
    needles = audit._expand_needle(NEEDLE)
    assert escaped in needles
    line = '{"path": "' + escaped + '/data"'
    assert audit._matches(line, needles)
    repos = tmp_path / "repos"
    repo = _repo_with_commit(repos / "survivor")
    note = _write(repo / "data.json", line + "}\n")
    subprocess.run(["git", "-C", str(repo), "add", "data.json"], check=True)
    literal_hits = audit.scan_file(note, NEEDLE)
    seen: list[list[str]] = []
    real_grep = audit._run_git_grep

    def spy(argv, limit, timeout=120.0):
        if "grep" in argv:
            seen.append(argv)
        return real_grep(argv, limit, timeout)

    monkeypatch.setattr(audit, "_run_git_grep", spy)
    hits = audit.scan_repos(repos, NEEDLE)

    assert any(not hit.get("status") and hit["file"] == str(note) for hit in literal_hits), literal_hits
    assert any("-e" in command and escaped in command for command in seen), seen
    assert any(
        not hit.get("status") and str(hit.get("file", "")).endswith("data.json")
        for hit in hits
    ), hits


def test_repo_pointer_scan_uses_git_inventory_without_tree_walk(
    tmp_path, monkeypatch
):
    old = tmp_path / "old-checkout"
    media = old / "media"
    media.mkdir(parents=True)
    active = tmp_path / "opt" / "active"
    active.parent.mkdir()
    active.symlink_to(media, target_is_directory=True)
    repos = tmp_path / "repos"
    repo = _repo_with_commit(repos / "consumer")
    pth = _write(repo / "tools" / "editable.pth", f"{active}/src\n")

    def fail_iterdir(self):
        raise AssertionError(f"unexpected directory walk: {self}")

    monkeypatch.setattr(Path, "iterdir", fail_iterdir)
    hits = audit._scan_repo_pointers(repo, str(old))

    assert any(
        not hit.get("status") and hit["file"] == str(pth) for hit in hits
    ), hits


def test_a_binary_pointer_file_hit_is_not_lost_when_git_grep_skips_it(tmp_path):
    """`git grep -I` skips NUL-containing files; the pointer pass must still report the hit."""
    oldtree = tmp_path / "oldtree"
    oldtree.mkdir()
    repo = _repo_with_commit(tmp_path / "survivor")
    pointer = repo / "local.pth"
    pointer.write_bytes(str(oldtree).encode() + b"\x00src\n")
    _git(repo, "add", "local.pth")

    completed = _cli_against_oldtree(tmp_path, path=oldtree)
    report = json.loads(completed.stdout)

    assert completed.returncode == 1, (completed.returncode, report)
    assert any(
        not hit.get("status")
        and hit["file"] == str(pointer)
        and str(oldtree) in hit["text"]
        for hit in report["repos"]
    ), report


def test_a_sibling_binary_pointer_path_is_not_reported(tmp_path):
    """The literal branch keeps `_matches()` path boundaries for binary pointer files too."""
    oldtree = tmp_path / "oldtree"
    oldtree.mkdir()
    repo = _repo_with_commit(tmp_path / "survivor")
    pointer = repo / "local.pth"
    pointer.write_bytes(
        b"import "
        + str(oldtree).encode()
        + b"-loop\x00\nimport "
        + str(oldtree).encode()
        + b".bak\x00\n"
    )
    _git(repo, "add", "local.pth")

    completed = _cli_against_oldtree(tmp_path, path=oldtree)
    report = json.loads(completed.stdout)

    assert completed.returncode == 0, (completed.returncode, report)
    assert not any(
        not hit.get("status") and hit["file"] == str(pointer)
        for hit in report["repos"]
    ), report


def test_an_attribute_binary_pointer_file_hit_is_not_lost(tmp_path):
    """`git grep -I` also skips plain text marked binary by `.gitattributes`."""
    oldtree = tmp_path / "oldtree"
    oldtree.mkdir()
    repo = _repo_with_commit(tmp_path / "survivor")
    pointer = _write(repo / "local.pth", str(oldtree) + "\n")
    _write(repo / ".gitattributes", "*.pth binary\n")
    _git(repo, "add", "local.pth", ".gitattributes")

    completed = _cli_against_oldtree(tmp_path, path=oldtree)
    report = json.loads(completed.stdout)

    assert completed.returncode == 1, (completed.returncode, report)
    assert any(
        not hit.get("status")
        and hit["file"] == str(pointer)
        and str(oldtree) in hit["text"]
        for hit in report["repos"]
    ), report


def test_a_driver_binary_pointer_file_hit_is_not_lost(tmp_path):
    """A userdiff driver configured `diff.<driver>.binary=true` also makes grep skip the file."""
    oldtree = tmp_path / "oldtree"
    oldtree.mkdir()
    repo = _repo_with_commit(tmp_path / "survivor")
    pointer = _write(repo / "local.pth", str(oldtree) + "\n")
    _write(repo / ".gitattributes", "*.pth diff=opaque\n")
    _git(repo, "config", "diff.opaque.binary", "true")
    _git(repo, "add", "local.pth", ".gitattributes")

    completed = _cli_against_oldtree(tmp_path, path=oldtree)
    report = json.loads(completed.stdout)

    assert completed.returncode == 1, (completed.returncode, report)
    assert any(
        not hit.get("status")
        and hit["file"] == str(pointer)
        and str(oldtree) in hit["text"]
        for hit in report["repos"]
    ), report


def test_untracked_ignored_repo_pointer_file_is_still_inspected(tmp_path):
    old = tmp_path / "old-checkout"
    media = old / "media"
    media.mkdir(parents=True)
    active = tmp_path / "opt" / "active"
    active.parent.mkdir()
    active.symlink_to(media, target_is_directory=True)
    repos = tmp_path / "repos"
    repo = _repo_with_commit(repos / "consumer")
    _write(repo / ".gitignore", ".venv/\n")
    subprocess.run(["git", "-C", str(repo), "add", ".gitignore"], check=True)
    pth = _write(
        repo / ".venv" / "lib" / "site-packages" / "editable.pth",
        f"{active}/src\n",
    )

    hits = audit.scan_repos(repos, str(old))

    assert any(
        not hit.get("status") and hit["file"] == str(pth) for hit in hits
    ), hits


def test_default_unit_dirs_expand_audited_home_under_process_root(
    tmp_path, monkeypatch, capsys
):
    monkeypatch.setenv("HOME", "/root")
    home = tmp_path / "home"
    old = home / "oelala"
    old.mkdir(parents=True)
    active = home / "active"
    active.symlink_to(old, target_is_directory=True)
    units_dir = home / ".local" / "share" / "systemd" / "user"
    literal = _write(units_dir / "literal.service", f"[Service]\nWorkingDirectory={old}/app\n")
    linked = _write(units_dir / "linked.service", f"[Service]\nWorkingDirectory={active}/app\n")
    empty = tmp_path / "empty"
    empty.mkdir()
    real_scan_units = audit.scan_units

    def isolated_scan(dirs, needle):
        selected = [entry for entry in dirs if str(entry).startswith(str(home))]
        return real_scan_units(selected, needle)

    monkeypatch.setattr(audit, "scan_units", isolated_scan)
    code = audit.main([
        "--path", str(old), "--home", str(home), "--cron-dir", str(empty),
        "--proc-root", str(empty), "--repos-root", str(empty), "--no-crontab", "--json",
    ])
    report = json.loads(capsys.readouterr().out)

    assert code == 1, report
    assert any(
        not hit.get("status") and hit["file"] == str(literal)
        for hit in report["units"]
    ), report
    assert any(
        not hit.get("status") and hit["file"] == str(linked)
        for hit in report["units"]
    ), report

    explicit_hits = real_scan_units(
        ["~/.local/share/systemd/user"], str(old), home_root=home
    )
    assert any(
        not hit.get("status") and hit["file"] == str(literal)
        for hit in explicit_hits
    ), explicit_hits


def test_cron_shell_c_embedded_paths_are_link_checked(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", "/root")
    home = tmp_path / "home"
    old = home / "oelala"
    old.mkdir(parents=True)
    active = home / "active"
    active.symlink_to(old, target_is_directory=True)
    cron = tmp_path / "cron"
    cron.mkdir()
    job = _write(
        cron / "job",
        "0 4 * * * /bin/sh -c 'cd ~/active && ./run'\n",
    )
    crontab_line = "0 4 * * * /bin/sh -lc 'cd $HOME/active && ./run'\n"
    active_link = tmp_path / "active-link"
    active_link.symlink_to(old, target_is_directory=True)
    symlink_line = f"0 4 * * * /bin/sh -c 'cd {active_link} && ./run'\n"

    paths = audit._cron_command_paths(
        "0 4 * * * /bin/sh -c 'cd /opt/active && ./run'"
    )
    assert "/opt/active" in paths, paths
    paths = audit._cron_command_paths(
        "0 4 * * * /usr/bin/bash -lc 'cd ~/active && ./run'"
    )
    assert "~/active" in paths, paths

    hits = audit.scan_cron(
        [cron], [crontab_line, symlink_line], str(old), home_root=home
    )
    assert any(
        not hit.get("status") and hit["file"] == str(job)
        for hit in hits
    ), hits
    assert any(
        not hit.get("status") and hit["file"] == "crontab" and hit["line"] == 1
        for hit in hits
    ), hits
    assert any(
        not hit.get("status") and hit["file"] == "crontab" and hit["line"] == 2
        for hit in hits
    ), hits


def test_scan_tree_skips_vendors_and_reports_entry_budget(tmp_path, monkeypatch):
    root = tmp_path / "hook-tree"
    keep = _write(root / "keep" / "helper.sh", f"#!/bin/sh\necho {NEEDLE}/bin/hook\n")
    _write(root / "node_modules" / "pkg" / "index.js", f"// {NEEDLE}\n")
    _write(root / "models" / "model.bin", f"{NEEDLE}\n")

    hits = audit._scan_tree(root, NEEDLE)
    assert any(not hit.get("status") and hit["file"] == str(keep) for hit in hits), hits
    assert not any(
        "node_modules" in str(hit.get("file", "")) or "models" in str(hit.get("file", ""))
        for hit in hits
    ), hits
    assert any(
        hit.get("policy") and "pruned" in str(hit.get("file", ""))
        for hit in hits
    ), hits

    monkeypatch.setattr(audit, "MAX_TREE_ENTRIES", 2)
    overflow_hits = audit._scan_tree(root, NEEDLE)
    assert any(
        hit.get("status") and "NOT fully audited" in str(hit.get("text", ""))
        for hit in overflow_hits
    ), overflow_hits


def test_configured_hooks_tree_skips_vendors_and_budget_is_bounded(
    tmp_path, monkeypatch
):
    old = tmp_path / "old-checkout"
    old.mkdir()
    hooks = tmp_path / "hooks"
    hook = _write(hooks / "pre-commit", f"#!/bin/sh\necho {old}/bin/notify\n")
    _write(hooks / "node_modules" / "pkg" / "index.js", f"// {old}\n")
    _write(hooks / "models" / "model.bin", f"{old}\n")

    hits = audit._scan_directory(hooks, str(old))
    assert any(not hit.get("status") and hit["file"] == str(hook) for hit in hits), hits
    assert not any(
        "node_modules" in str(hit.get("file", "")) or "models" in str(hit.get("file", ""))
        for hit in hits
    ), hits
    assert any(hit.get("policy") and "pruned" in str(hit.get("file", "")) for hit in hits), hits

    monkeypatch.setattr(audit, "MAX_TREE_ENTRIES", 1)
    overflow_hits = audit._scan_directory(hooks, str(old))
    assert any(
        hit.get("status") and "NOT fully audited" in str(hit.get("text", ""))
        for hit in overflow_hits
    ), overflow_hits


def test_symlinked_pointer_directories_follow_external_pth_references(tmp_path):
    old = tmp_path / "old-checkout"
    old.mkdir()
    external_venv = tmp_path / "external-venv"
    site = external_venv / "lib" / "python3.14" / "site-packages"
    pth = _write(site / "editable.pth", f"{old}/src\n")

    home = tmp_path / "home"
    project = home / "proj"
    project.mkdir(parents=True)
    (project / ".venv").symlink_to(external_venv, target_is_directory=True)
    home_hits = audit.scan_tree(home, str(old))
    assert any(
        not hit.get("status") and hit["file"] == str(pth)
        for hit in home_hits
    ), home_hits

    child_home = tmp_path / "child-home"
    (child_home / "venvs").mkdir(parents=True)
    (child_home / "venvs" / "gpu").symlink_to(
        external_venv, target_is_directory=True
    )
    child_hits = audit.scan_tree(child_home, str(old))
    assert any(
        not hit.get("status") and hit["file"] == str(pth)
        for hit in child_hits
    ), child_hits

    root_home = tmp_path / "root-home"
    root_home.mkdir()
    external_venvs = tmp_path / "external-venvs"
    root_pth = _write(
        external_venvs / "gpu" / "lib" / "python3.14" / "site-packages" / "editable.pth",
        f"{old}/src\n",
    )
    (root_home / "venvs").symlink_to(external_venvs, target_is_directory=True)
    root_hits = audit.scan_tree(root_home, str(old))
    assert any(
        not hit.get("status") and hit["file"] == str(root_pth)
        for hit in root_hits
    ), root_hits

    repos = tmp_path / "repos"
    repo = _repo_with_commit(repos / "consumer")
    (repo / ".venv").symlink_to(external_venv, target_is_directory=True)
    repo_hits = audit.scan_repos(repos, str(old))
    assert any(
        not hit.get("status") and hit["file"] == str(pth)
        for hit in repo_hits
    ), repo_hits


def test_unreadable_symlinked_pointer_targets_are_reported(tmp_path):
    old = tmp_path / "old-checkout"
    old.mkdir()
    home = tmp_path / "home"
    project = home / "proj"
    project.mkdir(parents=True)
    (project / ".venv").symlink_to(
        tmp_path / "missing-venv", target_is_directory=True
    )
    repo = _repo_with_commit(tmp_path / "repos" / "consumer")
    (repo / ".venv").symlink_to(
        tmp_path / "missing-repo-venv", target_is_directory=True
    )

    home_hits = audit.scan_tree(home, str(old))
    assert any(
        hit.get("status") and "NOT audited" in str(hit.get("text", ""))
        for hit in home_hits
    ), home_hits
    repo_hits = audit.scan_repos(tmp_path / "repos", str(old))
    assert any(
        hit.get("status") and "NOT audited" in str(hit.get("text", ""))
        for hit in repo_hits
    ), repo_hits

    if os.geteuid() == 0:
        return
    blocked = tmp_path / "blocked-venv"
    blocked.mkdir()
    (blocked / "site-packages").mkdir()
    blocked_home = tmp_path / "blocked-home"
    (blocked_home / "proj").mkdir(parents=True)
    (blocked_home / "proj" / ".venv").symlink_to(
        blocked, target_is_directory=True
    )
    blocked_repo = _repo_with_commit(tmp_path / "blocked-repos" / "consumer")
    (blocked_repo / ".venv").symlink_to(blocked, target_is_directory=True)
    blocked.chmod(0o000)
    try:
        unreadable_home_hits = audit.scan_tree(blocked_home, str(old))
        unreadable_repo_hits = audit.scan_repos(tmp_path / "blocked-repos", str(old))
    finally:
        blocked.chmod(0o700)
    for hits in (unreadable_home_hits, unreadable_repo_hits):
        assert any(
            hit.get("status") and "NOT audited" in str(hit.get("text", ""))
            for hit in hits
        ), hits


def test_symlinked_pointer_directory_loop_is_bounded(tmp_path):
    old = tmp_path / "old-checkout"
    old.mkdir()
    home = tmp_path / "home"
    venvs = home / "venvs"
    venvs.mkdir(parents=True)
    (venvs / "loop").symlink_to(venvs, target_is_directory=True)

    hits = audit.scan_tree(home, str(old))

    assert not any(
        hit.get("status") and "pointer directory could not be listed" in str(hit.get("text", ""))
        for hit in hits
    ), hits


def test_many_loose_object_files_do_not_exhaust_the_object_budget(
    tmp_path, monkeypatch
):
    store = tmp_path / "objects"
    loose = store / "ab"
    loose.mkdir(parents=True)
    for index in range(30):
        _write(loose / f"object-{index:02d}", "x")
    monkeypatch.setattr(audit, "MAX_OBJECT_ENTRIES", 5)

    hits = audit._scan_object_subtrees(store, NEEDLE)

    assert not hits, hits


def test_object_store_directory_and_link_budget_overflow_is_reported(
    tmp_path, monkeypatch
):
    store = tmp_path / "objects"
    loose = store / "ab"
    loose.mkdir(parents=True)
    for index in range(10):
        (loose / f"link-{index:02d}").symlink_to(tmp_path / "inside-target")
    monkeypatch.setattr(audit, "MAX_OBJECT_ENTRIES", 5)

    hits = audit._scan_object_subtrees(store, NEEDLE)

    assert any(
        hit.get("status") and "NOT fully audited" in str(hit.get("text", ""))
        for hit in hits
    ), hits

    dirs_store = tmp_path / "dirs-objects"
    dirs_loose = dirs_store / "cd"
    dirs_loose.mkdir(parents=True)
    for index in range(10):
        (dirs_loose / f"dir-{index:02d}").mkdir()
    dir_hits = audit._scan_object_subtrees(dirs_store, NEEDLE)

    assert any(
        hit.get("status") and "NOT fully audited" in str(hit.get("text", ""))
        for hit in dir_hits
    ), dir_hits


def test_quoted_stream_directive_path_is_inspected(tmp_path):
    old = tmp_path / "old-checkout"
    old.mkdir()
    link = tmp_path / "active dir"
    link.symlink_to(old, target_is_directory=True)
    units = tmp_path / "units"
    unit = _write(units / "app.service", f'[Service]\nStandardOutput="file:{link}"\n')

    assert ("StandardOutput", str(link)) in audit._unit_path_values(
        f'StandardOutput="file:{link}"'
    )
    hits = audit.scan_units([units], str(old))

    assert any(
        not hit.get("status") and hit["file"] == str(unit) and hit["line"] == 2
        for hit in hits
    ), hits


def test_path_tilde_uses_audited_home_root(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("HOME", "/root")
    home = tmp_path / "home"
    old = home / "oelala"
    old.mkdir(parents=True)
    units = tmp_path / "units"
    unit = _write(units / "app.service", f"[Service]\nWorkingDirectory={old}\n")
    empty = tmp_path / "empty"
    empty.mkdir()

    assert audit.normalize_needle("~/oelala", home_root=home) == str(old)
    code = audit.main([
        "--path", "~/oelala", "--home", str(home),
        "--units-dir", str(units), "--cron-dir", str(empty),
        "--proc-root", str(empty), "--repos-root", str(empty),
        "--no-crontab", "--json",
    ])
    report = json.loads(capsys.readouterr().out)

    assert code == 1, report
    assert any(
        not hit.get("status") and hit["file"] == str(unit)
        for hit in report["units"]
    ), report


def test_protect_and_encrypted_credential_paths_are_inspected(tmp_path):
    old = tmp_path / "old-checkout"
    old.mkdir()
    old_cred = _write(old / "db.cred", "secret\n")
    link = tmp_path / "active"
    link.symlink_to(old, target_is_directory=True)
    cred_link = tmp_path / "db.cred"
    cred_link.symlink_to(old_cred)
    units = tmp_path / "units"
    unit = _write(
        units / "app.service",
        "[Service]\n"
        f"ProtectSystem={link}\n"
        f"ProtectHome={link}\n"
        f"LoadCredentialEncrypted=db:{cred_link}\n",
    )

    assert ("ProtectSystem", str(link)) in audit._unit_path_values(
        f"ProtectSystem={link}"
    )
    assert ("ProtectHome", str(link)) in audit._unit_path_values(
        f"ProtectHome={link}"
    )
    assert ("LoadCredentialEncrypted", str(cred_link)) in audit._unit_path_values(
        f"LoadCredentialEncrypted=db:{cred_link}"
    )
    hits = audit.scan_units([units], str(old))

    for line in (2, 3, 4):
        assert any(
            not hit.get("status") and hit["file"] == str(unit) and hit["line"] == line
            for hit in hits
        ), (line, hits)


def test_directory_scanners_stream_without_iterdir(tmp_path, monkeypatch):
    def denied_iterdir(self):
        raise AssertionError(f"unexpected iterdir: {self}")

    monkeypatch.setattr(Path, "iterdir", denied_iterdir)
    tree = tmp_path / "tree"
    _write(tree / "a.conf", f"{NEEDLE}\n")
    assert audit._scan_tree(tree, NEEDLE)
    hooks = tmp_path / "hooks"
    _write(hooks / "pre-commit", f"#!/bin/sh\necho {NEEDLE}\n")
    assert audit._scan_directory(hooks, NEEDLE)
    home = tmp_path / "home"
    _write(home / "venvs" / "site-packages" / "app.pth", f"{NEEDLE}\n")
    assert audit._scan_pointer_tree(home / "venvs", NEEDLE)
    envdir = tmp_path / "envdir"
    _write(envdir / "app.env", f"APP={NEEDLE}\n")
    assert audit._environment_directory_hits(envdir, NEEDLE, set())
    units = tmp_path / "units"
    _write(units / "app.service", f"[Service]\nWorkingDirectory={NEEDLE}\n")
    _write(
        units / "app.service.d" / "override.conf",
        f"[Service]\nWorkingDirectory={NEEDLE}\n",
    )
    assert audit.scan_units([units], NEEDLE)


def test_tree_listing_streams_and_stops_at_budget(tmp_path, monkeypatch):
    tree = tmp_path / "tree"
    tree.mkdir()
    for index in range(30):
        _write(tree / f"entry-{index:02d}.conf", f"{NEEDLE}\n")
    monkeypatch.setattr(audit, "MAX_TREE_ENTRIES", 3)

    real_scandir = os.scandir
    seen = [0]

    class CountingIterator:
        def __init__(self, path):
            self._inner = real_scandir(path)

        def __iter__(self):
            return self

        def __next__(self):
            item = next(self._inner)
            seen[0] += 1
            return item

        def close(self):
            self._inner.close()

    monkeypatch.setattr(audit.os, "scandir", lambda path: CountingIterator(path))
    hits = audit._scan_tree(tree, NEEDLE)

    assert seen[0] < 30, seen
    assert any(
        hit.get("status") and "NOT fully audited" in str(hit.get("text", ""))
        for hit in hits
    ), hits


def test_symlink_path_alias_in_home_does_not_self_report(tmp_path, capsys):
    old = tmp_path / "old-checkout"
    old.mkdir()
    home = tmp_path / "home"
    home.mkdir()
    alias = home / "current"
    alias.symlink_to(old, target_is_directory=True)
    empty = tmp_path / "empty"
    empty.mkdir()
    arguments = [
        "--path", str(alias), "--home", str(home), "--units-dir", str(empty),
        "--cron-dir", str(empty), "--proc-root", str(empty),
        "--repos-root", str(empty), "--no-crontab", "--json",
    ]

    code = audit.main(arguments)
    report = json.loads(capsys.readouterr().out)
    assert code == 0, report
    assert not any(
        str(hit.get("file", "")) == str(alias) for hit in report["dotfiles"]
    ), report
    assert not report["notes"], report

    real = _write(home / "user.conf", f"WorkingDirectory={old}\n")
    code = audit.main(arguments)
    report = json.loads(capsys.readouterr().out)
    assert code == 1, report
    assert any(
        not hit.get("status") and hit["file"] == str(real)
        for hit in report["dotfiles"]
    ), report
    assert not any(
        str(hit.get("file", "")) == str(alias) for hit in report["dotfiles"]
    ), report


def test_tracked_symlink_path_alias_in_repo_does_not_self_report(
    tmp_path, capsys
):
    old = tmp_path / "old-checkout"
    old.mkdir()
    repos = tmp_path / "repos"
    repo = _repo_with_commit(repos / "consumer")
    alias = repo / "old-alias"
    alias.symlink_to(old, target_is_directory=True)
    _git(repo, "add", "old-alias")
    empty = tmp_path / "empty"
    empty.mkdir()
    arguments = [
        "--path", str(alias), "--repos-root", str(repos),
        "--units-dir", str(empty), "--cron-dir", str(empty),
        "--proc-root", str(empty), "--home", str(empty),
        "--no-crontab", "--json",
    ]

    code = audit.main(arguments)
    report = json.loads(capsys.readouterr().out)
    assert code == 0, report
    assert not any(
        str(hit.get("file", "")) == str(alias) for hit in report["repos"]
    ), report
    assert not report["notes"], report

    _write(repo / "config.conf", f"source {old}/app\n")
    _git(repo, "add", "config.conf")
    code = audit.main(arguments)
    report = json.loads(capsys.readouterr().out)
    assert code == 1, report
    assert any(
        not hit.get("status") and str(hit["file"]).endswith("config.conf")
        for hit in report["repos"]
    ), report
    assert not any(
        str(hit.get("file", "")) == str(alias) for hit in report["repos"]
    ), report


def test_socket_listen_paths_are_inspected(tmp_path):
    old = tmp_path / "old-checkout"
    old.mkdir()
    sock_target = _write(old / "app.sock", "socket\n")
    link = tmp_path / "run" / "app.sock"
    link.parent.mkdir()
    link.symlink_to(sock_target)
    units = tmp_path / "units"
    unit = _write(
        units / "app.socket",
        "[Socket]\n"
        f"ListenStream={link}\n"
        "ListenDatagram=127.0.0.1:8080\n"
        "ListenSequentialPacket=@abstract\n"
        f"ListenFIFO={link}\n",
    )

    hits = audit.scan_units([units], str(old))

    for line in (2, 5):
        assert any(
            not hit.get("status") and hit["file"] == str(unit) and hit["line"] == line
            for hit in hits
        ), (line, hits)
    assert not any(hit.get("line") in (3, 4) for hit in hits), hits
    assert audit._unit_path_values("ListenStream=127.0.0.1:8080") == []
    assert audit._unit_path_values("ListenSequentialPacket=@abstract") == []


def test_anacrontab_jobs_and_default_root_are_covered(tmp_path):
    assert "/etc/anacrontab" in audit.DEFAULT_CRON_ROOTS
    old = tmp_path / "old-checkout"
    old.mkdir()
    active = tmp_path / "active"
    active.symlink_to(old, target_is_directory=True)
    anacron_line = f"1 5 daily-job /bin/sh -c 'cd {active} && ./run'\n"
    fixture = tmp_path / "anacrontab"
    _write(
        fixture,
        "SHELL=/bin/sh\n"
        "# comment\n"
        f"1 5 cron.daily /bin/sh -c 'cd {active} && ./run'\n"
        f"@monthly 45 cron.monthly /bin/sh -c 'cd {active} && ./run'\n"
        f"2 10 literal-job /bin/echo {old}/bin/run\n",
    )

    fixture_hits = audit.scan_cron([str(fixture)], [anacron_line], str(old))
    for line in (3, 4, 5):
        assert any(
            not hit.get("status") and hit["file"] == str(fixture) and hit["line"] == line
            for hit in fixture_hits
        ), (line, fixture_hits)
    assert any(
        not hit.get("status") and hit["file"] == "crontab" and hit["line"] == 1
        for hit in fixture_hits
    ), fixture_hits
    assert not any(
        hit.get("file") == str(fixture) and hit.get("line") in (1, 2)
        for hit in fixture_hits
    ), fixture_hits

    cron = tmp_path / "cron"
    job = _write(cron / "job", anacron_line)
    dir_hits = audit.scan_cron([cron], [], str(old))
    assert any(
        not hit.get("status") and hit["file"] == str(job) and hit["line"] == 1
        for hit in dir_hits
    ), dir_hits


def test_pointer_tree_directory_budget_reports_incomplete_and_keeps_pointer(
    tmp_path, monkeypatch
):
    home = tmp_path / "home"
    old = home / "oelala"
    old.mkdir(parents=True)
    venvs = home / "venvs"
    site = venvs / "site-packages"
    pth = _write(site / "editable.pth", f"{old}/src\n")
    for index in range(20):
        (venvs / f"plain-{index:02d}").mkdir()
    monkeypatch.setattr(audit, "MAX_POINTER_DIRECTORIES", 3)

    hits = audit._scan_pointer_tree(venvs, str(old))

    assert any(
        not hit.get("status") and hit["file"] == str(pth) for hit in hits
    ), hits
    assert any(
        hit.get("status") and "NOT fully audited" in str(hit.get("text", ""))
        for hit in hits
    ), hits


def test_glob_matches_direct_audited_path_for_three_directives(tmp_path):
    old = tmp_path / "old-checkout"
    old.mkdir()
    _write(old / "app.env", "X=1\n")
    other = tmp_path / "other"
    other.mkdir()
    _write(other / "keep.env", "X=1\n")
    units = tmp_path / "units"
    path_unit = _write(
        units / "path.service",
        f"[Path]\nPathExistsGlob={tmp_path}/*\n",
    )
    cond_unit = _write(
        units / "cond.service",
        f"[Unit]\nConditionPathExistsGlob={tmp_path}/*\n",
    )
    env_unit = _write(
        units / "env.service",
        f"[Service]\nEnvironmentFile={tmp_path}/*/app.env\n",
    )
    nonmatching_unit = _write(
        units / "none.service",
        f"[Path]\nPathExistsGlob={tmp_path}/old-checkout-loop/*\n",
    )
    sibling = tmp_path / "old-checkout-loop"
    sibling.mkdir()
    _write(sibling / "file.conf", f"{old}\n")

    hits = audit.scan_units([units], str(old))

    for unit, line in ((path_unit, 2), (cond_unit, 2), (env_unit, 2)):
        assert any(
            not hit.get("status") and hit["file"] == str(unit) and hit["line"] == line
            for hit in hits
        ), (unit, hits)
    assert not any(
        hit["file"] == str(nonmatching_unit) and not hit.get("status")
        for hit in hits
    ), hits


def test_bounded_capture_times_out_when_descendant_holds_stdout():
    import time

    started = time.monotonic()
    _code, _out, err, truncated = audit._run_capture_bounded(
        ["/bin/sh", "-c", "sleep 30 & printf partial"], limit=1024, timeout=0.5
    )
    elapsed = time.monotonic() - started

    assert elapsed < 5, elapsed
    assert truncated
    assert audit._capture_timed_out(err), err


def test_timed_out_capture_reports_incomplete_status(tmp_path, monkeypatch):
    import time

    repo = _repo_with_commit(tmp_path / "repo")
    fake_bin = tmp_path / "bin"
    fake_git = _write(fake_bin / "git", "#!/bin/sh\nsleep 30 &\nprintf 'fake'\n")
    fake_git.chmod(0o755)
    monkeypatch.setenv("PATH", f"{fake_bin}:{os.environ['PATH']}")
    real_bounded = audit._run_capture_bounded

    def short(argv, limit, timeout=120.0, errors="replace"):
        return real_bounded(argv, limit, min(timeout, 0.5), errors)

    monkeypatch.setattr(audit, "_run_capture_bounded", short)
    started = time.monotonic()
    hits = audit.scan_git_config_semantics(repo, NEEDLE)
    elapsed = time.monotonic() - started

    assert elapsed < 5, elapsed
    assert any(
        hit.get("status") and "timed out" in str(hit.get("text", ""))
        for hit in hits
    ), hits


def test_quoted_tilde_roots_use_audited_home_for_cron_repos_proc(
    tmp_path, monkeypatch, capsys
):
    monkeypatch.setenv("HOME", "/root")
    home = tmp_path / "home"
    old = home / "oelala"
    old.mkdir(parents=True)
    active = home / "active"
    active.symlink_to(old, target_is_directory=True)
    cron = home / "cron"
    job = _write(cron / "job", f"0 4 * * * {active}/run\n")
    repos = home / "repos"
    repo = _repo_with_commit(repos / "consumer")
    note = _write(repo / "notes.txt", f"source {old}/app\n")
    _git(repo, "add", "notes.txt")
    proc = home / "proc"
    pid_dir = proc / "12345"
    pid_dir.mkdir(parents=True)
    (pid_dir / "cwd").symlink_to(old, target_is_directory=True)
    empty = tmp_path / "empty"
    empty.mkdir()

    code = audit.main([
        "--path", str(old), "--home", str(home),
        "--units-dir", str(empty), "--cron-dir", "~/cron",
        "--repos-root", "~/repos", "--proc-root", "~/proc",
        "--no-crontab", "--json",
    ])
    report = json.loads(capsys.readouterr().out)

    assert code == 1, report
    assert any(
        not hit.get("status") and hit["file"] == str(job)
        for hit in report["cron"]
    ), report
    assert any(
        not hit.get("status") and str(hit.get("file", "")).endswith("notes.txt")
        for hit in report["repos"]
    ), report
    assert any(
        not hit.get("status") and str(hit.get("file", "")).endswith("12345/cwd")
        for hit in report["processes"]
    ), report
    direct = audit.scan_cron(["~/cron"], [], str(old), home_root=home)
    assert any(
        not hit.get("status") and hit["file"] == str(job)
        for hit in direct
    ), direct
    assert note.exists()


def test_tilde_roots_use_audited_home_for_root_validation(
    tmp_path, monkeypatch, capsys
):
    """HOME differs from --home: `~/cron`, `~/repos`, `~/proc` exist under the audited home.

    The scan inspected those roots, but `_bad_root()` expanded them against the process `$HOME`,
    found nothing there and reported the explicitly named roots as missing (exit 6).
    """
    process_home = tmp_path / "process-home"
    process_home.mkdir()
    home = tmp_path / "home"
    old = home / "oelala"
    old.mkdir(parents=True)
    for name in ("cron", "repos", "proc"):
        (home / name).mkdir()
    empty = tmp_path / "empty"
    empty.mkdir()
    monkeypatch.setenv("HOME", str(process_home))

    code = audit.main(
        [
            "--path",
            str(old),
            "--home",
            str(home),
            "--units-dir",
            str(empty),
            "--cron-dir",
            "~/cron",
            "--repos-root",
            "~/repos",
            "--proc-root",
            "~/proc",
            "--no-crontab",
            "--json",
        ]
    )
    report = json.loads(capsys.readouterr().out)

    assert code == 0, report
    assert not [
        note for note in report["notes"] if "root you named explicitly" in note["text"]
    ], report


@pytest.mark.parametrize("option", ["--cron-dir", "--repos-root", "--proc-root"])
def test_a_tilde_root_inside_the_tree_is_found_via_audited_home(
    tmp_path, monkeypatch, capsys, option
):
    """The process `$HOME` spelling does not exist; the audited-home one lies in the tree."""
    process_home = tmp_path / "process-home"
    process_home.mkdir()
    home = tmp_path / "home"
    old = home / "oelala"
    old.mkdir(parents=True)
    name = {
        "--cron-dir": "cron",
        "--repos-root": "repos",
        "--proc-root": "proc",
    }[option]
    tilde_root = f"~/oelala/{name}"
    (old / name).mkdir()
    empty = tmp_path / "empty"
    empty.mkdir()
    monkeypatch.setenv("HOME", str(process_home))

    arguments = ["--path", str(old), "--home", str(home), "--no-crontab", "--json"]
    for key, default in (
        ("--units-dir", str(empty)),
        ("--cron-dir", str(empty)),
        ("--repos-root", str(empty)),
        ("--proc-root", str(empty)),
    ):
        arguments.extend([key, tilde_root if key == option else default])

    code = audit.main(arguments)
    report = json.loads(capsys.readouterr().out)

    assert code == 6, report
    assert any(
        note["file"] == str(old / name)
        and "lies inside the path that is about to be deleted" in note["text"]
        for note in report["notes"]
    ), report


def test_expand_unit_glob_treats_a_matched_regular_file_as_no_match(tmp_path):
    """`EnvironmentFile=/etc/app/*/app.env` with a file `/etc/app/README` is not incomplete."""
    apps = tmp_path / "apps"
    app_env = _write(apps / "one" / "app.env", "X=1\n")
    _write(apps / "README", "not a directory\n")

    matches, _intermediates, incomplete = audit._expand_unit_glob(
        f"{apps}/*/app.env", [100]
    )

    assert matches == [app_env]
    assert incomplete is False


def test_expand_unit_glob_treats_a_matched_regular_file_as_empty_for_a_later_wildcard(
    tmp_path,
):
    """A wildcard matched file must not make the following `os.scandir()` report incomplete."""
    apps = tmp_path / "apps"
    state = _write(apps / "one" / "state", "ready\n")
    _write(apps / "README", "not a directory\n")

    matches, _intermediates, incomplete = audit._expand_unit_glob(f"{apps}/*/*", [100])

    assert matches == [state]
    assert incomplete is False


def test_glob_matching_dirs_beside_a_regular_file_is_not_incomplete(tmp_path, capsys):
    """A clean unit glob with a regular file beside its matching directories exits 0."""
    old = tmp_path / "old-checkout"
    old.mkdir()
    data = tmp_path / "data"
    _write(data / "one" / "app.env", "X=1\n")
    _write(data / "one" / "state", "ready\n")
    _write(data / "README", "not a directory\n")
    units = tmp_path / "units"
    _write(units / "env.service", f"[Service]\nEnvironmentFile={data}/*/app.env\n")
    _write(units / "watch.path", f"[Path]\nPathExistsGlob={data}/*/state\n")
    empty = tmp_path / "empty"
    empty.mkdir()

    code = audit.main(
        [
            "--path",
            str(old),
            "--units-dir",
            str(units),
            "--cron-dir",
            str(empty),
            "--proc-root",
            str(empty),
            "--home",
            str(empty),
            "--repos-root",
            str(empty),
            "--no-crontab",
            "--json",
        ]
    )
    report = json.loads(capsys.readouterr().out)

    assert code == 0, report
    assert not report["notes"], report


class _MidIterationFailure:
    """Yield entries, then fail like an EIO/ESTALE directory iterator."""

    def __init__(self, inner, fail_after: int = 1):
        self._inner = inner
        self._fail_after = fail_after
        self._seen = 0

    def __iter__(self):
        return self

    def __next__(self):
        if self._seen >= self._fail_after:
            raise OSError(5, "Input/output error")
        self._seen += 1
        return next(self._inner)

    def close(self):
        self._inner.close()


def _fail_scandir_mid_iteration(monkeypatch, target: Path, *, fail_after: int = 1) -> None:
    real_scandir = os.scandir

    def failing_scandir(path):
        inner = real_scandir(path)
        if Path(path) == target:
            return _MidIterationFailure(inner, fail_after=fail_after)
        return inner

    monkeypatch.setattr(audit.os, "scandir", failing_scandir)


@pytest.mark.parametrize("scanner", ["_scan_tree", "_scan_directory"])
def test_scandir_mid_iteration_error_is_a_status_note(tmp_path, monkeypatch, scanner):
    root = tmp_path / "tree"
    root.mkdir()
    _write(root / "a.txt", "first\n")
    _write(root / "b.txt", "second\n")
    _fail_scandir_mid_iteration(monkeypatch, root)

    hits = getattr(audit, scanner)(root, NEEDLE)

    assert any(
        hit.get("status") and "NOT audited" in hit.get("text", "")
        for hit in hits
    ), hits


def test_scandir_mid_iteration_error_in_pointer_tree_is_a_status_note(
    tmp_path, monkeypatch
):
    root = tmp_path / "venvs"
    root.mkdir()
    _write(root / "a.txt", "first\n")
    _write(root / "b.txt", "second\n")
    _fail_scandir_mid_iteration(monkeypatch, root)

    hits = audit._scan_pointer_tree(root, NEEDLE)

    assert any(
        hit.get("status") and "NOT audited" in hit.get("text", "")
        for hit in hits
    ), hits


def test_scandir_mid_iteration_error_in_environment_directory_is_a_status_note(
    tmp_path, monkeypatch
):
    root = tmp_path / "env"
    root.mkdir()
    _write(root / "a.env", "first\n")
    _write(root / "b.env", "second\n")
    _fail_scandir_mid_iteration(monkeypatch, root)

    hits = audit._environment_directory_hits(root, NEEDLE, set())

    assert any(
        hit.get("status") and "NOT audited" in hit.get("text", "")
        for hit in hits
    ), hits


def test_scandir_mid_iteration_error_in_unit_directory_is_a_status_note(
    tmp_path, monkeypatch
):
    units = tmp_path / "units"
    units.mkdir()
    _write(units / "a.service", "ExecStart=/bin/true\n")
    _write(units / "b.service", "ExecStart=/bin/true\n")
    _fail_scandir_mid_iteration(monkeypatch, units)

    hits = audit.scan_units([units], NEEDLE)

    assert any(
        hit.get("status") and "NOT audited" in hit.get("text", "")
        for hit in hits
    ), hits


def test_scandir_mid_iteration_error_in_dropin_directory_is_a_status_note(
    tmp_path, monkeypatch
):
    units = tmp_path / "units"
    units.mkdir()
    _write(units / "svc.service", "ExecStart=/bin/true\n")
    dropin = units / "svc.service.d"
    dropin.mkdir()
    _write(dropin / "10-a.conf", "Environment=A=1\n")
    _write(dropin / "20-b.conf", "Environment=B=1\n")
    _fail_scandir_mid_iteration(monkeypatch, dropin)

    hits = audit.scan_units([units], NEEDLE)

    assert any(
        hit.get("status")
        and "drop-in directory listing was interrupted" in hit.get("text", "")
        for hit in hits
    ), hits


def test_scandir_mid_iteration_error_cli_exits_6(tmp_path, monkeypatch, capsys):
    units = tmp_path / "units"
    units.mkdir()
    _write(units / "a.service", "ExecStart=/bin/true\n")
    _write(units / "b.service", "ExecStart=/bin/true\n")
    empty = tmp_path / "empty"
    empty.mkdir()
    _fail_scandir_mid_iteration(monkeypatch, units)

    code = audit.main(
        [
            "--path",
            NEEDLE,
            "--units-dir",
            str(units),
            "--cron-dir",
            str(empty),
            "--proc-root",
            str(empty),
            "--home",
            str(empty),
            "--repos-root",
            str(empty),
            "--no-crontab",
            "--json",
        ]
    )
    report = json.loads(capsys.readouterr().out)

    assert code == 6, report
    assert any(
        hit.get("status") and "NOT audited" in hit.get("text", "")
        for hit in report["notes"]
    ), report


def test_default_unit_dirs_include_existing_run_user_dirs_when_xdg_unset(
    tmp_path, monkeypatch
):
    """Root/cron audits have no XDG_RUNTIME_DIR but must still see /run/user/<uid>."""
    run_user = tmp_path / "run" / "user"
    for uid in ("1000", "1001"):
        (run_user / uid / "systemd" / "user").mkdir(parents=True)
        (run_user / uid / "systemd" / "transient").mkdir(parents=True)
    (run_user / "1002").mkdir()
    (run_user / "README").write_text("not a uid dir")
    unit = _write(
        run_user / "1000" / "systemd" / "transient" / "old.service",
        f"[Service]\nWorkingDirectory={NEEDLE}/app\n",
    )
    monkeypatch.delenv("XDG_RUNTIME_DIR", raising=False)

    directories = audit.default_unit_dirs(runtime_root=str(run_user))

    assert str(run_user / "1000" / "systemd" / "user") in directories
    assert str(run_user / "1000" / "systemd" / "transient") in directories
    assert str(run_user / "1001" / "systemd" / "user") in directories
    assert str(run_user / "1001" / "systemd" / "transient") in directories
    # Non-existent suffix dirs and non-directory children are never invented.
    assert str(run_user / "1000" / "systemd" / "user.control") not in directories
    assert str(run_user / "1000" / "systemd" / "generator") not in directories
    assert str(run_user / "1002") not in directories
    assert str(run_user / "README") not in directories

    hits = audit.scan_units(
        [entry for entry in directories if str(entry).startswith(str(run_user))],
        NEEDLE,
    )
    assert any(
        not hit.get("status") and hit["file"] == str(unit) for hit in hits
    ), hits


def test_default_unit_dirs_include_run_user_dirs_even_when_xdg_runtime_dir_is_set(
    tmp_path, monkeypatch
):
    """A stale XDG_RUNTIME_DIR must not hide other users' runtime unit dirs."""
    run_user = tmp_path / "run" / "user"
    user_dir = run_user / "1000" / "systemd" / "user"
    user_dir.mkdir(parents=True)
    other_dir = run_user / "1001" / "systemd" / "transient"
    other_dir.mkdir(parents=True)
    xdg = tmp_path / "xdg"
    xdg_user = xdg / "systemd" / "user"
    xdg_user.mkdir(parents=True)
    monkeypatch.setenv("XDG_RUNTIME_DIR", str(xdg))

    directories = audit.default_unit_dirs(runtime_root=str(run_user))

    assert str(xdg_user) in directories
    # The env-driven paths remain unconditional (not limited to existing dirs).
    assert str(xdg / "systemd" / "transient") in directories
    assert str(xdg / "systemd" / "generator.late") in directories
    assert str(user_dir) in directories
    assert str(other_dir) in directories


def test_default_unit_dirs_dedupe_xdg_runtime_dir_against_run_user_dirs(
    tmp_path, monkeypatch
):
    run_user = tmp_path / "run" / "user"
    user_dir = run_user / "1000" / "systemd" / "user"
    user_dir.mkdir(parents=True)
    monkeypatch.setenv("XDG_RUNTIME_DIR", str(run_user / "1000"))

    directories = audit.default_unit_dirs(runtime_root=str(run_user))

    assert directories.count(str(user_dir)) == 1
    # Env-driven suffixes that do not exist are still included exactly once.
    assert directories.count(str(run_user / "1000" / "systemd" / "generator.late")) == 1


def test_default_unit_dirs_without_run_user_root_add_no_runtime_dirs(
    tmp_path, monkeypatch
):
    monkeypatch.delenv("XDG_RUNTIME_DIR", raising=False)
    missing = tmp_path / "no-run-user"
    empty = tmp_path / "empty-run-user"
    empty.mkdir()
    no_units = tmp_path / "run-user-no-systemd"
    (no_units / "1000").mkdir(parents=True)

    assert audit._existing_user_runtime_dirs(str(missing)) == []
    assert audit._existing_user_runtime_dirs(str(empty)) == []
    assert audit._existing_user_runtime_dirs(str(no_units)) == []

    for root in (missing, empty, no_units):
        directories = audit.default_unit_dirs(runtime_root=str(root))
        assert all(not entry.startswith(str(root)) for entry in directories)


def test_default_unit_dirs_report_unreadable_run_user_entries(tmp_path, monkeypatch):
    """Unreadable runtime dirs are handed to scan_units as NOT-audited, never dropped."""
    monkeypatch.delenv("XDG_RUNTIME_DIR", raising=False)
    run_user = tmp_path / "run-user"
    readable = run_user / "1000" / "systemd" / "user"
    readable.mkdir(parents=True)
    # Candidate-level denial: the uid dir can be stat-ed, its subtree cannot.
    blocked_leaf = run_user / "1002"
    blocked_leaf.mkdir(parents=True)
    # Child-level denial: even the uid dir itself cannot be stat-ed.
    blocked_child = run_user / "1003"
    blocked_child.mkdir(parents=True)
    real_is_dir = Path.is_dir

    def denied(self):
        if (
            self == blocked_child
            or blocked_child in self.parents
            or blocked_leaf in self.parents
        ):
            raise PermissionError(13, "Permission denied", str(self))
        return real_is_dir(self)

    monkeypatch.setattr(Path, "is_dir", denied)

    directories = audit.default_unit_dirs(runtime_root=str(run_user))

    assert str(readable) in directories
    # Each unreadable user is reported once via its uid dir, not one note per suffix.
    assert str(blocked_leaf) in directories
    assert str(blocked_child) in directories
    assert not any(
        entry.startswith(str(blocked_leaf) + os.sep) for entry in directories
    )
    assert not any(
        entry.startswith(str(blocked_child) + os.sep) for entry in directories
    )

    real_scandir = os.scandir

    def denied_scandir(path):
        if Path(path) in (blocked_leaf, blocked_child):
            raise PermissionError(13, "Permission denied")
        return real_scandir(path)

    monkeypatch.setattr(audit.os, "scandir", denied_scandir)
    hits = audit.scan_units([str(blocked_leaf), str(blocked_child)], NEEDLE)

    assert any(
        hit.get("status")
        and "NOT audited" in hit.get("text", "")
        and hit["file"] == str(blocked_leaf)
        for hit in hits
    ), hits
    assert any(
        hit.get("status")
        and "NOT audited" in hit.get("text", "")
        and hit["file"] == str(blocked_child)
        for hit in hits
    ), hits


def test_default_unit_dirs_report_unlistable_run_user_root(tmp_path, monkeypatch):
    monkeypatch.delenv("XDG_RUNTIME_DIR", raising=False)
    run_user = tmp_path / "run-user"
    run_user.mkdir()
    real_iterdir = Path.iterdir

    def denied_iterdir(self):
        # Python 3.12 Path.iterdir() does not route through os.scandir, so patch it directly.
        if self == run_user:
            raise PermissionError(13, "Permission denied", str(self))
        return real_iterdir(self)

    monkeypatch.setattr(Path, "iterdir", denied_iterdir)
    directories = audit.default_unit_dirs(runtime_root=str(run_user))

    assert str(run_user) in directories

    real_scandir = os.scandir

    def denied(path):
        if Path(path) == run_user:
            raise PermissionError(13, "Permission denied")
        return real_scandir(path)

    monkeypatch.setattr(audit.os, "scandir", denied)
    hits = audit.scan_units([str(run_user)], NEEDLE)
    assert any(
        hit.get("status") and "NOT audited" in hit.get("text", "")
        for hit in hits
    ), hits


def test_cli_scans_run_user_runtime_units_when_xdg_runtime_dir_is_unset(
    tmp_path, monkeypatch, capsys
):
    monkeypatch.setenv("HOME", "/root")
    monkeypatch.delenv("XDG_RUNTIME_DIR", raising=False)
    home = tmp_path / "home"
    old = home / "oelala"
    (old / "app").mkdir(parents=True)
    run_user = tmp_path / "run" / "user"
    unit = _write(
        run_user / "1000" / "systemd" / "transient" / "old.service",
        f"[Service]\nWorkingDirectory={old}/app\n",
    )
    monkeypatch.setattr(audit, "USER_RUNTIME_ROOT", str(run_user))
    empty = tmp_path / "empty"
    empty.mkdir()
    real_scan_units = audit.scan_units

    def isolated_scan(dirs, needle):
        selected = [entry for entry in dirs if str(entry).startswith(str(run_user))]
        return real_scan_units(selected, needle)

    monkeypatch.setattr(audit, "scan_units", isolated_scan)
    code = audit.main([
        "--path", str(old), "--home", str(home), "--cron-dir", str(empty),
        "--proc-root", str(empty), "--repos-root", str(empty), "--no-crontab", "--json",
    ])
    report = json.loads(capsys.readouterr().out)

    assert code == 1, report
    assert any(
        not hit.get("status") and hit["file"] == str(unit)
        for hit in report["units"]
    ), report


def test_an_explicit_units_dir_still_replaces_the_run_user_defaults(
    tmp_path, monkeypatch, capsys
):
    monkeypatch.delenv("XDG_RUNTIME_DIR", raising=False)
    run_user = tmp_path / "run" / "user"
    _write(
        run_user / "1000" / "systemd" / "user" / "old.service",
        f"[Service]\nWorkingDirectory={NEEDLE}/app\n",
    )
    monkeypatch.setattr(audit, "USER_RUNTIME_ROOT", str(run_user))
    explicit = tmp_path / "explicit-units"
    explicit.mkdir()
    empty = tmp_path / "empty"
    empty.mkdir()
    real_scan_units = audit.scan_units

    def isolated_scan(dirs, needle):
        selected = [entry for entry in dirs if str(entry).startswith(str(tmp_path))]
        return real_scan_units(selected, needle)

    monkeypatch.setattr(audit, "scan_units", isolated_scan)
    code = audit.main([
        "--path", NEEDLE, "--home", str(empty), "--units-dir", str(explicit),
        "--cron-dir", str(empty), "--proc-root", str(empty), "--repos-root", str(empty),
        "--no-crontab", "--json",
    ])
    report = json.loads(capsys.readouterr().out)

    assert code == 0, report
    assert not any(
        hit["file"] == str(run_user / "1000" / "systemd" / "user" / "old.service")
        for hit in report["units"]
    ), report
