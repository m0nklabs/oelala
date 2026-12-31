"""Git ref metadata walks must not vendor-prune ref namespaces (#344).

`_scan_tree()` pruned any directory named in `SKIP_DIR_NAMES` and recorded only a policy count.
Branch namespaces routinely collide with those names (`build/x`, `models/x`, `dist/x`,
`checkpoints/x` are plausible in an ML repo), so a symlinked loose ref inside one was skipped
and the CLI could exit 0 with only a `pruned` entry. `scan_git_refs()` now opts out of the vendor
prune; ordinary tree walks keep it.
"""

import json
import subprocess
import sys
from pathlib import Path

import pytest


SCRIPTS_DIR = Path(__file__).parent.parent / "scripts"
sys.path.insert(0, str(SCRIPTS_DIR))

import audit_legacy_references as audit  # noqa: E402

NEEDLE = "/srv/old-checkout"


def _write(path: Path, text: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    return path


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


def _run_cli(*args):
    return subprocess.run(
        [sys.executable, str(SCRIPTS_DIR / "audit_legacy_references.py"), *args],
        capture_output=True,
        text=True,
        timeout=120,
    )


def _cli_against_oldtree(tmp_path, *, path, repos_root):
    empty = tmp_path / "empty"
    empty.mkdir(exist_ok=True)
    return _run_cli(
        "--path",
        str(path),
        "--repos-root",
        str(repos_root),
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


@pytest.mark.parametrize(
    "namespace", ["build", "models", "dist", "checkpoints", "node_modules"]
)
def test_a_symlinked_ref_in_a_skip_named_namespace_is_reported(tmp_path, namespace):
    """A loose ref under refs/heads/build/... used to be pruned as a vendor directory."""
    oldtree = tmp_path / "oldtree"
    target = _write(oldtree / "refs" / "main", "ref: refs/heads/main\n")
    clone = _repo_with_commit(tmp_path / "survivor")
    link = clone / ".git" / "refs" / "heads" / namespace / "feature" / "main"
    link.parent.mkdir(parents=True, exist_ok=True)
    link.symlink_to(target)

    hits = audit.scan_git_refs(clone, str(oldtree))

    link_hits = [hit for hit in hits if hit["file"] == str(link)]
    assert len(link_hits) == 1, hits
    assert f"symlink -> {target}" in link_hits[0]["text"], link_hits


def test_cli_reports_a_symlinked_ref_in_a_skip_named_namespace(tmp_path):
    """The gate must exit 1 with the ref as a finding, not exit 0 with only a policy prune."""
    oldtree = tmp_path / "oldtree"
    target = _write(oldtree / "refs" / "main", "ref: refs/heads/main\n")
    clone = _repo_with_commit(tmp_path / "survivor")
    link = clone / ".git" / "refs" / "heads" / "build" / "main"
    link.parent.mkdir(parents=True, exist_ok=True)
    link.symlink_to(target)

    completed = _cli_against_oldtree(tmp_path, path=oldtree, repos_root=tmp_path)
    report = json.loads(completed.stdout)

    assert completed.returncode == 1, (completed.returncode, report)
    assert report["total"] >= 1, report
    reported = [hit for hit in report["repos"] if hit["file"] == str(link)]
    assert len(reported) == 1, report["repos"]
    assert not report["pruned"], report["pruned"]


def test_a_plain_symlinked_ref_under_heads_is_still_reported_once(tmp_path):
    """Existing ref behavior: the ref link is judged once, not duplicated by scan_file."""
    oldtree = tmp_path / "oldtree"
    target = _write(oldtree / "refs" / "main", "ref: refs/heads/main\n")
    clone = _repo_with_commit(tmp_path / "survivor")
    heads = clone / ".git" / "refs" / "heads"
    for entry in list(heads.iterdir()):
        entry.unlink()
    link = heads / "main"
    link.symlink_to(target)

    hits = audit.scan_git_refs(clone, str(oldtree))

    link_hits = [hit for hit in hits if hit["file"] == str(link)]
    assert len(link_hits) == 1, hits
    assert f"symlink -> {target}" in link_hits[0]["text"], link_hits


def test_a_linked_ref_namespace_directory_is_not_silently_pruned(tmp_path):
    """A linked namespace directory itself must surface as a status note, not a policy prune."""
    oldtree = tmp_path / "oldtree"
    (oldtree / "refs").mkdir(parents=True)
    external = tmp_path / "external-build"
    external.mkdir()
    clone = _repo_with_commit(tmp_path / "survivor")
    namespace = clone / ".git" / "refs" / "heads" / "build"
    namespace.symlink_to(external, target_is_directory=True)

    hits = audit.scan_git_refs(clone, str(oldtree))

    status_hits = [hit for hit in hits if hit["file"] == str(namespace)]
    assert len(status_hits) == 1, hits
    assert status_hits[0].get("status") is True, status_hits
    assert "linked directory not traversed" in status_hits[0]["text"], status_hits
    assert not any(hit.get("policy") for hit in hits), hits

    completed = _cli_against_oldtree(tmp_path, path=oldtree, repos_root=tmp_path)
    report = json.loads(completed.stdout)

    assert completed.returncode == 6, (completed.returncode, report)
    assert any(hit["file"] == str(namespace) for hit in report.get("notes", [])), (
        report["notes"]
    )


def test_skip_dir_names_pruning_remains_the_default_for_tree_walks(tmp_path):
    """The opt-out is scoped to metadata walks; ordinary _scan_tree pruning is unchanged."""
    tree = tmp_path / "tree"
    _write(tree / "build" / "notes.txt", f"{NEEDLE}/bin/app\n")

    hits = audit._scan_tree(tree, NEEDLE)

    assert any(hit.get("policy") and "pruned" in hit["file"] for hit in hits), hits
    assert not any(hit["file"].endswith("notes.txt") for hit in hits), hits


def test_prune_false_audits_vendor_named_directories(tmp_path):
    """prune=False walks a vendor-named directory and reports what it contains."""
    tree = tmp_path / "tree"
    target = _write(tree / "build" / "notes.txt", f"{NEEDLE}/bin/app\n")

    hits = audit._scan_tree(tree, NEEDLE, prune=False)

    assert any(hit["file"] == str(target) for hit in hits), hits
    assert not any(hit.get("policy") for hit in hits), hits
