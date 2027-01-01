"""Deep symlinks inside repository pointer directories must be inventoried (#358).

`_repo_pointer_paths()` asked git only for pointer filenames at any depth and entries one or
two components below a `POINTER_DIR_NAMES` directory. A real, non-symlinked `.venv` or
`site-packages` directory is not listed by `git ls-files` itself, so a symlink deeper in that
tree — e.g. `.venv/lib/python3.x/site-packages/pkg/tools/link -> /srv/old/data` — was never a
pointer candidate, while the `git grep` and symlink passes exclude the whole vendor tree. The
gate could exit 0 while deleting the audited tree broke that link. The repo pass now
inventories every entry below a pointer directory and lets the shared pointer filter and
budget discard plain entries; the home scan already walks the whole pointer tree.
"""

import json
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


def _ignore_venvs(repo: Path) -> None:
    _write(repo / ".gitignore", ".venv/\n.venv-backend/\nvenv/\n")
    _git(repo, "add", ".gitignore")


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


def test_a_deep_symlink_inside_a_repo_pointer_directory_is_reported(tmp_path):
    old = tmp_path / "old-checkout"
    old.mkdir()
    _write(old / "data", "payload\n")
    repos = tmp_path / "repos"
    repo = _repo_with_commit(repos / "consumer")
    _ignore_venvs(repo)
    deep = repo / ".venv" / "lib" / "python3.12" / "site-packages" / "pkg" / "tools"
    link = deep / "link"
    deep.mkdir(parents=True)
    link.symlink_to(old / "data")

    listed, listing_hits = audit._repo_pointer_paths(repo)
    relative = ".venv/lib/python3.12/site-packages/pkg/tools/link"

    assert listing_hits == []
    assert listed is not None and relative in listed, listed

    hits = audit.scan_repos(repos, str(old))
    link_hits = [hit for hit in hits if hit.get("file") == str(link)]

    assert link_hits, hits
    assert any(
        not hit.get("status")
        and hit.get("line") == 0
        and str(old) in str(hit.get("text", ""))
        for hit in link_hits
    ), link_hits


def test_a_deep_directory_symlink_inside_a_repo_pointer_tree_is_reported(tmp_path):
    old = tmp_path / "old-checkout"
    _write(old / "package" / "module.py", "x = 1\n")
    repos = tmp_path / "repos"
    repo = _repo_with_commit(repos / "consumer")
    _ignore_venvs(repo)
    link = (
        repo
        / ".venv"
        / "lib"
        / "python3.12"
        / "site-packages"
        / "pkg"
        / "tools"
        / "package"
    )
    link.parent.mkdir(parents=True)
    link.symlink_to(old / "package", target_is_directory=True)

    hits = audit.scan_repos(repos, str(old))

    link_hits = [hit for hit in hits if hit.get("file") == str(link)]
    assert link_hits, hits
    assert any(not hit.get("status") and hit.get("line") == 0 for hit in link_hits), (
        link_hits
    )


def test_deep_plain_files_and_unrelated_symlinks_inside_pointer_dirs_stay_unreported(
    tmp_path,
):
    old = tmp_path / "old-checkout"
    (old / "data").mkdir(parents=True)
    elsewhere = tmp_path / "elsewhere"
    _write(elsewhere / "handler.py", "OK = True\n")
    repos = tmp_path / "repos"
    repo = _repo_with_commit(repos / "consumer")
    _ignore_venvs(repo)
    site = repo / ".venv" / "lib" / "python3.12" / "site-packages" / "pkg" / "tools"
    plain = _write(site / "notes.txt", f"old tree was {old}/data\n")
    python_link = site / "python"
    python_link.symlink_to(elsewhere / "handler.py")

    hits = audit.scan_repos(repos, str(old))

    assert not any(hit.get("file") == str(plain) for hit in hits), hits
    assert not any(hit.get("file") == str(python_link) for hit in hits), hits


def test_deep_links_and_files_outside_pointer_dirs_keep_their_line_semantics(tmp_path):
    old = tmp_path / "old-checkout"
    old.mkdir()
    _write(old / "data.txt", "x\n")
    repos = tmp_path / "repos"
    repo = _repo_with_commit(repos / "consumer")
    tree = repo / "tools" / "a" / "b" / "c" / "d"
    tree.mkdir(parents=True)
    link = tree / "link"
    link.symlink_to(old / "data.txt")
    note = _write(tree / "notes.md", f"first line\nold tree: {old}\n")

    hits = audit.scan_repos(repos, str(old))

    assert any(
        not hit.get("status") and hit["file"] == str(link) and hit["line"] == 0
        for hit in hits
    ), hits
    assert any(
        not hit.get("status")
        and hit["file"] == str(note)
        and hit["line"] == 2
        and hit["text"].startswith("old tree:")
        for hit in hits
    ), hits


def test_deep_symlinks_in_nested_pointer_directories_are_reported(tmp_path):
    old = tmp_path / "old-checkout"
    old.mkdir()
    _write(old / "data", "x\n")
    repos = tmp_path / "repos"
    repo = _repo_with_commit(repos / "consumer")
    _ignore_venvs(repo)
    nested_venv_link = (
        repo
        / "apps"
        / "worker"
        / "venv"
        / "lib"
        / "python3.11"
        / "site-packages"
        / "pkg"
        / "deep"
        / "link"
    )
    nested_venv_link.parent.mkdir(parents=True)
    nested_venv_link.symlink_to(old / "data")
    site_link = (
        repo
        / ".venv-backend"
        / "lib"
        / "python3.12"
        / "site-packages"
        / "pkg"
        / "tools"
        / "link"
    )
    site_link.parent.mkdir(parents=True)
    site_link.symlink_to(old / "data")

    hits = audit.scan_repos(repos, str(old))

    for link in (nested_venv_link, site_link):
        assert any(
            not hit.get("status") and hit["file"] == str(link) and hit["line"] == 0
            for hit in hits
        ), (link, hits)


def test_deep_symlinks_inside_pruned_vendor_directories_stay_excluded(tmp_path):
    old = tmp_path / "old-checkout"
    old.mkdir()
    _write(old / "data", "x\n")
    repos = tmp_path / "repos"
    repo = _repo_with_commit(repos / "consumer")
    link = (
        repo
        / "node_modules"
        / "pkg"
        / ".venv"
        / "lib"
        / "python3.12"
        / "site-packages"
        / "deep"
        / "link"
    )
    link.parent.mkdir(parents=True)
    link.symlink_to(old / "data")

    listed, listing_hits = audit._repo_pointer_paths(repo)
    hits = audit.scan_repos(repos, str(old))

    assert listing_hits == []
    assert listed == [], listed
    assert not any(hit.get("file") == str(link) for hit in hits), hits


def test_deep_pointer_entries_share_the_pointer_budget_and_plain_files_do_not_count(
    tmp_path, monkeypatch
):
    old = tmp_path / "old-checkout"
    old.mkdir()
    _write(old / "data", "x\n")
    repos = tmp_path / "repos"
    repo = _repo_with_commit(repos / "consumer")
    _ignore_venvs(repo)
    site = repo / ".venv" / "lib" / "python3.12" / "site-packages" / "pkg"
    for index in range(12):
        _write(site / f"module_{index:02d}.py", "pass\n")
    link = site / "tools" / "link"
    link.parent.mkdir(parents=True)
    link.symlink_to(old / "data")
    monkeypatch.setattr(audit, "MAX_POINTER_ENTRIES", 3)

    hits = audit.scan_repos(repos, str(old))

    assert any(
        not hit.get("status") and hit["file"] == str(link) and hit["line"] == 0
        for hit in hits
    ), hits
    assert not any(
        hit.get("status") and "pointer entries" in str(hit.get("text", ""))
        for hit in hits
    ), hits

    for index in range(4):
        (site / "tools" / f"extra-{index}.link").symlink_to(old / "data")
    overflow_hits = audit.scan_repos(repos, str(old))

    assert any(
        hit.get("status") and "pointer entries" in str(hit.get("text", ""))
        for hit in overflow_hits
    ), overflow_hits


def test_a_deep_dangling_symlink_inside_a_repo_pointer_dir_is_reported_not_audited(
    tmp_path,
):
    old = tmp_path / "old-checkout"
    old.mkdir()
    repos = tmp_path / "repos"
    repo = _repo_with_commit(repos / "consumer")
    _ignore_venvs(repo)
    link = (
        repo
        / ".venv"
        / "lib"
        / "python3.12"
        / "site-packages"
        / "pkg"
        / "tools"
        / "gone"
    )
    link.parent.mkdir(parents=True)
    link.symlink_to(old / "missing")

    hits = audit.scan_repos(repos, str(old))

    link_hits = [hit for hit in hits if hit.get("file") == str(link)]
    assert any(not hit.get("status") and hit.get("line") == 0 for hit in link_hits), (
        link_hits
    )
    assert any(
        hit.get("status") and "does not exist; NOT audited" in str(hit.get("text", ""))
        for hit in link_hits
    ), link_hits


def test_cli_finds_a_deep_repo_pointer_symlink(tmp_path):
    old = tmp_path / "old-checkout"
    old.mkdir()
    _write(old / "data", "x\n")
    repos = tmp_path / "repos"
    repo = _repo_with_commit(repos / "consumer")
    _ignore_venvs(repo)
    link = (
        repo
        / ".venv"
        / "lib"
        / "python3.12"
        / "site-packages"
        / "pkg"
        / "tools"
        / "link"
    )
    link.parent.mkdir(parents=True)
    link.symlink_to(old / "data")

    completed = _cli_against_oldtree(tmp_path, path=old, repos_root=repos)
    report = json.loads(completed.stdout)

    assert completed.returncode == 1, (completed.returncode, report)
    assert any(
        not hit.get("status") and hit["file"] == str(link) and hit["line"] == 0
        for hit in report["repos"]
    ), report
