"""Legacy .egg-link editable-install pointers in pruned trees must be inspected (#353).

`setup.py develop` writes a `site-packages/<project>.egg-link` pointer whose first line names the
project checkout. Such files live inside pruned venv trees, so before the suffix check and repo
pointer inventory knew about `*.egg-link` a surviving venv could depend on the audited tree while
the gate exited 0.
"""

import json
import os
import subprocess
import sys
from pathlib import Path


SCRIPTS_DIR = Path(__file__).parent.parent / "scripts"
sys.path.insert(0, str(SCRIPTS_DIR))

import audit_legacy_references as audit  # noqa: E402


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
    _write(repo / ".gitignore", ".venv/\nvenv/\n")
    _git(repo, "add", ".gitignore")


def _run_cli(*args):
    return subprocess.run(
        [sys.executable, str(SCRIPTS_DIR / "audit_legacy_references.py"), *args],
        capture_output=True,
        text=True,
        timeout=120,
    )


def _cli_against_oldtree(tmp_path, *, path, home=None, repos_root=None):
    empty = tmp_path / "empty"
    empty.mkdir(exist_ok=True)
    return _run_cli(
        "--path",
        str(path),
        "--repos-root",
        str(repos_root or empty),
        "--units-dir",
        str(empty),
        "--cron-dir",
        str(empty),
        "--proc-root",
        str(empty),
        "--no-crontab",
        "--home",
        str(home or empty),
        "--json",
    )


def test_egg_link_in_pruned_venv_site_packages_is_reported(tmp_path):
    old = tmp_path / "old-checkout"
    old.mkdir()
    home = tmp_path / "home"
    site = home / "venvs" / "gpu" / "lib" / "python3.14" / "site-packages"
    egg_link = _write(site / "oelala.egg-link", f"{old}\n")

    hits = audit.scan_tree(home, str(old))

    assert any(
        not hit.get("status")
        and hit["file"] == str(egg_link)
        and hit["line"] == 1
        and str(old) in str(hit.get("text", ""))
        for hit in hits
    ), hits


def test_cli_reports_egg_link_in_venv_and_exits_nonzero(tmp_path):
    old = tmp_path / "old-checkout"
    old.mkdir()
    home = tmp_path / "home"
    site = home / "venvs" / "gpu" / "lib" / "python3.14" / "site-packages"
    egg_link = _write(site / "oelala.egg-link", f"{old}\n")

    completed = _cli_against_oldtree(tmp_path, path=old, home=home)
    report = json.loads(completed.stdout)

    assert completed.returncode == 1, (completed.returncode, report)
    assert any(
        not hit.get("status") and hit["file"] == str(egg_link) and hit["line"] == 1
        for hit in report["dotfiles"]
    ), report


def test_egg_link_relative_first_line_resolves_against_its_directory(tmp_path):
    old = tmp_path / "old-checkout"
    old.mkdir()
    home = tmp_path / "home"
    site = home / "venvs" / "gpu" / "lib" / "python3.14" / "site-packages"
    relative = os.path.relpath(old, site)
    assert str(old) not in relative
    egg_link = _write(site / "oelala.egg-link", f"{relative}\n")

    hits = audit.scan_tree(home, str(old))

    assert any(
        not hit.get("status")
        and hit["file"] == str(egg_link)
        and hit["line"] == 1
        and str(old) in str(hit.get("text", ""))
        for hit in hits
    ), hits


def test_pointer_path_values_treats_only_the_first_egg_link_line_as_a_path(tmp_path):
    egg_link = tmp_path / "pkg.egg-link"

    assert audit._pointer_path_values(egg_link, "../src") == ["../src"]
    assert audit._pointer_path_values(egg_link, "../src", line_number=1) == ["../src"]
    assert audit._pointer_path_values(egg_link, "src", line_number=2) == []
    assert audit._pointer_path_values(egg_link, "", line_number=1) == []


def test_egg_link_first_line_symlink_alias_into_audited_tree_is_reported(tmp_path):
    old = tmp_path / "old-checkout"
    old.mkdir()
    active = tmp_path / "opt" / "active"
    active.parent.mkdir()
    active.symlink_to(old, target_is_directory=True)
    home = tmp_path / "home"
    site = home / ".venv" / "lib" / "python3.14" / "site-packages"
    egg_link = _write(site / "oelala.egg-link", f"{active}/src\n")

    hits = audit.scan_tree(home, str(old))

    assert any(
        not hit.get("status") and hit["file"] == str(egg_link) and hit["line"] == 1
        for hit in hits
    ), hits


def test_egg_link_tilde_first_line_uses_audited_home_when_process_home_is_root(
    tmp_path, monkeypatch, capsys
):
    monkeypatch.setenv("HOME", "/root")
    home = tmp_path / "home"
    old = home / "oelala"
    old.mkdir(parents=True)
    (home / "active").symlink_to(old, target_is_directory=True)
    site = home / "venvs" / "gpu" / "lib" / "python3.14" / "site-packages"
    egg_link = _write(site / "oelala.egg-link", "~/active/src\n")
    empty = tmp_path / "empty"
    empty.mkdir()

    code = audit.main(
        [
            "--path",
            str(old),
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
        ]
    )
    report = json.loads(capsys.readouterr().out)

    assert code == 1, report
    assert any(
        not hit.get("status") and hit["file"] == str(egg_link) and hit["line"] == 1
        for hit in report["dotfiles"]
    ), report


def test_egg_link_pointing_elsewhere_is_not_reported(tmp_path):
    old = tmp_path / "old-checkout"
    old.mkdir()
    other = tmp_path / "other-project"
    other.mkdir()
    home = tmp_path / "home"
    site = home / "venvs" / "gpu" / "lib" / "python3.14" / "site-packages"
    egg_link = _write(site / "other.egg-link", f"{other}\n")

    hits = audit.scan_tree(home, str(old))

    assert not any(hit.get("file") == str(egg_link) for hit in hits), hits

    completed = _cli_against_oldtree(tmp_path, path=old, home=home)
    report = json.loads(completed.stdout)
    assert completed.returncode == 0, (completed.returncode, report)
    assert not any(
        not hit.get("status") and hit["file"] == str(egg_link)
        for hit in report["dotfiles"]
    ), report


def test_empty_egg_link_is_not_a_hit(tmp_path):
    old = tmp_path / "old-checkout"
    old.mkdir()
    home = tmp_path / "home"
    site = home / "venvs" / "gpu" / "lib" / "python3.14" / "site-packages"
    egg_link = _write(site / "empty.egg-link", "")

    hits = audit.scan_tree(home, str(old))

    assert not any(hit.get("file") == str(egg_link) for hit in hits), hits
    assert audit._scan_pointer_file(egg_link, str(old)) == []


def test_egg_link_multiple_lines_scan_literals_but_only_first_line_is_a_path_value(
    tmp_path,
):
    old = tmp_path / "old-checkout"
    old.mkdir()
    other = tmp_path / "other-project"
    other.mkdir()
    home = tmp_path / "home"
    site = home / "venvs" / "gpu" / "lib" / "python3.14" / "site-packages"
    relative = os.path.relpath(old, site)
    relative_second = _write(
        site / "second-relative.egg-link", f"{other}\n{relative}\n"
    )
    literal_second = _write(site / "second-literal.egg-link", f"{other}\n{old}\n")

    hits = audit.scan_tree(home, str(old))

    assert not any(hit.get("file") == str(relative_second) for hit in hits), hits
    assert any(
        not hit.get("status")
        and hit["file"] == str(literal_second)
        and hit["line"] == 2
        for hit in hits
    ), hits


def test_egg_link_crlf_first_line_resolves_cleanly(tmp_path):
    old = tmp_path / "old-checkout"
    old.mkdir()
    home = tmp_path / "home"
    site = home / "venvs" / "gpu" / "lib" / "python3.14" / "site-packages"
    egg_link = site / "oelala.egg-link"
    relative = os.path.relpath(old, site)
    egg_link.parent.mkdir(parents=True, exist_ok=True)
    egg_link.write_bytes(f"{relative}\r\nsrc\r\n".encode())

    hits = audit.scan_tree(home, str(old))

    assert any(
        not hit.get("status")
        and hit["file"] == str(egg_link)
        and hit["line"] == 1
        and str(old) in str(hit.get("text", ""))
        for hit in hits
    ), hits


def test_non_pointer_files_mentioning_egg_link_are_not_treated_as_pointers(tmp_path):
    old = tmp_path / "old-checkout"
    old.mkdir()
    home = tmp_path / "home"
    docs = home / "docs"
    relative = os.path.relpath(old, docs)
    near = _write(docs / "pkg.egg-link.txt", f"{relative}\n")
    notes = _write(
        docs / "notes.txt",
        "setup.py develop writes site-packages/pkg.egg-link pointers\n",
    )

    assert not audit._is_pointer_filename("notes.txt")
    assert not audit._is_pointer_filename("pkg.egg-link.txt")
    assert audit._is_pointer_filename("pkg.egg-link")

    hits = audit.scan_tree(home, str(old))

    assert not any(hit.get("file") == str(near) for hit in hits), hits
    assert not any(hit.get("file") == str(notes) for hit in hits), hits


def test_deep_egg_link_inside_repo_pointer_directory_is_inventoried_and_reported(
    tmp_path,
):
    old = tmp_path / "old-checkout"
    old.mkdir()
    repos = tmp_path / "repos"
    repo = _repo_with_commit(repos / "consumer")
    _ignore_venvs(repo)
    egg_link = _write(
        repo
        / ".venv"
        / "lib"
        / "python3.12"
        / "site-packages"
        / "pkg"
        / "tools"
        / "oelala.egg-link",
        f"{old}\n",
    )
    relative = ".venv/lib/python3.12/site-packages/pkg/tools/oelala.egg-link"

    listed, listing_hits = audit._repo_pointer_paths(repo)

    assert listing_hits == []
    assert listed is not None and relative in listed, listed

    hits = audit.scan_repos(repos, str(old))

    assert any(
        not hit.get("status")
        and hit.get("file") == str(egg_link)
        and hit.get("line") == 1
        and str(old) in str(hit.get("text", ""))
        for hit in hits
    ), hits


def test_deep_egg_links_in_nested_pointer_directories_are_reported(tmp_path):
    old = tmp_path / "old-checkout"
    old.mkdir()
    repos = tmp_path / "repos"
    repo = _repo_with_commit(repos / "consumer")
    nested = _write(
        repo
        / "apps"
        / "worker"
        / "venv"
        / "lib"
        / "python3.11"
        / "site-packages"
        / "pkg"
        / "deep"
        / "oelala.egg-link",
        f"{old}\n",
    )
    direct = _write(
        repo / "venv" / "lib" / "python3.12" / "site-packages" / "x.egg-link",
        f"{old}\n",
    )

    hits = audit.scan_repos(repos, str(old))

    for egg_link in (nested, direct):
        assert any(
            not hit.get("status")
            and hit.get("file") == str(egg_link)
            and hit.get("line") == 1
            for hit in hits
        ), (egg_link, hits)


def test_repo_root_tracked_egg_link_relative_first_line_is_resolved(tmp_path):
    old = tmp_path / "old-checkout"
    old.mkdir()
    repos = tmp_path / "repos"
    repo = _repo_with_commit(repos / "consumer")
    (repo / "active").symlink_to(old, target_is_directory=True)
    egg_link = _write(repo / "local.egg-link", "active/src\n")
    _git(repo, "add", "local.egg-link")
    _git(repo, "commit", "-qm", "egg link")

    listed, listing_hits = audit._repo_pointer_paths(repo)
    hits = audit.scan_repos(repos, str(old))

    assert listing_hits == []
    assert listed is not None and "local.egg-link" in listed, listed
    assert any(
        not hit.get("status") and hit["file"] == str(egg_link) and hit["line"] == 1
        for hit in hits
    ), hits


def test_egg_links_inside_pruned_vendor_directories_stay_excluded(tmp_path):
    old = tmp_path / "old-checkout"
    old.mkdir()
    repos = tmp_path / "repos"
    repo = _repo_with_commit(repos / "consumer")
    egg_link = _write(
        repo
        / "node_modules"
        / "pkg"
        / ".venv"
        / "lib"
        / "python3.12"
        / "site-packages"
        / "x.egg-link",
        f"{old}\n",
    )

    listed, listing_hits = audit._repo_pointer_paths(repo)
    hits = audit.scan_repos(repos, str(old))

    assert listing_hits == []
    assert listed == [], listed
    assert not any(hit.get("file") == str(egg_link) for hit in hits), hits


def test_deep_egg_links_share_the_pointer_budget_while_plain_files_do_not(
    tmp_path, monkeypatch
):
    old = tmp_path / "old-checkout"
    old.mkdir()
    repos = tmp_path / "repos"
    repo = _repo_with_commit(repos / "consumer")
    _ignore_venvs(repo)
    site = repo / ".venv" / "lib" / "python3.12" / "site-packages" / "pkg"
    for index in range(12):
        _write(site / f"module_{index:02d}.py", "pass\n")
    egg_link = _write(site / "tools" / "oelala.egg-link", f"{old}\n")
    monkeypatch.setattr(audit, "MAX_POINTER_ENTRIES", 3)

    hits = audit.scan_repos(repos, str(old))

    assert any(
        not hit.get("status")
        and hit.get("file") == str(egg_link)
        and hit.get("line") == 1
        for hit in hits
    ), hits
    assert not any(
        hit.get("status") and "pointer entries" in str(hit.get("text", ""))
        for hit in hits
    ), hits

    for index in range(4):
        _write(site / "tools" / f"extra-{index}.egg-link", f"{old}\n")
    overflow_hits = audit.scan_repos(repos, str(old))

    assert any(
        hit.get("status") and "pointer entries" in str(hit.get("text", ""))
        for hit in overflow_hits
    ), overflow_hits


def test_cli_finds_a_deep_repo_egg_link(tmp_path):
    old = tmp_path / "old-checkout"
    old.mkdir()
    repos = tmp_path / "repos"
    repo = _repo_with_commit(repos / "consumer")
    _ignore_venvs(repo)
    egg_link = _write(
        repo
        / ".venv"
        / "lib"
        / "python3.12"
        / "site-packages"
        / "pkg"
        / "tools"
        / "oelala.egg-link",
        f"{old}\n",
    )

    completed = _cli_against_oldtree(tmp_path, path=old, repos_root=repos)
    report = json.loads(completed.stdout)

    assert completed.returncode == 1, (completed.returncode, report)
    assert any(
        not hit.get("status") and hit["file"] == str(egg_link) and hit["line"] == 1
        for hit in report["repos"]
    ), report
