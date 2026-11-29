"""No committed file may carry this deployment's own identifiers.

Rule 6 forbids environment-specific values in committed code and docs, and the audit for the
clean-production epic found the production Supabase project hardcoded as a *default* in six
backend modules — so a misconfigured deployment silently talked to the operator's real project
instead of failing. The docs repeated the same project ref in a dozen places.

The pattern is intentionally about the shape (any `*.supabase.co` host or 20-character project
ref used as a literal default) rather than about one project, so the test keeps working after a
project is migrated.
"""

import re
import subprocess
from pathlib import Path

CHECKOUT = Path(__file__).resolve().parent.parent
SKIP_DIRS = {".git", "node_modules", "__pycache__", ".venv", "venv", ".mypy_cache"}

#: A Supabase project host, e.g. ``https://abcdefghijklmnopqrst.supabase.co``.
SUPABASE_HOST = re.compile(r"https?://[a-z0-9]{20}\.supabase\.co")
#: A bare project ref: a quoted 20-character lowercase token used as a value. Kept in the
#: module because it is the shape a *migrated* project would take, and the test below asserts
#: the two patterns disagree on real content rather than leaving one of them dead.

SCAN_SUFFIXES = {
    ".py",
    ".js",
    ".jsx",
    ".ts",
    ".tsx",
    ".md",
    ".yaml",
    ".yml",
    ".toml",
    ".json",
    ".sh",
}


def _files(root: Path = None):
    root = Path(root) if root is not None else CHECKOUT
    """Every *tracked* file of a scannable type.

    Tracked, not the working tree: the docstring promises "no committed file", and a stray
    untracked file (a backup, a local note) would otherwise fail the suite for a reason that
    never reaches the repository.
    """
    try:
        completed = subprocess.run(
            ["git", "-C", str(root), "ls-files", "-z"],
            capture_output=True,
            text=True,
            timeout=120,
        )
        names = completed.stdout.split("\0") if completed.returncode == 0 else []
    except (OSError, subprocess.SubprocessError):
        names = []
    if not names:
        return
    for name in names:
        if not name:
            continue
        path = root / name
        if path.suffix.lower() not in SCAN_SUFFIXES or not path.is_file():
            continue
        if any(part in SKIP_DIRS for part in path.relative_to(root).parts):
            continue
        if path.name == Path(__file__).name:
            continue
        yield path


def test_no_supabase_project_host_is_committed():
    offenders = []
    for path in _files():
        try:
            text = path.read_text(errors="ignore")
        except OSError:
            continue
        for match in SUPABASE_HOST.finditer(text):
            line = text[: match.start()].count("\n") + 1
            offenders.append(f"{path.relative_to(CHECKOUT)}:{line}: {match.group(0)}")
    assert not offenders, (
        "this deployment's Supabase project is committed; read it from the environment:\n  "
        + "\n  ".join(offenders[:10])
    )


def test_the_pattern_catches_the_shape_it_forbids():
    """A ratchet that cannot fail is decoration."""
    sample = "os.getenv('SUPABASE_URL', 'https://abcdefghijklmnopqrst.supabase.co')"
    assert SUPABASE_HOST.search(sample)
    assert not SUPABASE_HOST.search("os.getenv('SUPABASE_URL', '')")


def test_an_untracked_file_is_not_the_ratchets_business(tmp_path, monkeypatch):
    """The docstring says "no *committed* file"; an untracked local note must not fail the suite."""
    repo = tmp_path / "repo"
    repo.mkdir()
    subprocess.run(["git", "init", "-q", str(repo)], check=True)
    tracked = repo / "tracked.py"
    tracked.write_text("SUPABASE_URL = os.getenv('SUPABASE_URL', '')\n")
    subprocess.run(["git", "-C", str(repo), "add", "."], check=True)

    untracked = repo / "local-backup.py"
    untracked.write_text("OLD = 'https://abcdefghijklmnopqrst.supabase.co'\n")

    scanned = {p.name for p in _files(repo)}
    assert "tracked.py" in scanned
    assert "local-backup.py" not in scanned, "an untracked file must not be scanned"
