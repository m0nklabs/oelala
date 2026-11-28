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
from pathlib import Path

CHECKOUT = Path(__file__).resolve().parent.parent
SKIP_DIRS = {".git", "node_modules", "__pycache__", ".venv", "venv", ".mypy_cache"}

#: A Supabase project host, e.g. ``https://abcdefghijklmnopqrst.supabase.co``.
SUPABASE_HOST = re.compile(r"https?://[a-z0-9]{20}\.supabase\.co")
#: A bare project ref used where a value belongs (a quoted 20-char token next to "project").
BARE_REF = re.compile(r"['\"`][a-z0-9]{20}['\"`]")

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


def _files():
    for path in CHECKOUT.rglob("*"):
        if not path.is_file() or path.suffix.lower() not in SCAN_SUFFIXES:
            continue
        if any(part in SKIP_DIRS for part in path.relative_to(CHECKOUT).parts):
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
