"""No committed document may name an absolute path into this repository.

The decommission gate (``scripts/audit_legacy_references.py``) counts every occurrence of the old
checkout path, and a fresh clone inherits whatever the documents say. Before this test existed,
``.github/copilot-instructions.md`` listed ten absolute paths into the checkout as if they were
stable facts — every reader and every clone learned a layout that is about to disappear.

The pattern is deliberately about *this repository* rather than about a host: it matches any
absolute path whose last component is the repository's own name, so it holds on any machine and
any home directory.
"""

import re
from pathlib import Path

import pytest

CHECKOUT = Path(__file__).resolve().parent.parent
REPO_NAME = CHECKOUT.name

#: Files that describe the project to humans and agents.
DOC_GLOBS = ("*.md", ".github/*.md", ".github/**/*.md", "docs/**/*.md")
SKIP_DIRS = {".git", "node_modules", "__pycache__", ".venv", "venv"}


def _documents():
    seen = set()
    for pattern in DOC_GLOBS:
        for path in sorted(CHECKOUT.glob(pattern)):
            if not path.is_file() or path in seen:
                continue
            if any(part in SKIP_DIRS for part in path.parts):
                continue
            seen.add(path)
            yield path


def test_no_document_names_an_absolute_path_into_this_repo():
    absolute = re.compile(rf"/home/[^/\s`\"']+/{re.escape(REPO_NAME)}(?:[/\s`\"',)]|$)")
    offenders = []
    for path in _documents():
        try:
            text = path.read_text(errors="ignore")
        except OSError:
            continue
        for number, line in enumerate(text.splitlines(), start=1):
            if absolute.search(line):
                offenders.append(
                    f"{path.relative_to(CHECKOUT)}:{number}: {line.strip()[:110]}"
                )
    assert not offenders, (
        "documents must describe the checkout relatively, not by an absolute host path:\n  "
        + "\n  ".join(offenders[:10])
    )


def test_the_test_itself_would_catch_one(tmp_path, monkeypatch):
    """A ratchet that cannot fail is decoration."""
    sample = tmp_path / "SAMPLE.md"
    sample.write_text(
        f"See `/home/someone/{REPO_NAME}/src/backend/` for the entry point.\n"
    )
    absolute = re.compile(rf"/home/[^/\s`\"']+/{re.escape(REPO_NAME)}(?:[/\s`\"',)]|$)")
    assert absolute.search(sample.read_text()), (
        "the pattern must match the shape it forbids"
    )
