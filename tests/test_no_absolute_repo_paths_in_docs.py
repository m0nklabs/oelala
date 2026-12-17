"""No committed document may name an absolute path into this repository.

The decommission gate (``scripts/audit_legacy_references.py``) counts every occurrence of the old
checkout path, and a fresh clone inherits whatever the documents say. Before this test existed,
``.github/copilot-instructions.md`` listed ten absolute paths into the checkout as if they were
stable facts — every reader and every clone learned a layout that is about to disappear.

The pattern matches any *absolute* path whose final component is this repository's own name, so it
holds on any machine: ``/home/x/<repo>``, ``/srv/<repo>`` and ``/Users/x/<repo>`` all fail.
"""

import re
import subprocess
from pathlib import Path

CHECKOUT = Path(__file__).resolve().parent.parent


def _repo_name(checkout: Path) -> str:
    """The repository's name, from its remote — not from the directory it happens to sit in.

    A worktree can be called anything (`oelala-loop`), so using the directory name made the scan
    search for the wrong string.
    """
    try:
        completed = subprocess.run(
            ["git", "-C", str(checkout), "remote", "get-url", "origin"],
            capture_output=True,
            text=True,
            timeout=30,
        )
        if completed.returncode == 0:
            remote = completed.stdout.strip().rstrip("/")
            # SCP-style remotes (`git@host:oelala.git`, `host:owner/repo.git`) have no scheme and
            # no slash before a bare repository name; without stripping the host the name became
            # `git@host:oelala` and the scan searched for a string that never appears in a path.
            if "://" not in remote and ":" in remote:
                remote = remote.rsplit(":", 1)[-1]
            name = remote.rsplit("/", 1)[-1]
            return name[:-4] if name.endswith(".git") else name
    except (OSError, subprocess.SubprocessError) as exc:
        raise RuntimeError(
            f"cannot determine the repository name for {checkout}: {exc} — scanning for the "
            "wrong name would pass without testing anything"
        ) from exc
    raise RuntimeError(
        f"cannot determine the repository name for {checkout}: no usable git remote. A wrong "
        "name makes this ratchet decoration, so it refuses to run rather than guess"
    )


REPO_NAME = _repo_name(CHECKOUT)

#: Every tree that holds documents a reader or an agent may follow.
DOC_GLOBS = (
    "*.md",
    ".github/**/*.md",
    "docs/**/*.md",
    "changelog/**/*.md",
    "scripts/**/*.md",
    "tests/**/*.md",
    "src/**/*.md",
)

#: Vendored or generated trees never belong in this scan.
SKIP_DIRS = {
    ".git",
    "node_modules",
    "__pycache__",
    ".venv",
    "venv",
    "external",
    "dist",
    "build",
}

#: Illustrative paths that are generic by construction, not a description of a machine:
#: `/path/to/...`, `/home/<user>/...` and the hosted-runner path `/home/runner/work/...`.
GENERIC = re.compile(r"^/(?:path/to/|home/(?:<[^>]+>|runner/work)/)")

#: A URL, stripped before scanning.
URL = re.compile(r"https?://\S+")


#: Directory names that say nothing about which project lives in them.
GENERIC_DIR_NAMES = {
    "src",
    "source",
    "code",
    "repo",
    "repository",
    "checkout",
    "clone",
    "work",
    "workspace",
    "project",
    "projects",
    "app",
    "build",
    "tmp",
    "temp",
    "main",
    "master",
    "git",
}


#: Directory-name suffixes that name another checkout of this repository rather than a sibling
#: service: `oelala-prd` is the deployment checkout and `oelala-loop` the loop worktree, while
#: `oelala-storage` and `oelala-storage-data` belong to a separate service.
CHECKOUT_ALIAS_SUFFIXES = ("-prd", "-loop")


#: An absolute path whose last component is this repository's name. A preceding `>`
#: means the path continues a placeholder such as `<user>`, i.e. it is generic.
def _candidate_names(checkout: Path) -> list[str]:
    """The names a checkout may be known by: its remote's, its directory's and checkout aliases.

    A fork or a mirror can carry a different directory name (`oelala-fork`), and the ratchet must
    not silently search for a string that is not there. Checkout aliases (`<repo>-prd`,
    `<repo>-loop`) are matched exactly; a sibling service such as `<repo>-storage` is not one.
    """
    names = {_repo_name(checkout)}
    # The directory name is a *fallback*: a clone into a generically named directory ("src",
    # "code", "repo") would otherwise make the scan flag every absolute path that happens to end
    # in that word, which is noise a ratchet cannot survive.
    if checkout.name.lower() not in GENERIC_DIR_NAMES:
        names.add(checkout.name)
    for suffix in CHECKOUT_ALIAS_SUFFIXES:
        names |= {f"{name}{suffix}" for name in names}
    return sorted(names, key=len, reverse=True)


NAMES = _candidate_names(CHECKOUT)
_NAMES_RE = "|".join(re.escape(n) for n in NAMES)

#: A parent path component may contain spaces (`/Users/Jane Doe/<repo>`): a checkout under a
#: directory with a space is still a checkout. Spaces are allowed *inside* a component, not as a
#: trailing separator, so two paths in one sentence (`/tmp and /path/to/<repo>`) stay separate.
_PARENT_COMPONENT = r"[^\s/`<>]+(?:[ \t]+[^\s/`<>]+)*"

ABSOLUTE_REPO_PATH = re.compile(
    rf"(?<![\w.>])(?:~|/)(?:{_PARENT_COMPONENT}/)*(?:{_NAMES_RE})(?!\.(?=[A-Za-z0-9])|[\w-])"
)


def documents(root: Path):
    """Every markdown document under ``root`` that the scan covers."""
    seen = set()
    for pattern in DOC_GLOBS:
        for path in sorted(root.glob(pattern)):
            if not path.is_file() or path in seen:
                continue
            # Only the path *inside* the root counts: a checkout living under a directory named
            # "build" or "dist" would otherwise skip every one of its documents.
            if any(part in SKIP_DIRS for part in path.relative_to(root).parts):
                continue
            seen.add(path)
            yield path


def offenders(root: Path) -> list[str]:
    """``path:line: text`` for every document that names an absolute path into the repo."""
    found = []
    for path in documents(root):
        try:
            text = path.read_text(errors="ignore")
        except OSError:
            # Unreadable document: nothing to scan here, and the CI checkout is readable.
            continue
        for number, line in enumerate(text.splitlines(), start=1):
            # URLs are the normal way to link to this repository; strip them before scanning,
            # so a scheme's "//" cannot be mistaken for an absolute path.
            without_urls = URL.sub("", line)
            real = [
                m
                for m in ABSOLUTE_REPO_PATH.finditer(without_urls)
                if not GENERIC.match(m.group(0))
            ]
            if real:
                found.append(f"{path.relative_to(root)}:{number}: {line.strip()[:110]}")
    return found


def test_no_document_names_an_absolute_path_into_this_repo():
    found = offenders(CHECKOUT)
    assert not found, (
        "documents must describe the checkout relatively, not by an absolute host path:\n  "
        + "\n  ".join(found[:10])
    )


def test_the_scan_catches_the_shapes_it_forbids(tmp_path):
    """Drive the real scan, not a copy of its pattern: a ratchet that cannot fail is decoration."""
    for index, sample in enumerate(
        (
            f"See `/home/someone/{REPO_NAME}/src/backend/` for the entry point.",
            f"mounted at /srv/{REPO_NAME} on the build host",
            f"`/Users/operator/{REPO_NAME}/ComfyUI/models/`",
            f"clone at /srv/{REPO_NAME}-prd/src/backend",
            f"/home/élise/{REPO_NAME}/src/backend",
            f"/Users/Jane Doe/{REPO_NAME}/src/backend/",
            f"home-relative: ~/{REPO_NAME}/media/generated",
            f"The path is /home/someone/{REPO_NAME}.",
            (
                f"see https://github.com/m0nklabs/{REPO_NAME}/blob/main and "
                f"/srv/{REPO_NAME}/ComfyUI/models/"
            ),
        )
    ):
        case = tmp_path / f"case{index}"
        (case / "docs").mkdir(parents=True)
        (case / "docs" / "sample.md").write_text(sample + "\n")
        assert offenders(case), f"the scan missed: {sample}"


def test_the_scan_accepts_relative_paths_and_urls(tmp_path):
    case = tmp_path / "ok"
    (case / "docs").mkdir(parents=True)
    (case / "docs" / "sample.md").write_text(
        "Relative paths are fine: `src/backend/`, `ComfyUI/models/`.\n"
        f"And so is a URL: https://github.com/m0nklabs/{REPO_NAME}/blob/main/README.md\n"
        # the generic allowances the changelog advertises — they must keep passing
        "Two paths in one sentence: /tmp and /path/to/" + REPO_NAME + "/data.\n"
        "Illustrations: `/path/to/"
        + REPO_NAME
        + "/data`, `/home/<user>/"
        + REPO_NAME
        + "`, `/home/runner/work/"
        + REPO_NAME
        + "/"
        + REPO_NAME
        + "`.\n"
    )
    assert offenders(case) == []


def test_a_checkout_under_a_skip_named_directory_is_still_scanned(tmp_path):
    """SKIP_DIRS is about the tree *inside* the repository, not about where it is checked out."""
    checkout = tmp_path / "build" / "checkout"
    (checkout / "docs").mkdir(parents=True)
    (checkout / "docs" / "leak.md").write_text("see /srv/" + REPO_NAME + "/ComfyUI\n")

    assert offenders(checkout), "a checkout under build/ must not be skipped wholesale"


def test_a_clone_in_a_generically_named_directory_does_not_widen_the_scan(tmp_path):
    """`git clone ... src` must not make every /src path a finding."""
    generic = tmp_path / "src"
    (generic / "docs").mkdir(parents=True)
    (generic / "docs" / "leak.md").write_text("see /srv/" + REPO_NAME + "/ComfyUI\n")
    subprocess.run(["git", "init", "-q", str(generic)], check=True)
    subprocess.run(
        [
            "git",
            "-C",
            str(generic),
            "remote",
            "add",
            "origin",
            f"https://github.com/m0nklabs/{REPO_NAME}.git",
        ],
        check=True,
    )

    candidates = _candidate_names(generic)

    assert "src" not in candidates, candidates
    assert REPO_NAME in candidates


def test_sibling_service_paths_are_not_this_checkout(tmp_path):
    """`oelala-storage` and `oelala-storage-data` are separate services, not paths into this repo."""
    case = tmp_path / "siblings"
    (case / "docs").mkdir(parents=True)
    (case / "docs" / "sample.md").write_text(
        f"The storage service lives at /home/flip/{REPO_NAME}-storage/ and its data at "
        f"/home/flip/{REPO_NAME}-storage-data/.\n"
    )

    assert offenders(case) == []


def test_an_scp_style_remote_yields_the_bare_repository_name(tmp_path):
    """`git@host:oelala.git` names the repository `oelala`, not `git@host:oelala`."""
    clone = tmp_path / "src"
    clone.mkdir()
    subprocess.run(["git", "init", "-q", str(clone)], check=True)
    subprocess.run(
        ["git", "-C", str(clone), "remote", "add", "origin", f"git@host.invalid:{REPO_NAME}.git"],
        check=True,
    )

    assert _repo_name(clone) == REPO_NAME
    assert "src" not in _candidate_names(clone)
