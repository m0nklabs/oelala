#!/usr/bin/env python3
"""Prove that nothing still references a path that is about to be deleted.

Before an old checkout can be removed, something has to answer "is anything still pointing at
it?" — services, timers, cron jobs, dotfiles, running processes, other repositories. Doing that by
eye is how a decommission takes production down a week later.

This scans those places for one path and exits non-zero when it finds a reference, so it can gate
the deletion in a script:

    scripts/audit_legacy_references.py --path /path/to/old/checkout
    scripts/audit_legacy_references.py --path ... --json --repos-root ~/src

Every root is injectable (``--units-dir``, ``--cron-dir``, ``--proc-root``) so the tool is testable
without touching the host it runs on.

Symlinked paths:
    ``--path`` searches both the supplied spelling and the path it resolves to, so a literal
    reference written either as the symlink spelling or as its target is found. Literal text that
    reaches the tree through a *different* symlink alias must be scanned with that alias as
    ``--path`` (the audit cannot enumerate reverse aliases); structured unit directives and link
    checks resolve paths themselves and handle both spellings.

Exit codes:
    0  complete audit, nothing references the path
    1  references found
    2  usage error
    6  incomplete audit — a root was not scanned, so "clean" was NOT established
"""

from __future__ import annotations

import argparse
import fnmatch
import functools
import json
import re
import select
import shlex
import signal
import os
import stat
import subprocess
import threading
import time
from collections.abc import Callable
from pathlib import Path
from urllib.parse import unquote, urlparse

VERSION = "1.1.48"

#: Marker appended to stderr when a bounded subprocess is killed at its read deadline.
CAPTURE_TIMEOUT_NOTE = "command timed out; NOT fully audited"

#: Home root selected by ``collect()`` for the duration of a CLI audit. It lets explicit
#: ``--home`` resolve shell ``$HOME`` spellings without changing the public scan signatures.
_AUDITED_HOME: str | None = None

#: Directories that never belong in a reference scan. Model weights and caches are the big ones:
#: walking them turns a 5-second audit into a 10-minute one and never produces a useful hit.
SKIP_DIR_NAMES = {
    ".git",
    "node_modules",
    "__pycache__",
    ".venv",
    "venv",
    ".mypy_cache",
    ".pytest_cache",
    "models",
    "checkpoints",
    "loras",
    "venvs",
    ".cache",
    ".local",
    ".npm-global",
    ".npm-global-dshtest",
    "ComfyUI",
    "site-packages",
    "dist",
    "build",
    ".next",
}

#: Where a host keeps its unit files and its cron jobs. /etc/crontab is the *system* crontab
#: file rather than a directory, and distro/admin jobs usually live there — a scan that only
#: walked the cron directories missed it.
#: A vendor unit enabled only through a `.wants` symlink lives here, and /etc/cron.weekly and
#: /etc/cron.monthly hold jobs a weekly or monthly run would otherwise never see.
# Standard system/user search paths from systemd.unit(5), including control, attached and
# generated units. Missing optional default directories are normal, unlike explicit CLI roots.
DEFAULT_UNIT_DIRS = (
    "/etc/systemd/system.control",
    "/run/systemd/system.control",
    "/run/systemd/transient",
    "/run/systemd/generator.early",
    "/etc/systemd/system",
    "/etc/systemd/system.attached",
    "/run/systemd/system",
    "/run/systemd/system.attached",
    "/run/systemd/generator",
    "/usr/local/lib/systemd/system",
    "/usr/lib/systemd/system",
    "/run/systemd/generator.late",
    "~/.config/systemd/user.control",
    "~/.config/systemd/user",
    "/etc/systemd/user",
    "/run/systemd/user",
    "~/.local/share/systemd/user",
    "/usr/local/share/systemd/user",
    "/usr/share/systemd/user",
    "/usr/local/lib/systemd/user",
    "/usr/lib/systemd/user",
)

#: Per-user systemd runtime root. An audit run as root/sudo/cron has no
#: XDG_RUNTIME_DIR, so logged-in users' runtime unit dirs must be discovered
#: here instead of only through the environment.
USER_RUNTIME_ROOT = "/run/user"
USER_RUNTIME_UNIT_SUFFIXES = (
    "systemd/user",
    "systemd/user.control",
    "systemd/transient",
    "systemd/generator.early",
    "systemd/generator",
    "systemd/generator.late",
)


def _expand_audited_root(root: str, home_root=None) -> list[str]:
    """Expand a ``~/`` root against every audited home, not only process HOME."""
    text = str(root)
    if text == "~" or text.startswith("~/"):
        resolved = _resolve_tilde_path(text, _home_roots(home_root))
        if resolved:
            return resolved
    expanded, _error = _safe_expanduser(text)
    return [str(expanded)] if expanded is not None else []


def _existing_user_runtime_dirs(runtime_root=None) -> list[str]:
    """Existing ``<runtime_root>/<uid>/systemd/...`` dirs, one per top-level dir.

    Only directories that exist are returned: enumerating ``/run/user/*`` must
    not invent candidate paths for uids without a running user manager.
    An unreadable runtime tree is passed on as its top-level path so
    ``scan_units`` reports it as a NOT-audited status note instead of silently
    dropping a user's runtime units.
    """
    base = Path(runtime_root if runtime_root is not None else USER_RUNTIME_ROOT)
    try:
        if not base.is_dir():
            return []
        children = sorted(base.iterdir(), key=lambda path: path.name)
    except FileNotFoundError:
        return []
    except OSError:
        # Cannot list /run/user at all: hand the root to scan_units for a note.
        return [str(base)]
    directories: list[str] = []
    for child in children:
        try:
            if not child.is_dir():
                continue
        except OSError:
            # Can't inspect this user's runtime tree: report it as unaudited.
            directories.append(str(child))
            continue
        denied = False
        for suffix in USER_RUNTIME_UNIT_SUFFIXES:
            candidate = child / suffix
            try:
                if candidate.is_dir():
                    directories.append(str(candidate))
            except FileNotFoundError:
                continue
            except OSError:
                denied = True
                break
        if denied:
            # One status entry per unreadable user, not one per suffix.
            directories.append(str(child))
    return directories


def default_unit_dirs(home_root=None, runtime_root=None) -> list[str]:
    """Standard paths plus environment-selected systemd/XDG locations, evaluated per run.

    This is a conservative union: an audit must not miss inactive units simply because another
    manager uses the standard path while this shell overrides it. --units-dir still replaces all.

    Existing ``/run/user/<uid>/systemd/...`` directories are always appended
    (deduplicated with the env-driven XDG_RUNTIME_DIR paths), so root/sudo/cron
    runs, or a stale XDG_RUNTIME_DIR inherited from another user, still scan
    logged-in users' transient or generator units.
    """
    directories: list[str] = []
    for root in DEFAULT_UNIT_DIRS:
        directories.extend(_expand_audited_root(root, home_root))
    for variable, fallback, suffixes in (
        ("XDG_CONFIG_HOME", "~/.config", ("systemd/user", "systemd/user.control")),
        ("XDG_CONFIG_DIRS", "/etc/xdg", ("systemd/user",)),
        ("XDG_DATA_HOME", "~/.local/share", ("systemd/user",)),
        ("XDG_DATA_DIRS", "/usr/local/share:/usr/share", ("systemd/user",)),
        ("XDG_RUNTIME_DIR", "", USER_RUNTIME_UNIT_SUFFIXES),
        ("SYSTEMD_UNIT_PATH", "", ("",)),
    ):
        for root in (os.environ.get(variable) or fallback).split(os.pathsep):
            if root:
                for expanded in _expand_audited_root(root, home_root):
                    directories.extend(
                        str(Path(expanded) / suffix) for suffix in suffixes
                    )
    directories.extend(_existing_user_runtime_dirs(runtime_root))
    return list(dict.fromkeys(directories))


DEFAULT_CRON_ROOTS = (
    "/etc/crontab",
    "/etc/anacrontab",
    "/etc/cron.d",
    "/etc/cron.daily",
    "/etc/cron.hourly",
    "/etc/cron.weekly",
    "/etc/cron.monthly",
    "/var/spool/cron/crontabs",
    "/var/spool/cron",
)

#: A standalone crontab environment assignment (`PATH=...`); it has no schedule fields.
CRON_ENV_ASSIGNMENT = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*\s*=")

#: Cron's shorthand schedules. A macro job replaces the five schedule fields with one token,
#: so a parser that requires six whitespace fields discards its command entirely.
CRON_MACROS = frozenset(
    {
        "@reboot",
        "@yearly",
        "@annually",
        "@monthly",
        "@weekly",
        "@daily",
        "@midnight",
        "@hourly",
    }
)

CRON_MONTH_NAMES = frozenset(
    {"JAN", "FEB", "MAR", "APR", "MAY", "JUN", "JUL", "AUG", "SEP", "OCT", "NOV", "DEC"}
)
CRON_DAY_NAMES = frozenset({"SUN", "MON", "TUE", "WED", "THU", "FRI", "SAT"})


def _cron_schedule_atom(atom: str, names: frozenset[str]) -> bool:
    if not atom:
        return False
    return atom == "*" or atom.isdigit() or atom.upper() in names


def _looks_like_cron_schedule(fields: list[str]) -> bool:
    """Whether five tokens look like a normal cron schedule rather than an anacron header."""
    if len(fields) < 5:
        return False
    for index, field in enumerate(fields[:5]):
        names = (
            CRON_MONTH_NAMES
            if index == 3
            else CRON_DAY_NAMES
            if index == 4
            else frozenset()
        )
        if not field:
            return False
        for part in field.split(","):
            if part.count("/") > 1:
                return False
            base, separator, step = part.partition("/")
            if separator and not step.isdigit():
                return False
            if "-" in base:
                left, _, right = base.partition("-")
                if not (
                    _cron_schedule_atom(left, names)
                    and _cron_schedule_atom(right, names)
                ):
                    return False
            elif not _cron_schedule_atom(base, names):
                return False
    return True


#: This script names the path on its own command line, so a scan would always report itself
#: (and the shell that started it) as a live reference. Ignoring it is not a blind spot: it ends
#: when the audit ends.
#: The script's absolute path and bare filename. Tests use them to name the audit in synthetic
#: process command lines; the ancestor exemption itself no longer keys off them — it inspects
#: what the process executes (see `_ancestor_command_tokens`).
SELF_EXCLUDE = str(Path(__file__).resolve())
SELF_NAME = Path(SELF_EXCLUDE).name
#: Only this process is exempt from inspection. Its parent is NOT: a supervisor that launches the
#: audit from inside the tree being deleted is a live dependency, and excluding the parent before
#: looking at its cwd hid exactly that. The parent's *command line* is still skipped — it names the
#: needle because it invoked us — so the two exemptions are separate.
SELF_PIDS = {os.getpid()}


def _ancestor_pids(depth: int = 6) -> set[int]:
    """This process's own invocation chain: the shell, `timeout`, a wrapper — not anyone else.

    Those are exempt from *command-line* matching only, because they name the needle by invoking the
    audit (`… audit_legacy_references.py --path /srv/old`). Their cwd is still inspected: a shell
    sitting inside the tree being deleted is a live dependency.

    The exemption does not require the ancestor's command line to name this script: a gate wrapper
    (`sh /opt/gate.sh --path /srv/old`) forwards the path without mentioning the audit. It applies
    only when the ancestor does not *execute* something inside the tree; see
    `_ancestor_command_tokens`.

    An earlier version excluded any process whose command line mentioned the script name at all,
    which also skipped `tail -f …/audit_legacy_references.py.log /srv/old/data` — a real reference.
    Walking the ancestry fixes both directions.
    """
    chain: set[int] = set()
    pid = os.getppid()
    for _ in range(depth):
        if pid <= 0 or pid in chain:
            break
        chain.add(pid)
        try:
            stat = Path(f"/proc/{pid}/stat").read_text(errors="replace")
        except OSError:
            break
        # field 4 after the comm field, which itself may contain spaces: split after the last ")"
        try:
            pid = int(stat.rsplit(")", 1)[1].split()[1])
        except (IndexError, ValueError):
            break
    return chain


CMDLINE_EXEMPT_PIDS = _ancestor_pids()

#: Only what is expensive and can never contain a checkout of its own. Shared by repository
#: discovery and the content-inventory pathspecs so excluded names are also reported as policy.
#: `_work` is where GitHub Actions keeps its ephemeral checkouts of this very repository. A
#: reference inside a build copy is not a reference from another project — and without this the
#: audit reported 1040 hits against copies of the tree it was about to delete.
REPO_SEARCH_SKIP = {
    ".git",
    "node_modules",
    "__pycache__",
    "_work",
    ".venv",
    "venv",
    "venvs",
    "site-packages",
    ".mypy_cache",
    ".pytest_cache",
    ".cache",
    ".npm-global",
    ".npm-global-dshtest",
    ".next",
}

#: Repository content inventories still need the vendor/cache prune. ``git ls-files --others`` and
#: ``git grep --no-exclude-standard`` both enumerate gitignored trees such as ``node_modules`` and
#: ``.venv``, which is slow and can overflow ``MAX_INVENTORY_OUTPUT``. Excluding them with pathspecs
#: keeps root-level ignored files like ``.env`` searchable while skipping these names at any depth.
#: Deliberately narrower than SKIP_DIR_NAMES: source directories such as ``models``, ``build``,
#: ``dist``, ``checkpoints`` and ``.local`` can hold tracked references and must stay searchable.
REPO_VENDOR_DIR_NAMES = frozenset(REPO_SEARCH_SKIP - {".git"})

#: Pruned directory names whose editable-install metadata still names a dependency.
POINTER_DIR_NAMES = frozenset({".venv", "venv", "venvs", "site-packages", ".local"})
#: Editable-install / venv pointer files inside those trees.
POINTER_FILE_NAMES = frozenset({"pyvenv.cfg", "direct_url.json"})
#: Subdirectories of a pruned ``.local`` tree whose regular files are user scripts and desktop
#: entries that routinely name live paths outside the home; they are content-scanned anyway.
LOCAL_USER_CONTENT_SUBDIRS = (("bin",), ("share", "applications"))
MAX_POINTER_ENTRIES = 20000
MAX_POINTER_DIRECTORIES = 20000

TEXT_SUFFIXES = {
    ".service",
    ".timer",
    ".socket",
    ".target",
    ".conf",
    ".sh",
    ".bash",
    ".py",
    ".js",
    ".jsx",
    ".json",
    ".yaml",
    ".yml",
    ".toml",
    ".ini",
    ".cfg",
    ".env",
    ".md",
    ".txt",
    "",
}


def _is_probably_text(path: Path) -> bool | None:
    """True/False, or **None** when the file could not be probed at all.

    ``None`` must not collapse into ``False``: "I could not look" and "this is binary data" are
    different facts, and only the second is allowed to pass silently.
    """
    if path.suffix.lower() in TEXT_SUFFIXES:
        return True
    try:
        with path.open("rb") as handle:
            return b"\x00" not in handle.read(2048)
    except FileNotFoundError:
        return False
    except (OSError, ValueError):
        return None


#: Every systemd unit type. `.path` and `.mount` name directories directly, so omitting them
#: would leave a live reference unscanned.
UNIT_SUFFIXES = {
    ".service",
    ".socket",
    ".timer",
    ".target",
    ".path",
    ".mount",
    ".automount",
    ".slice",
    ".scope",
    ".swap",
    ".device",
}

#: A config or unit file is small. Anything larger is data, and reading a 26 GB model to find a
#: path string turns a five-second audit into a ten-minute one.
MAX_SCAN_BYTES = 2 * 1024 * 1024

#: A `.git` file holds one `gitdir:` pointer line. Anything longer is not that file.
MAX_GITFILE_BYTES = 4096

#: Bound on a metadata file that is read whole (Git config, ``objects/info/alternates``). A valid
#: configuration with huge comments is otherwise an unbounded read; past this the parse is partial.
MAX_METADATA_BYTES = 2 * 1024 * 1024

#: Bytes Git's ``grep -I`` probes for a NUL when classifying a file as binary. A pointer file
#: skipped by the literal grep must still report its literal hit through the pointer pass.
GIT_BINARY_PROBE_BYTES = 8000

#: Legitimate ``direct_url.json`` payloads nest a handful of levels; deeper JSON is malformed data.
MAX_DIRECT_URL_DEPTH = 256

#: Bound on captured ``git config --list --show-origin`` output.
MAX_GIT_CONFIG_OUTPUT = 2 * 1024 * 1024

#: Bound on a ``git ls-files`` inventory capture. A checkout with millions of ignored files
#: otherwise captures the whole list in memory and duplicates it through ``split`` and ``set``.
MAX_INVENTORY_OUTPUT = 8 * 1024 * 1024

#: Paths passed to one ``git check-attr`` batch. A checkout can track thousands of pointer
#: files; batching keeps each command's argument list bounded.
MAX_GIT_ATTR_BATCH = 200

#: Hard cap on the bytes ``git grep`` may return. ``capture_output=True`` buffers everything, so an
#: ignored multi-gigabyte log with the needle on every line exhausted memory before the timeout
#: could fire; past this bound the run is killed and reported as incomplete.
MAX_GREP_OUTPUT = 2 * 1024 * 1024

#: How many oversized files may be excluded from the grep pathspec before the whole content scan is
#: skipped with an incomplete-audit note instead of building an unbounded argument list.
MAX_OVERSIZED_PATHSPEC = 200

#: Bound on the link-only inventory of an object store (loose-object directories, pack files).
MAX_OBJECT_ENTRIES = 20000

#: Bound on entries/files visited by the hook and refs tree walk.
MAX_TREE_ENTRIES = 20000

#: How deep the object-store inventory descends: loose objects one level below the store root, pack
#: files two. Anything deeper is reported as untraversed rather than skipped silently.
MAX_OBJECT_DEPTH = 3

#: Bytes of ``git grep`` stderr kept for diagnostics. It is normally a line or two.
MAX_GREP_STDERR = 64 * 1024

#: Alternates may chain; a bound keeps a hostile or cyclic graph from running away.
# Bound on symlink hops per chain. The kernel refuses a path with more than 40 links anyway.
MAX_LINK_TRAVERSALS = 40
MAX_ALTERNATE_CHAIN = 32


def _collapse_leading_slashes(value: str) -> str:
    """Collapse repeated leading slashes; POSIX normpath keeps exactly `//`."""
    if value.startswith("//"):
        return "/" + value.lstrip("/")
    return value


@functools.lru_cache(maxsize=64)
def _home_root_variants(
    env_home: str, path_home: str, explicit_home: str
) -> tuple[str, ...]:
    """Normalized and resolved home roots used to derive `~/...` needle spellings."""
    roots: list[str] = []
    for candidate in (env_home, path_home, explicit_home):
        if not candidate:
            continue
        try:
            expanded = os.path.expanduser(candidate)
        except (OSError, RuntimeError):
            continue
        normalized = _collapse_leading_slashes(os.path.normpath(expanded))
        if not normalized.startswith("/"):
            continue
        variants = [normalized]
        try:
            resolved = _collapse_leading_slashes(
                os.path.normpath(str(Path(normalized).resolve()))
            )
        except (OSError, RuntimeError):
            resolved = ""
        if resolved.startswith("/") and resolved not in variants:
            variants.append(resolved)
        for root in variants:
            if root != "/" and root not in roots:
                roots.append(root)
    return tuple(roots)


def _home_roots(explicit_home=None) -> tuple[str, ...]:
    env_home = os.environ.get("HOME", "")
    try:
        path_home = str(Path.home())
    except (OSError, RuntimeError):
        path_home = ""
    explicit = str(explicit_home) if explicit_home else (_AUDITED_HOME or "")
    return _home_root_variants(env_home, path_home, explicit)


def _add_tilde_spellings(values: list[str], homes: tuple[str, ...]) -> None:
    for value in list(values):
        if not value.startswith("/"):
            continue
        for home in homes:
            if value == home:
                rest = ""
            elif value.startswith(home + "/"):
                rest = value[len(home) + 1 :]
            else:
                continue
            spellings = [
                "~/" + rest if rest else "~",
                "$HOME/" + rest if rest else "$HOME",
                "${HOME}/" + rest if rest else "${HOME}",
            ]
            home_path = Path(home)
            if home_path.parent in (Path("/home"), Path("/Users")) and home_path.name:
                spellings.append(
                    "~" + home_path.name + ("/" + rest if rest else "")
                )
            for tilde in spellings:
                if tilde not in values:
                    values.append(tilde)


def _is_home_variable_path(value: str) -> bool:
    """True for a shell ``$HOME`` or ``${HOME}`` path spelling."""
    return value in ("$HOME", "${HOME}") or value.startswith(("$HOME/", "${HOME}/"))


def _home_variable_rest(value: str) -> str | None:
    if value in ("$HOME", "${HOME}"):
        return ""
    if value.startswith("$HOME/"):
        return value[len("$HOME/") :]
    if value.startswith("${HOME}/"):
        return value[len("${HOME}/") :]
    return None


def _resolve_home_variable(value: str, homes: tuple[str, ...]) -> list[str]:
    """Resolve a ``$HOME``/``${HOME}`` path against the known audited home roots."""
    rest = _home_variable_rest(value)
    if rest is None:
        return []
    resolved: list[str] = []
    for home in homes:
        candidate = home if not rest else home.rstrip("/") + "/" + rest
        if candidate not in resolved:
            resolved.append(candidate)
    return resolved


def _passwd_home(user: str) -> str:
    """The home directory the passwd database records for ``user``, or ``""``."""
    expanded, _error = _safe_expanduser("~" + user)
    if expanded is None:
        return ""
    text = str(expanded)
    if text.startswith("~") or not text.startswith("/"):
        return ""
    return _collapse_leading_slashes(os.path.normpath(text))


def _resolve_tilde_path(value: str, homes: tuple[str, ...]) -> list[str]:
    """Expand a leading ``~`` against every audited home root.

    ``~/rest`` uses each known home root (including the explicit ``--home``); ``~user/rest``
    resolves the real home from the passwd database first and additionally keeps the standard
    ``/home``/``/Users`` layout fallback for users without a known audited root. The process
    ``$HOME`` is intentionally not the only source: a root audit with ``HOME=/root`` and
    ``--home /home/flip`` must inspect ``~/active`` against ``/home/flip``.
    """
    if not value.startswith("~"):
        return []
    if value == "~" or value.startswith("~/"):
        rest = value[2:] if value.startswith("~/") else ""
        resolved: list[str] = []
        for home in homes:
            candidate = home if not rest else home.rstrip("/") + "/" + rest
            if candidate not in resolved:
                resolved.append(candidate)
        return resolved
    user_part, separator, rest = value[1:].partition("/")
    if not user_part or user_part.startswith("."):
        return []
    resolved = []
    passwd_home = _passwd_home(user_part)
    if passwd_home:
        candidate = passwd_home if not rest else passwd_home.rstrip("/") + "/" + rest
        if candidate not in resolved:
            resolved.append(candidate)
    for home in homes:
        if Path(home).name == user_part:
            candidate = home if not rest else home.rstrip("/") + "/" + rest
            if candidate not in resolved:
                resolved.append(candidate)
    # `~user` expansion also has the standard layout when the user is not one of the known
    # audited homes; this keeps the previous fallback for tests and unusual passwd setups.
    for parent in ("/home", "/Users"):
        fallback = parent + "/" + user_part
        if separator and rest:
            fallback = fallback.rstrip("/") + "/" + rest.lstrip("/")
        if fallback not in resolved:
            resolved.append(fallback)
    return resolved


@functools.lru_cache(maxsize=512)
def _expand_single_needle_with_homes(
    needle: str, homes: tuple[str, ...]
) -> tuple[str, ...]:
    """The supplied spelling, the resolved path, and `~`-relative home spellings."""
    canonical = _collapse_leading_slashes(needle)
    values = [canonical] if canonical else []
    if canonical.startswith("/"):
        try:
            resolved = _collapse_leading_slashes(
                os.path.normpath(str(Path(canonical).resolve()))
            )
        except (OSError, RuntimeError):
            resolved = ""
        if resolved and resolved not in values:
            values.append(resolved)
    _add_tilde_spellings(values, homes)
    for value in list(values):
        if not value.startswith("/"):
            continue
        escaped = value.replace("/", "\\/")
        if escaped not in values:
            values.append(escaped)
    return tuple(values)


def _expand_single_needle(needle: str) -> tuple[str, ...]:
    return _expand_single_needle_with_homes(needle, _home_roots())


@functools.lru_cache(maxsize=256)
def _expand_tuple_needle_with_homes(
    needles: tuple[str, ...], homes: tuple[str, ...]
) -> tuple[str, ...]:
    """Expanded, de-duplicated spellings for a tuple needle.

    Memoized on the effective ``homes`` rather than the raw ``home_root``: ``_home_roots()``
    also depends on ``$HOME`` and ``_AUDITED_HOME``, so those changes need distinct entries.
    """
    values: list[str] = []
    for one in needles:
        for item in _expand_single_needle_with_homes(one, homes):
            if item not in values:
                values.append(item)
    return tuple(values)


def _expand_needle(needle, home_root=None) -> tuple[str, ...]:
    """All needle spellings: supplied, resolved and `~`-relative home forms."""
    homes = _home_roots(home_root)
    if isinstance(needle, str):
        return _expand_single_needle_with_homes(needle, homes)
    return _expand_tuple_needle_with_homes(tuple(needle), homes)


def _matches(text: str, needle) -> bool:
    """True when ``needle`` appears as a path, not as a prefix of a longer name.

    A plain substring test makes ``/srv/old`` match ``/srv/old-loop`` — which, on a real host,
    turned a sibling working directory into eight phantom "references". The needle must not be
    followed by a path-continuation character. Both the supplied spelling and its resolved path
    (when symlinks differ) are checked with the same boundaries.
    """
    for one in _expand_needle(needle):
        # Both boundaries. The trailing one stops `/srv/old` matching `/srv/old-loop`; the leading
        # one stops it matching `/backup/srv/old`, a different absolute path that otherwise reads as
        # a reference in all five scanning categories.
        # A trailing period or ellipsis is usually sentence punctuation (`/srv/old.`,
        # `/srv/old...`), so only a run of dots followed by a path character continues a filename
        # or path segment (`/srv/old.bak`, `/srv/old..bak`, `/srv/old./bin`). This accepts a
        # literal `/srv/old..` directory as a reference to `/srv/old`.
        escaped = re.escape(one)
        trailing = r"(?![A-Za-z0-9_\-]|\.+[A-Za-z0-9_\-/])"
        if re.search(r"(?<![A-Za-z0-9_.\-])" + escaped + trailing, text):
            return True
        # systemd marks an ignored failure by prefixing the *value* with `-`:
        # `ExecStart=-/srv/old/bin/app`, `EnvironmentFile=-/srv/old/.env`. Treating that dash as a
        # path-continuation character hid a real dependency, so a dash that itself starts a token
        # is allowed. `a-/srv/old` stays rejected: there the dash continues a path segment.
        if re.search(r"(?<![A-Za-z0-9_.\-])-" + escaped + trailing, text) is not None:
            return True
    return False


def _lstat_or_none(path: Path) -> tuple[os.stat_result | None, OSError | None]:
    """lstat without turning an unreadable parent into "missing"; FileNotFound is (None, None)."""
    try:
        return path.lstat(), None
    except FileNotFoundError:
        return None, None
    except (OSError, ValueError) as exc:
        return None, exc


def _stat_or_none(path: Path) -> tuple[os.stat_result | None, OSError | None]:
    """stat (following links) with the same unreadable-versus-missing distinction as lstat."""
    try:
        return path.stat(), None
    except FileNotFoundError:
        return None, None
    except (OSError, ValueError) as exc:
        return None, exc


def _safe_expanduser(value: str | Path) -> tuple[Path | None, str | None]:
    """Expand a leading ``~`` without letting pathlib's unresolved-home RuntimeError escape."""
    path = Path(value)
    try:
        return path.expanduser(), None
    except (OSError, RuntimeError, ValueError) as exc:
        return None, exc.__class__.__name__


def _scandir_paths(path: Path, on_error: Callable[[OSError], None] | None = None):
    """Open a directory eagerly and stream its entries as Paths without sorting.

    ``on_error`` receives an OSError raised while advancing the iterator (for example
    EIO/ESTALE on a FUSE/NFS mount or a racing unmount) and ends the stream; without it
    the error propagates to the caller.
    """
    iterator = os.scandir(path)

    def _iterate():
        try:
            for item in iterator:
                yield Path(item.path)
        except OSError as exc:
            if on_error is None:
                raise
            on_error(exc)
        finally:
            iterator.close()

    return _iterate()


def _expand_audited_roots(value, home_root=None) -> tuple[list[Path], str | None]:
    """Expand ``~/...`` roots against audited homes; keep guarded ``~user`` fallback."""
    text = str(value)
    if text == "~" or text.startswith("~/"):
        resolved = _resolve_tilde_path(text, _home_roots(home_root))
        if resolved:
            roots: list[Path] = []
            for item in resolved:
                path = Path(item)
                if path not in roots:
                    roots.append(path)
            return roots, None
    path, error = _safe_expanduser(value)
    if path is None:
        return [], error
    return [path], None


def _exclude_path_variants(root: Path, exclude: Path | None) -> list[Path]:
    """Lexical and resolved excluded paths, plus the spelling under a resolved scan root."""
    if exclude is None:
        return []
    variants: list[Path] = []

    def add(path: Path) -> None:
        if path not in variants:
            variants.append(path)

    add(exclude)
    try:
        add(exclude.resolve())
    except (OSError, RuntimeError):
        pass
    try:
        lexical_root = Path(os.path.abspath(root))
        resolved_root = root.resolve()
    except (OSError, RuntimeError):
        return variants
    for item in list(variants):
        try:
            relative = Path(os.path.abspath(item)).relative_to(lexical_root)
        except ValueError:
            continue
        add(resolved_root / relative)
    return variants


def _link_chain(path: Path, limit: int | None = None) -> tuple[list[tuple[Path, str]], bool]:
    """Every symlink traversed to ``path``, with its raw target, and whether ``limit`` cut it short.

    ``limit`` counts link traversals, not path components: a deeply nested path would otherwise
    spend the whole budget on ordinary names and never reach the links that carry the dependency.

    A chain can pass *through* the audited tree and still end outside it:
    ``app.service -> /opt/active/app.service``, ``/opt/active -> /srv/old/deploy``, and the file there
    pointing at ``/outside/app.service``. Neither the first hop nor the final target contains the
    path, yet deleting the tree breaks the unit — only the intermediate stop shows the dependency.
    """
    if limit is None:
        limit = MAX_LINK_TRAVERSALS
    steps = 0
    found: list[tuple[Path, str]] = []
    # Keep the initial path's components, `..` included: `/opt/alias/../runtime` traverses the
    # symlink `alias` on the kernel before `..` applies, and `abspath` would erase that hop.
    initial = Path(path)
    if initial.is_absolute():
        pending = list(initial.parts)[1:]
        current = Path(initial.anchor)
    else:
        base = Path(os.getcwd())
        pending = list(base.parts)[1:] + list(initial.parts)
        current = Path(base.anchor)
    while pending:
        candidate = current / pending.pop(0)
        try:
            info = candidate.lstat()
        except FileNotFoundError:
            info = None
        except (OSError, ValueError):
            raise
        if info is not None and stat.S_ISLNK(info.st_mode):
            if steps >= limit:
                return found, True
            steps += 1
            try:
                raw = os.readlink(candidate)
            except FileNotFoundError:
                break
            except (OSError, ValueError):
                raise
            found.append((candidate, raw))
            # Keep the target's components — `..` included — instead of collapsing them with
            # normpath. `/opt/alias/../external.service` traverses the symlink `alias` first, so a
            # lexical normpath erased a link whose target lives in the audited tree before it was
            # ever inspected. Relative targets expand against the link's own directory.
            target = Path(raw)
            if target.is_absolute():
                pending = list(target.parts)[1:] + pending
                current = Path(target.anchor)
            else:
                pending = list(target.parts) + pending
            continue
        current = candidate
    return found, False


def _link_hits(path: Path, needle: str) -> list[dict]:
    """Findings for ``path`` itself when it leads into the audited tree.

    A dependency does not have to look like one, so two shapes are judged and both need the
    resolved path rather than the last component:

    * the last component is a symlink — to the tree (`app.service -> /srv/old/app.service`), or to
      it through a further link (`app.service -> /opt/active/app.service` while
      `/opt/active -> /srv/old`), where neither string describing the first hop contains the
      audited path and the file it serves need not contain it either;
    * the last component is an ordinary name under a linked parent — `/opt/active/units`, where
      only `/opt/active` is the link. `is_symlink()` is false there, so a guard on it discarded the
      only evidence that the root, and every file reached through it, lives in the tree.
    """
    lexical = os.path.abspath(path)
    target = ""
    try:
        lstat_info = path.lstat()
    except FileNotFoundError:
        lstat_info = None
    except (OSError, ValueError) as exc:
        return [
            {
                "file": str(path),
                "line": 0,
                "status": True,
                "text": f"could not be examined ({exc.__class__.__name__}); NOT audited",
            }
        ]
    if lstat_info is not None and stat.S_ISLNK(lstat_info.st_mode):
        try:
            target = os.readlink(path)
        except (OSError, ValueError) as exc:
            return [
                {
                    "file": str(path),
                    "line": 0,
                    "status": True,
                    "text": f"symlink target could not be read ({exc.__class__.__name__}); NOT audited",
                }
            ]
        if target:
            # A relative target (`../../../srv/old/deploy/foo.service`) starts with dots, so the
            # leading-boundary check rejected it and the unit read as clean. Resolve it against the
            # link's own directory before matching, and keep the raw form as a second chance.
            # normpath, not just a join: `units/../srv/old` still contains ".." and the needle
            # `/…/srv/old` does not appear literally in it until the path is normalised.
            first_hop = os.path.abspath(
                os.path.normpath(
                    target if Path(target).is_absolute() else str(path.parent / target)
                )
            )
            if _matches(first_hop, needle) or _matches(target, needle):
                return [{"file": str(path), "line": 0, "text": f"symlink -> {target}"}]
    # The whole chain, not just the first hop. Non-strict resolve() also resolves a link whose
    # final target is already gone, which is right: the dependency existed and the unit still
    # points at where it used to be. An ordinary path under a linked parent resolves away from its
    # lexical spelling here too, which is the only place that link shows up.
    try:
        real = str(path.resolve())
    except (OSError, RuntimeError, ValueError):
        return [
            {
                "file": str(path),
                "line": 0,
                "status": True,
                "text": "the path chain could not be resolved; NOT audited",
            }
        ]
    if real == lexical or not _matches(real, needle):
        # Last resort: a chain that passes *through* the tree and ends outside it. Neither the first
        # hop nor the final target contains the path, so only the intermediate stop shows it. This
        # runs after the direct checks so their more specific explanation keeps winning.
        #
        # An unchanged resolved path that is not itself a symlink cannot have traversed one: following
        # a link moves the resolved path away from the lexical spelling unless it loops, and a loop
        # keeps `target` set. A `..` component is the exception — the kernel follows an earlier link
        # before applying `..` while `abspath()` collapses it first — so those paths keep the walk.
        if real == lexical and not target and ".." not in path.parts:
            return []
        try:
            chain, truncated = _link_chain(path)
        except (OSError, ValueError) as exc:
            return [
                {
                    "file": str(path),
                    "line": 0,
                    "status": True,
                    "text": (
                        f"the link chain could not be inspected ({exc.__class__.__name__}); "
                        "NOT audited"
                    ),
                }
            ]
        for link, raw in chain:
            hop = os.path.abspath(
                os.path.normpath(raw if Path(raw).is_absolute() else str(link.parent / raw))
            )
            if _matches(hop, needle) or _matches(raw, needle):
                return [
                    {"file": str(path), "line": 0, "text": f"traverses {link} -> {raw}"}
                ]
        if truncated:
            return [
                {
                    "file": str(path),
                    "line": 0,
                    "status": True,
                    "text": "link chain exceeded the traversal bound; NOT fully audited",
                }
            ]
        return []
    if target:
        return [
            {"file": str(path), "line": 0, "text": f"symlink -> {target} (resolves to {real})"}
        ]
    return [
        {
            "file": str(path),
            "line": 0,
            "text": f"resolves to {real} (a parent directory links into the audited tree)",
        }
    ]


def scan_git_pointer(repository: Path, needle: str) -> list[dict]:
    """Findings for a checkout whose ``.git`` is a *file*: a linked worktree or a submodule.

    Such a checkout keeps its refs and object database elsewhere, and that file is the pointer:
    ``gitdir: <path>``, relative to the checkout for a submodule (``../../.git/modules/x``).
    ``git grep`` and ``git ls-files`` read the worktree and never that pointer, so a worktree whose
    own files are clean certified a repository whose Git metadata lives in the tree being deleted —
    and deleting it destroys the surviving checkout's history and refs. The pointer is resolved,
    not walked: the git history is never traversed here.
    """
    pointer = repository / ".git"
    pointer_info, pointer_error = _lstat_or_none(pointer)
    if pointer_error is not None:
        return [
            {
                "file": str(pointer),
                "line": 0,
                "status": True,
                "text": f"could not be examined ({pointer_error.__class__.__name__}); NOT audited",
            }
        ]
    if pointer_info is not None and stat.S_ISLNK(pointer_info.st_mode):
        return _link_hits(pointer, needle)
    try:
        info = pointer.stat()
    except FileNotFoundError:
        return []  # vanished between discovery and inspection: nothing left to read
    except OSError as exc:
        return [
            {
                "file": str(pointer),
                "line": 0,
                "status": True,
                "text": f"could not be examined ({exc.__class__.__name__}); NOT audited",
            }
        ]
    if not stat.S_ISREG(info.st_mode):
        return []
    try:
        with pointer.open("rb") as handle:
            raw = handle.read(MAX_GITFILE_BYTES + 1)
    except OSError as exc:
        return [
            {
                "file": str(pointer),
                "line": 0,
                "status": True,
                "text": f"could not be read ({exc.__class__.__name__}); NOT audited",
            }
        ]
    if len(raw) > MAX_GITFILE_BYTES:
        return [
            {
                "file": str(pointer),
                "line": 0,
                "status": True,
                "text": f"larger than {MAX_GITFILE_BYTES} bytes; NOT audited",
            }
        ]
    for line in raw.decode("utf-8", "ignore").splitlines():
        directive, _, value = line.partition(":")
        if directive.strip() != "gitdir" or not value.strip():
            continue
        target = value.strip()
        # Keep `..` components: `/opt/alias/../metadata` traverses the symlink `alias` on the
        # kernel before `..` applies; collapsing it first inspected an unrelated /opt/metadata
        # while Git followed the symlink through the audited tree.
        lexical = target if Path(target).is_absolute() else str(repository / target)
        if (
            _matches(lexical, needle)
            or _matches(target, needle)
            or _matches(os.path.abspath(lexical), needle)
        ):
            return [{"file": str(pointer), "line": 0, "text": f"gitdir -> {target}"}]
        for hit in _link_hits(Path(lexical), needle):
            if hit.get("status"):
                return [
                    {
                        "file": str(pointer),
                        "line": 0,
                        "status": True,
                        "text": f"gitdir -> {target}: {hit['text']}",
                    }
                ]
            return [
                {
                    "file": str(pointer),
                    "line": 0,
                    "text": f"gitdir -> {target} ({hit['text']})",
                }
            ]
        return []
    return [
        {
            "file": str(pointer),
            "line": 0,
            "status": True,
            "text": "no gitdir line in the .git file; NOT audited",
        }
    ]


def _require_regular_file(path: Path) -> None:
    """Refuse to open anything but a regular file.

    A FIFO with no writer blocks in ``open()`` forever, and a device node never ends: a metadata
    marker pointing at either would leave the audit hanging instead of reporting incomplete coverage.
    """
    if not stat.S_ISREG(path.stat().st_mode):
        raise OSError(f"{path} is not a regular file")


def _read_gitfile(path: Path, limit: int = MAX_GITFILE_BYTES) -> bytes:
    """Read at most ``limit`` bytes of a Git pointer or marker file.

    ``Path.read_bytes()[:limit]`` still reads the whole file first: a multi-gigabyte malformed
    ``.git`` pointer exhausted memory instead of reaching the bounded incomplete-audit report.
    """
    _require_regular_file(path)
    with path.open("rb") as handle:
        return handle.read(limit)


def _read_metadata(path: Path, limit: int = MAX_METADATA_BYTES) -> tuple[bytes, bool]:
    """Read at most ``limit`` bytes of a metadata file; the flag says the file continues past it."""
    _require_regular_file(path)
    with path.open("rb") as handle:
        data = handle.read(limit + 1)
    return data[:limit], len(data) > limit


def _common_git_dir(gitdir: Path) -> Path:
    """The directory that holds the shared object store for ``gitdir``.

    A linked worktree gets its own metadata directory (``<main>/.git/worktrees/<name>``) but borrows
    the object database from the common directory named in its ``commondir`` file. Reading
    ``objects/info/alternates`` from the worktree-local directory therefore looks in a place that does
    not exist, and a borrowed object store hides behind exactly that mistake.
    """
    marker = gitdir / "commondir"
    try:
        raw = _read_gitfile(marker)
    except OSError:
        return gitdir
    value = raw.decode("utf-8", "ignore").strip()
    if not value or "\x00" in value:
        # A NUL byte cannot name a path and makes stat()/open() raise ValueError; fall back
        # to the worktree gitdir so metadata passes do not crash on malformed metadata.
        return gitdir
    # Preserve the components: `/opt/alias/../shared` traverses `alias` before `..` applies, and
    # normalising it here would make every metadata pass inspect an unrelated directory.
    return Path(value) if Path(value).is_absolute() else gitdir / value


def _is_bare_repository(path: Path) -> bool:
    """True when ``path`` has a bare repository's layout: HEAD, objects and refs at its root."""
    dotgit_info, dotgit_error = _lstat_or_none(path / ".git")
    if dotgit_error is not None:
        return False
    if dotgit_info is not None:
        return False
    try:
        entries = set(os.listdir(path))
    except OSError:
        return False
    return {"HEAD", "objects", "refs"} <= entries


def _git_dir(repository: Path) -> Path | None:
    """The directory holding this checkout's Git metadata, or ``None`` when it has none."""
    pointer = repository / ".git"
    pointer_info, pointer_error = _lstat_or_none(pointer)
    if pointer_error is not None:
        return None
    if pointer_info is not None and stat.S_ISLNK(pointer_info.st_mode):
        try:
            pointer = Path(os.path.realpath(pointer))
        except OSError:
            return None
    try:
        info = pointer.stat()
    except FileNotFoundError:
        # A bare repository has no `.git`; its metadata is the directory itself.
        return repository if _is_bare_repository(repository) else None
    except OSError:
        return None
    if stat.S_ISDIR(info.st_mode):
        return pointer
    if not stat.S_ISREG(info.st_mode):
        return None
    try:
        raw = _read_gitfile(pointer)
    except OSError:
        return None
    for line in raw.decode("utf-8", "ignore").splitlines():
        directive, _, value = line.partition(":")
        if directive.strip() != "gitdir" or not value.strip():
            continue
        target = value.strip()
        if "\x00" in target:
            # A NUL byte cannot name a path; treating the pointer as absent lets
            # scan_git_pointer report it as NOT audited instead of crashing stat().
            return None
        # Preserve the pointer's components so metadata passes follow the path Git resolves
        # (`alias/..` keeps the symlink hop); normalising would inspect an unrelated directory.
        return Path(target) if Path(target).is_absolute() else repository / target
    return None


def _strip_config_comment(value: str) -> str:
    """Drop a trailing ``#``/``;`` comment, respecting quotes.

    Git accepts ``path = /outside/shared.conf # shared settings`` and strips the comment itself;
    splitting the raw line treated the comment as part of the filename, so the real file was never
    opened. Measured against git: the hand-written form with a trailing comment is honoured.
    """
    quote = ""
    for index, char in enumerate(value):
        if quote:
            if char == quote:
                quote = ""
            continue
        if char in ("\"", "'"):
            quote = char
            continue
        if char in ("#", ";"):
            return value[:index].rstrip()
    return value


def _config_path_candidates(repository: Path, key: str, value: str) -> list[str]:
    """Every path Git may use for a configuration value, as absolute strings.

    ``core.hooksPath`` is the awkward one: non-push hooks run from the worktree root, push hooks from
    the Git directory, so a relative value names *two* places. Judging only the worktree root lets a
    push hook live in the audited tree unnoticed.
    """
    key_l = key.strip().lower()
    if key_l not in {"core.hookspath", "core.worktree", "core.excludesfile"}:
        return []
    candidate = value.strip().strip('"')
    if not candidate:
        return []
    if candidate.startswith("~"):
        expanded_tildes = _resolve_tilde_path(candidate, _home_roots())
        if expanded_tildes:
            return expanded_tildes
        expanded, _error = _safe_expanduser(candidate)
        candidate = str(expanded) if expanded is not None else candidate
    if os.path.isabs(candidate):
        # Keep `..` components: `alias/../hooks` traverses the symlink `alias` on the kernel before
        # `..` applies; normalising it to `/opt/hooks` first erased that hop.
        return [candidate]
    gitdir = _git_dir(repository)
    bases: list[Path] = []
    if key_l == "core.worktree":
        bases.append(gitdir if gitdir is not None else repository)
    elif key_l == "core.hookspath":
        bases.append(repository)
        if gitdir is not None and Path(os.path.abspath(gitdir)) != Path(os.path.abspath(repository)):
            bases.append(gitdir)
    else:
        bases.append(repository)
    out: list[str] = []
    for base in bases:
        joined = base / candidate
        if not joined.is_absolute():
            joined = Path(os.getcwd()) / joined
        resolved = str(joined)
        if resolved not in out:
            out.append(resolved)
    return out


def _resolve_config_path(repository: Path, key: str, value: str) -> str:
    """The absolute path a path-valued configuration entry refers to, or ``""``.

    Only keys whose value Git interprets as a path are resolved, and only when the value is relative:
    an absolute value was already compared as text. ``core.hooksPath`` is resolved against the hook
    execution directory — the worktree root, or the git directory for a bare repository — because a
    relative hooks path is relative to where the hooks run.
    """
    key_l = key.strip().lower()
    if key_l not in {"core.hookspath", "core.worktree", "core.excludesfile"}:
        return ""
    candidate = value.strip().strip('"')
    if not candidate:
        return ""
    # `~/old/hooks` is a spelling of an absolute path, not a path relative to the checkout. Discarding
    # it left the home-directory form completely uninspected.
    if candidate.startswith("~"):
        expanded_tildes = _resolve_tilde_path(candidate, _home_roots())
        if expanded_tildes:
            candidate = next(
                (item for item in expanded_tildes if os.path.exists(item)),
                expanded_tildes[0],
            )
        else:
            expanded, _error = _safe_expanduser(candidate)
            if expanded is not None:
                candidate = str(expanded)
    if os.path.isabs(candidate):
        return os.path.abspath(os.path.normpath(candidate))
    gitdir = _git_dir(repository)
    # `core.worktree` is relative to the git directory (git-config: "relative to the path to the .git
    # directory"), which is a different base from the hooks directory and from the checkout.
    base = gitdir if key_l == "core.worktree" and gitdir is not None else repository
    if gitdir is not None and key_l == "core.hookspath":
        bare = False
        try:
            probe = subprocess.run(
                ["git", "-C", str(repository), "rev-parse", "--is-bare-repository"],
                capture_output=True,
                text=True,
                timeout=60,
            )
            bare = probe.returncode == 0 and probe.stdout.strip() == "true"
        except (OSError, subprocess.SubprocessError):
            bare = False
        base = gitdir if bare else repository
    return os.path.abspath(os.path.normpath(base / candidate))


def scan_git_config_semantics(
    repository: Path,
    needle: str,
    seen_hook_dirs: set[str] | None = None,
    seen_origins: set[str] | None = None,
) -> list[dict]:
    """Ask Git itself for the effective configuration, origins included.

    The textual walk cannot know every include rule (comments, quoting, ``includeIf`` conditions,
    more than one level). ``git config --list --show-origin`` reports what Git actually resolved, so a
    dependency is found even when it lives in a file the audit never opened — and the origin path
    tells us when the configuration file itself sits in the tree. ``seen_hook_dirs`` lets
    ``scan_repos`` avoid scanning one shared ``core.hooksPath`` tree once per repository: a path
    already scanned is skipped, while the first scan's hits remain in the result. ``seen_origins``
    dedupes config findings across repositories: it holds origin-scoped finding fingerprints
    already reported (in this scan or an earlier repository scan), so identical
    origin/symlink/payload hits are kept once while every repository's own config and
    repo-relative values are still resolved and inspected.
    """
    found: list[dict] = []
    gitdir = _git_dir(repository)
    config_file = (gitdir if gitdir is not None else repository / ".git") / "config"
    try:
        returncode, stdout_text, stderr_text, truncated = _run_capture_bounded(
            [
                "git",
                "-C",
                str(repository),
                "-c",
                "core.quotePath=false",
                "config",
                "--null",
                "--list",
                "--show-origin",
            ],
            limit=MAX_GIT_CONFIG_OUTPUT,
        )
    except (OSError, ValueError, subprocess.SubprocessError) as exc:
        return [
            {
                "file": str(config_file),
                "line": 0,
                "status": True,
                "text": f"configuration could not be read ({exc.__class__.__name__}); NOT audited",
            }
        ]
    if truncated:
        found.append(
            {
                "file": str(config_file),
                "line": 0,
                "status": True,
                "text": (
                    "git config command timed out; NOT fully audited"
                    if _capture_timed_out(stderr_text)
                    else f"git config output exceeded {MAX_GIT_CONFIG_OUTPUT} bytes; NOT fully audited"
                ),
            }
        )
    if returncode != 0 and not truncated:
        detail = (stderr_text or "").strip().splitlines()
        return [
            {
                "file": str(config_file),
                "line": 0,
                "status": True,
                "text": (
                    f"git config exited {returncode}"
                    + (f": {detail[0][:120]}" if detail else "")
                    + "; configuration NOT audited"
                ),
            }
        ]
    # `--null` alternates records: `origin`, then `key\nvalue`. Splitting on NUL therefore yields
    # an even-length list of origins and payloads, not self-contained records.
    #
    # Every repository's local config reports the same literal origin `file:.git/config`, while
    # system/global origins are shared absolute paths. `seen_origins` holds origin-scoped finding
    # fingerprints already reported by earlier repository scans: identical origin/symlink/payload
    # hits are kept once, while every repository's per-record relative resolution still runs.
    local_origins: set[str] = set()
    already_seen = set(seen_origins) if seen_origins is not None else set()
    call_signatures: set[str] = set()

    def emit(origin_key: str, hits: list[dict]) -> None:
        for hit in hits:
            if seen_origins is not None:
                signature = "\0".join(
                    (
                        origin_key,
                        str(hit.get("file", "")),
                        str(hit.get("line", "")),
                        str(hit.get("text", "")),
                        str(bool(hit.get("status"))),
                    )
                )
                if signature in already_seen or signature in call_signatures:
                    continue
                call_signatures.add(signature)
            found.append(hit)

    fields = stdout_text.split("\0")
    for index in range(0, len(fields) - 1, 2):
        origin = fields[index]
        payload = fields[index + 1]
        if not origin or not payload:
            continue
        key, _, value = payload.partition("\n")
        # Git names the file a value came from. A global configuration whose own file is a link into
        # the tree carries no checkout path, so only the link chain reveals the dependency.
        origin_path: Path | None = None
        if origin.startswith("file:"):
            origin_path = Path(origin[len("file:") :])
            # `git -C` reports the local config as `file:.git/config`; that is relative to the
            # repository, not to the audit process's cwd.
            if not origin_path.is_absolute():
                origin_path = repository / origin_path
        origin_key = os.path.abspath(origin_path) if origin_path is not None else origin
        if origin_key not in local_origins:
            local_origins.add(origin_key)
            if origin_path is not None:
                emit(origin_key, _link_hits(origin_path, needle))
        # The configuration file itself can be the dependency: an origin inside the audited tree (a
        # global config reached through GIT_CONFIG_GLOBAL, for example) is removed with it, whatever
        # its values resolve to. Judged here so no later branch can skip it.
        origin_name = str(origin_path) if origin_path is not None else origin
        if _matches(origin, needle) or _matches(origin_name, needle):
            emit(
                origin_key,
                [{"file": origin_name, "line": 0, "text": f"configuration file ({key})"}],
            )
            continue
        if _matches(value, needle):
            emit(origin_key, [{"file": origin, "line": 0, "text": f"{key} = {value}"}])
            continue
        # A relative value can never contain an absolute needle as text, yet it can still point into
        # the tree. Git runs hooks from the worktree root (or $GIT_DIR for a bare repository), which
        # is what a relative `core.hooksPath` is relative to.
        candidates = _config_path_candidates(repository, key, value)
        # The preserved `..` spelling keeps link hops visible to `_link_hits`, but a plain relative
        # path that lands in the tree still matches only once lexically normalised.
        hit = next(
            (c for c in candidates if _matches(c, needle) or _matches(os.path.abspath(c), needle)),
            "",
        )
        if hit:
            emit(
                origin_key,
                [{"file": origin, "line": 0, "text": f"{key} = {value} (resolves to {hit})"}],
            )
            continue
        # Every base a relative value resolves against is inspected, not just the first: with two
        # execution bases the second one can be an external symlink into the tree, or hold a hook
        # that calls into it, while the first is perfectly clean.
        for resolved in candidates:
            # The normalized path can still lead into the tree through a symlinked parent, which a
            # lexical comparison cannot see: `hooks -> /opt/alias/hooks`, `/opt/alias -> /srv/old`.
            linked = _link_hits(Path(resolved), needle)
            if linked:
                record_hits: list[dict] = []
                for linked_hit in linked:
                    linked_record = dict(linked_hit)
                    linked_record["text"] = (
                        f"{key} = {value} — {linked_hit.get('text', '')}"
                    )
                    record_hits.append(linked_record)
                emit(origin_key, record_hits)
                continue
            # A configured hooks directory outside the roots is still a dependency: a hook in it can
            # invoke a script inside the tree, and only its path was ever judged.
            if key.strip().lower() == "core.hookspath":
                hook_dir = Path(resolved)
                hook_info, hook_error = _stat_or_none(hook_dir)
                if hook_error is not None:
                    emit(
                        origin_key,
                        [
                            {
                                "file": str(hook_dir),
                                "line": 0,
                                "status": True,
                                "text": (
                                    f"hooks path could not be examined "
                                    f"({hook_error.__class__.__name__}); NOT audited"
                                ),
                            }
                        ],
                    )
                    continue
                if hook_info is None or not stat.S_ISDIR(hook_info.st_mode):
                    continue
                hook_key = os.path.abspath(os.path.normpath(resolved))
                if seen_hook_dirs is not None:
                    if hook_key in seen_hook_dirs:
                        continue
                    seen_hook_dirs.add(hook_key)
                emit(origin_key, _scan_directory(hook_dir, needle))
    if seen_origins is not None:
        seen_origins.update(call_signatures)
    return found


def scan_git_config(repository: Path, needle: str) -> list[dict]:
    """Findings for Git configuration that points into the tree.

    Discovery prunes ``.git``, the pointer scan reads only the ``gitdir`` line, and neither
    ``git grep`` nor ``git ls-files`` reports configuration. A surviving repository with
    ``core.hooksPath = /srv/old/hooks`` therefore read as clean while deleting the tree removed its
    hooks. ``include.path``/``includeIf.*.path`` are followed with a bound, since an include is
    configuration too and can carry the reference.
    """
    found: list[dict] = []
    gitdir = _git_dir(repository)
    if gitdir is None:
        return found
    common = _common_git_dir(gitdir)
    pending: list[Path] = [common / "config"]
    worktree_config = gitdir / "config.worktree"
    worktree_info, worktree_error = _stat_or_none(worktree_config)
    if worktree_error is not None:
        found.append(
            {
                "file": str(worktree_config),
                "line": 0,
                "status": True,
                "text": (
                    f"could not be examined ({worktree_error.__class__.__name__}); NOT audited"
                ),
            }
        )
    elif worktree_info is not None:
        pending.append(worktree_config)
    visited: set[str] = set()
    section = ""
    while pending and len(visited) < MAX_ALTERNATE_CHAIN:
        config = pending.pop()
        key = str(config)
        if key in visited:
            continue
        visited.add(key)
        found.extend(_link_hits(config, needle))
        try:
            info = config.stat()
        except FileNotFoundError:
            continue
        except OSError as exc:
            found.append(
                {
                    "file": str(config),
                    "line": 0,
                    "status": True,
                    "text": f"could not be examined ({exc.__class__.__name__}); NOT audited",
                }
            )
            continue
        if not stat.S_ISREG(info.st_mode):
            continue
        try:
            raw, truncated = _read_metadata(config)
        except OSError as exc:
            found.append(
                {
                    "file": str(config),
                    "line": 0,
                    "status": True,
                    "text": f"could not be read ({exc.__class__.__name__}); NOT audited",
                }
            )
            continue
        if truncated:
            found.append(
                {
                    "file": str(config),
                    "line": 0,
                    "status": True,
                    "text": f"larger than {MAX_METADATA_BYTES} bytes; NOT fully audited",
                }
            )
        for number, line in enumerate(raw.decode("utf-8", "ignore").splitlines(), start=1):
            text = line.strip()
            if not text or text.startswith(("#", ";")):
                continue
            if _matches(text, needle):
                found.append({"file": str(config), "line": number, "text": text})
                continue
            if text.startswith("[") and text.endswith("]"):
                bracket = text[1:-1].strip()
                section = bracket.split(None, 1)[0].lower() if bracket else ""
                continue
            name, _, value = text.partition("=")
            key_l = name.strip().lower()
            full_key = (
                key_l
                if "." in key_l or not section
                else f"{section}.{key_l}"
            )
            raw_value = _strip_config_comment(value.strip()).strip('"')
            if (
                full_key
                in {"core.hookspath", "core.worktree", "core.excludesfile"}
                and raw_value
            ):
                path_hits: list[dict] = []
                for candidate in _config_path_candidates(
                    repository, full_key, raw_value
                ):
                    if _matches(candidate, needle) or _matches(
                        os.path.abspath(candidate), needle
                    ):
                        path_hits.append(
                            {"text": f"resolves to {candidate}"}
                        )
                        break
                    linked = _link_hits(Path(candidate), needle)
                    if linked:
                        path_hits.extend(linked)
                        if any(not item.get("status") for item in linked):
                            break
                for path_hit in path_hits:
                    hit = {
                        "file": str(config),
                        "line": number,
                        "text": (
                            f"{name.strip()} = {raw_value} — "
                            f"{path_hit.get('text', '')}"
                        ),
                    }
                    if path_hit.get("status"):
                        hit["status"] = True
                    found.append(hit)
                continue
            if key_l not in ("path",) or not value.strip():
                continue
            included = _strip_config_comment(value.strip()).strip('"')
            if not included:
                continue
            if included.startswith("~"):
                included_candidates = _resolve_tilde_path(
                    included, _home_roots()
                )
                if not included_candidates:
                    expanded, _error = _safe_expanduser(included)
                    included_candidates = (
                        [str(expanded)] if expanded is not None else [included]
                    )
            else:
                included_candidates = [included]
            matched_include = False
            discovered_includes: list[Path] = []
            include_statuses: list[dict] = []
            for expanded in included_candidates:
                lexical = os.path.abspath(
                    os.path.normpath(
                        expanded
                        if Path(expanded).is_absolute()
                        else str(config.parent / expanded)
                    )
                )
                if _matches(lexical, needle) or _matches(included, needle):
                    found.append(
                        {
                            "file": str(config),
                            "line": number,
                            "text": f"include -> {included}",
                        }
                    )
                    matched_include = True
                    break
                try:
                    real = str(Path(lexical).resolve())
                except (OSError, RuntimeError, ValueError):
                    include_statuses.append(
                        {
                            "file": str(config),
                            "line": number,
                            "status": True,
                            "text": "an included configuration could not be resolved; NOT audited",
                        }
                    )
                    continue
                if real != lexical and _matches(real, needle):
                    found.append(
                        {
                            "file": str(config),
                            "line": number,
                            "text": f"include -> {included} (resolves to {real})",
                        }
                    )
                    matched_include = True
                    break
                info, error = _stat_or_none(Path(lexical))
                if error is not None:
                    include_statuses.append(
                        {
                            "file": str(config),
                            "line": number,
                            "status": True,
                            "text": (
                                "an included configuration could not be examined "
                                f"({error.__class__.__name__}); NOT audited"
                            ),
                        }
                    )
                    continue
                if info is not None:
                    discovered_includes.append(Path(lexical))
            found.extend(include_statuses)
            if matched_include:
                continue
            pending.extend(discovered_includes)
    if pending:
        found.append(
            {
                "file": str(common / "config"),
                "line": 0,
                "status": True,
                "text": (
                    f"{len(pending)} configuration file(s) remained uninspected "
                    f"(include limit {MAX_ALTERNATE_CHAIN}); NOT fully audited"
                ),
            }
        )
    return found


def _tree_budget_start(path: Path) -> dict:
    return {
        "remaining": MAX_TREE_ENTRIES,
        "reported": False,
        "pruned": 0,
        "root": str(path),
    }


def _tree_entry_available(budget: dict, found: list[dict], path: Path) -> bool:
    if budget["remaining"] > 0:
        budget["remaining"] -= 1
        return True
    if not budget["reported"]:
        budget["reported"] = True
        found.append(
            {
                "file": str(path),
                "line": 0,
                "status": True,
                "text": (
                    f"more than {MAX_TREE_ENTRIES} directory entries; "
                    "NOT fully audited"
                ),
            }
        )
    return False


def _tree_policy_summary(budget: dict) -> list[dict]:
    if not budget["pruned"]:
        return []
    return [
        {
            "file": f"{budget['root']}/<{budget['pruned']} pruned directories>",
            "line": 0,
            "policy": True,
            "text": (
                "vendor/cache directories were pruned by name (SKIP_DIR_NAMES) as "
                "policy, not an unscanned root; pass an explicit root if one of them matters"
            ),
        }
    ]


def _scan_tree(
    path: Path,
    needle: str,
    depth: int = 0,
    *,
    budget: dict | None = None,
    _top: bool = True,
    prune: bool = True,
) -> list[dict]:
    """Judge a directory hierarchy, following links at every level but never descending one.

    ``_scan_directory`` calls ``scan_file`` on each entry, and that returns for a directory without
    looking inside — so a link one level down (``.git/refs/heads/main``) was never reached.

    ``prune=False`` disables the ``SKIP_DIR_NAMES`` vendor prune for the Git refs walk: a
    branch namespace (``refs/heads/build/x``) may legally carry a vendor name, and pruning
    one hid a loose ref that links into the audited tree. The entry budget still bounds the
    walk.
    """
    if budget is None:
        budget = _tree_budget_start(path)
    found = _link_hits(path, needle)
    path_info, path_error = _lstat_or_none(path)
    if path_error is not None:
        if not any(hit.get("status") for hit in found):
            found.append(
                {
                    "file": str(path),
                    "line": 0,
                    "status": True,
                    "text": (
                        f"path could not be examined "
                        f"({path_error.__class__.__name__}); NOT audited"
                    ),
                }
            )
        return found
    if path_info is not None and stat.S_ISLNK(path_info.st_mode):
        target_info, target_error = _stat_or_none(path)
        if target_error is not None:
            found.append(
                {
                    "file": str(path),
                    "line": 0,
                    "status": True,
                    "text": (
                        f"linked path could not be examined "
                        f"({target_error.__class__.__name__}); NOT audited"
                    ),
                }
            )
            return found
        if target_info is not None and stat.S_ISDIR(target_info.st_mode):
            # A caller can hand us a linked directory directly (for example a linked `.git/refs`).
            # Like linked subdirectories below, report the link and stop rather than walking the
            # linked tree in full.
            found.append(
                {
                    "file": str(path),
                    "line": 0,
                    "status": True,
                    "text": "linked directory not traversed; NOT audited",
                }
            )
            return found
    if depth > 32:
        # Stopping here without a word would certify everything below as clean: a ref link can sit
        # deeper than the bound in a valid branch namespace.
        found.append(
            {
                "file": str(path),
                "line": 0,
                "status": True,
                "text": "directory depth exceeded the traversal bound; NOT fully audited",
            }
        )
        return found
    # The open is guarded above; the iterator itself can still fail mid-listing.
    def _listing_error(exc: OSError) -> None:
        found.append(
            {
                "file": str(path),
                "line": 0,
                "status": True,
                "text": f"directory listing was interrupted ({exc.__class__.__name__}); NOT audited",
            }
        )

    try:
        entries = _scandir_paths(path, on_error=_listing_error)
    except FileNotFoundError:
        return found
    except OSError as exc:
        found.append(
            {
                "file": str(path),
                "line": 0,
                "status": True,
                "text": f"directory could not be listed ({exc.__class__.__name__}); NOT audited",
            }
        )
        return found
    for entry in entries:
        if not _tree_entry_available(budget, found, path):
            return found
        entry_info, entry_error = _lstat_or_none(entry)
        if entry_error is not None:
            found.append(
                {
                    "file": str(entry),
                    "line": 0,
                    "status": True,
                    "text": (
                        f"entry could not be examined "
                        f"({entry_error.__class__.__name__}); NOT audited"
                    ),
                }
            )
            continue
        if entry_info is None:
            continue
        if stat.S_ISLNK(entry_info.st_mode):
            found.extend(_link_hits(entry, needle))
            target_info, target_error = _stat_or_none(entry)
            if target_error is not None:
                found.append(
                    {
                        "file": str(entry),
                        "line": 0,
                        "status": True,
                        "text": (
                            f"linked entry could not be examined "
                            f"({target_error.__class__.__name__}); NOT audited"
                        ),
                    }
                )
                continue
            if target_info is not None and stat.S_ISDIR(target_info.st_mode):
                # A linked directory is not descended (loops), so its contents are uninspected. Saying
                # so keeps an unopened subtree from reading as a clean one.
                if prune and entry.name in SKIP_DIR_NAMES:
                    budget["pruned"] += 1
                else:
                    found.append(
                        {
                            "file": str(entry),
                            "line": 0,
                            "status": True,
                            "text": "linked directory not traversed; NOT audited",
                        }
                    )
            else:
                # The link itself was judged above; asking scan_file to check it again reported a
                # symlinked file under `.git/refs` or hooks twice.
                found.extend(scan_file(entry, needle, check_links=False))
            continue
        if stat.S_ISDIR(entry_info.st_mode):
            if prune and entry.name in SKIP_DIR_NAMES:
                budget["pruned"] += 1
                continue
            found.extend(
                _scan_tree(
                    entry,
                    needle,
                    depth + 1,
                    budget=budget,
                    _top=False,
                    prune=prune,
                )
            )
            continue
        found.extend(scan_file(entry, needle))
    if _top:
        found.extend(_tree_policy_summary(budget))
    return found


def _scan_directory(path: Path, needle: str, *, budget: dict | None = None) -> list[dict]:
    """Judge a directory and every entry in it, fail-closed.

    A hook directory is a dependency through its own links *and* through what its hook scripts do:
    a configured hook outside the roots that calls a script inside them breaks when the tree goes.
    """
    if budget is None:
        budget = _tree_budget_start(path)
    found = _link_hits(path, needle)
    path_info, path_error = _lstat_or_none(path)
    if path_error is not None:
        if not any(hit.get("status") for hit in found):
            found.append(
                {
                    "file": str(path),
                    "line": 0,
                    "status": True,
                    "text": (
                        f"path could not be examined "
                        f"({path_error.__class__.__name__}); NOT audited"
                    ),
                }
            )
        return found
    if path_info is not None and stat.S_ISLNK(path_info.st_mode):
        target_info, target_error = _stat_or_none(path)
        if target_error is not None:
            found.append(
                {
                    "file": str(path),
                    "line": 0,
                    "status": True,
                    "text": (
                        f"linked path could not be examined "
                        f"({target_error.__class__.__name__}); NOT audited"
                    ),
                }
            )
            return found
        if target_info is not None and stat.S_ISDIR(target_info.st_mode):
            found.append(
                {
                    "file": str(path),
                    "line": 0,
                    "status": True,
                    "text": "linked directory not traversed; NOT audited",
                }
            )
            return found
    # The open is guarded above; the iterator itself can still fail mid-listing.
    def _listing_error(exc: OSError) -> None:
        found.append(
            {
                "file": str(path),
                "line": 0,
                "status": True,
                "text": f"directory listing was interrupted ({exc.__class__.__name__}); NOT audited",
            }
        )

    try:
        entries = _scandir_paths(path, on_error=_listing_error)
    except FileNotFoundError:
        return found
    except OSError as exc:
        found.append(
            {
                "file": str(path),
                "line": 0,
                "status": True,
                "text": f"directory could not be listed ({exc.__class__.__name__}); NOT audited",
            }
        )
        return found
    for entry in entries:
        if not _tree_entry_available(budget, found, path):
            break
        entry_info, entry_error = _lstat_or_none(entry)
        if entry_error is not None:
            found.append(
                {
                    "file": str(entry),
                    "line": 0,
                    "status": True,
                    "text": (
                        f"entry could not be examined "
                        f"({entry_error.__class__.__name__}); NOT audited"
                    ),
                }
            )
            continue
        if entry_info is None:
            continue
        if stat.S_ISLNK(entry_info.st_mode):
            found.extend(_link_hits(entry, needle))
            target_info, target_error = _stat_or_none(entry)
            if target_error is not None:
                found.append(
                    {
                        "file": str(entry),
                        "line": 0,
                        "status": True,
                        "text": (
                            f"linked entry could not be examined "
                            f"({target_error.__class__.__name__}); NOT audited"
                        ),
                    }
                )
                continue
            if target_info is not None and stat.S_ISDIR(target_info.st_mode):
                if entry.name in SKIP_DIR_NAMES:
                    budget["pruned"] += 1
                else:
                    found.append(
                        {
                            "file": str(entry),
                            "line": 0,
                            "status": True,
                            "text": "linked directory not traversed; NOT audited",
                        }
                    )
            else:
                found.extend(scan_file(entry, needle, check_links=False))
            continue
        if stat.S_ISDIR(entry_info.st_mode):
            if entry.name in SKIP_DIR_NAMES:
                budget["pruned"] += 1
                continue
            # A hook can invoke a relative helper in a subdirectory; `scan_file` returns without
            # looking inside a directory, so that subtree was never inspected and read as clean.
            # `_scan_tree` recurses, reports links at every level and notes linked directories it
            # cannot descend.
            found.extend(
                _scan_tree(entry, needle, budget=budget, _top=False)
            )
        else:
            found.extend(scan_file(entry, needle))
    found.extend(_tree_policy_summary(budget))
    return found


def scan_git_common_dir(repository: Path, needle: str) -> list[dict]:
    """Findings for a linked worktree's ``commondir`` marker and the shared directory it names.

    A worktree borrows its object store from the common directory named in that file. The marker
    can be a symlink into the audited checkout, or name a shared directory inside it lexically, and
    nothing else reads the marker — discovery prunes ``.git`` and the other passes look at
    configuration, objects, hooks and refs. Deleting the tree then breaks the surviving worktree's
    shared-metadata pointer.
    """
    found: list[dict] = []
    gitdir = _git_dir(repository)
    if gitdir is None:
        return found
    marker = gitdir / "commondir"
    marker_info, marker_error = _lstat_or_none(marker)
    if marker_error is not None:
        return [
            *found,
            {
                "file": str(marker),
                "line": 0,
                "status": True,
                "text": f"could not be examined ({marker_error.__class__.__name__}); NOT audited",
            },
        ]
    if marker_info is None:
        return found
    found.extend(_link_hits(marker, needle))
    try:
        raw = _read_gitfile(marker)
    except OSError as exc:
        found.append(
            {
                "file": str(marker),
                "line": 0,
                "status": True,
                "text": f"commondir could not be read ({exc.__class__.__name__}); NOT audited",
            }
        )
        return found
    value = raw.decode("utf-8", "ignore").strip()
    if value:
        candidate = Path(value) if Path(value).is_absolute() else gitdir / value
        textual = os.path.abspath(os.path.normpath(str(candidate)))
        if _matches(textual, needle):
            found.append(
                {
                    "file": str(marker),
                    "line": 0,
                    "text": f"commondir = {value} (normalizes to {textual})",
                }
            )
        # The textual comparison is an addition; the filesystem inspection must keep symlink
        # components so a `/opt/alias/../shared` marker is followed the way Git and the kernel do.
        found.extend(_link_hits(candidate, needle))
    return found


def scan_git_refs(repository: Path, needle: str) -> list[dict]:
    """Findings for the repository's reference metadata.

    ``.git/refs`` and the worktree-local index linked into the audited checkout are invisible to
    every other pass: discovery prunes ``.git``, the configuration pass looks at config, the object
    pass at object stores and the hooks pass at hooks. Deleting the tree then removes the repository's
    branch refs or its index.

    The refs tree is never vendor-pruned: branch namespaces routinely use names such as
    ``build``, ``models`` or ``dist``, and pruning one as a vendor directory hid loose refs
    that point into the audited tree.
    """
    found: list[dict] = []
    gitdir = _git_dir(repository)
    if gitdir is None:
        return found
    common = _common_git_dir(gitdir)
    # A normal checkout has common == gitdir; walking the same refs tree twice reported every
    # nested symlink twice.
    for candidate in dict.fromkeys((common / "refs", gitdir / "refs")):
        candidate_info, candidate_error = _lstat_or_none(candidate)
        if candidate_error is not None:
            found.append(
                {
                    "file": str(candidate),
                    "line": 0,
                    "status": True,
                    "text": (
                        f"refs path could not be examined "
                        f"({candidate_error.__class__.__name__}); NOT audited"
                    ),
                }
            )
            continue
        if candidate_info is not None:
            found.extend(_scan_tree(candidate, needle, prune=False))
    for name in ("packed-refs", "HEAD", "FETCH_HEAD", "ORIG_HEAD"):
        # A linked worktree has its own HEAD and FETCH_HEAD in its worktree gitdir: the common
        # directory's copy is the owning checkout's and does not speak for this one.
        for directory in dict.fromkeys((common, gitdir)):
            path = directory / name
            path_info, path_error = _lstat_or_none(path)
            if path_error is not None:
                found.append(
                    {
                        "file": str(path),
                        "line": 0,
                        "status": True,
                        "text": (
                            f"ref path could not be examined "
                            f"({path_error.__class__.__name__}); NOT audited"
                        ),
                    }
                )
                continue
            if path_info is not None:
                found.extend(_link_hits(path, needle))
    # The worktree-local index can be linked into the audited tree too: discovery prunes `.git`,
    # and `git ls-files`/`git grep` read the index without reporting where it lives, so deletion
    # would remove the surviving checkout's index — staged state included.
    for index in dict.fromkeys((gitdir / "index", common / "index")):
        index_info, index_error = _lstat_or_none(index)
        if index_error is not None:
            found.append(
                {
                    "file": str(index),
                    "line": 0,
                    "status": True,
                    "text": (
                        f"index could not be examined "
                        f"({index_error.__class__.__name__}); NOT audited"
                    ),
                }
            )
            continue
        if index_info is not None:
            found.extend(_link_hits(index, needle))
    return found


def scan_git_hooks(repository: Path, needle: str) -> list[dict]:
    """Findings for the repository's default hooks directory.

    Discovery prunes ``.git``, and the configuration and object passes look at config and object
    stores, so a checkout whose ``.git/hooks`` is a link into the tree reads as clean — deleting the
    tree then removes hooks that were still active. The hooks directory, and every entry in it, are
    judged like any other path.
    """
    found: list[dict] = []
    gitdir = _git_dir(repository)
    if gitdir is None:
        return found
    hooks = _common_git_dir(gitdir) / "hooks"
    hooks_info, hooks_error = _lstat_or_none(hooks)
    if hooks_error is not None:
        return [
            *found,
            {
                "file": str(hooks),
                "line": 0,
                "status": True,
                "text": f"could not be examined ({hooks_error.__class__.__name__}); NOT audited",
            },
        ]
    if hooks_info is None:
        return found
    found.extend(_scan_directory(hooks, needle))
    return found


def _scan_object_subtrees(store: Path, needle: str) -> list[dict]:
    """Bounded link-only inventory of an object store's subdirectories.

    Loose objects live in ``objects/ab``, packs in ``objects/pack``. Only the store root, the pack
    directory and ``info/alternates`` were judged, so a loose-object directory symlinked into the
    audited tree — or a pack directory linked externally with a pack-file symlink inside it — was
    invisible: discovery prunes ``.git`` and no git command reports the object store as a reference.
    Every entry is inspected for links; a linked directory's immediate entries are inventoried too,
    and any subtree the bounds or an unreadable listing prevent is reported as incomplete.

    The listings are streamed through ``os.scandir`` and every discovered entry — queued or visited —
    draws from one shared budget, so a directory with millions of loose objects cannot be
    materialised in memory before the bound applies.
    """
    found: list[dict] = []
    remaining = MAX_OBJECT_ENTRIES
    exhausted = False

    def list_children(parent: Path, depth: int) -> list[tuple[Path, int]]:
        nonlocal remaining, exhausted
        try:
            iterator = os.scandir(parent)
        except FileNotFoundError:
            return []
        except OSError as exc:
            found.append(
                {
                    "file": str(parent),
                    "line": 0,
                    "status": True,
                    "text": f"object-store directory could not be listed ({exc.__class__.__name__}); NOT audited",
                }
            )
            return []
        children: list[tuple[Path, int]] = []
        try:
            for entry in iterator:
                try:
                    linked_entry = entry.is_symlink()
                    directory_entry = (
                        False
                        if linked_entry
                        else entry.is_dir(follow_symlinks=False)
                    )
                except OSError:
                    # Unknown d_type or an unreadable entry: keep it for lstat so the
                    # failure is reported, and account for it as an inspected entry.
                    linked_entry = True
                    directory_entry = False
                if not (linked_entry or directory_entry):
                    # A plain loose object/pack file is not a link and is not a
                    # directory. It does not consume the link/directory inventory
                    # budget and does not need to be queued.
                    continue
                if remaining <= 0:
                    exhausted = True
                    break
                remaining -= 1
                children.append((Path(entry.path), depth))
        finally:
            iterator.close()
        return children

    pending = list_children(store, 1)
    while pending:
        path, depth = pending.pop()
        try:
            info = path.lstat()
        except FileNotFoundError:
            continue
        except OSError as exc:
            found.append(
                {
                    "file": str(path),
                    "line": 0,
                    "status": True,
                    "text": (
                        f"object-store entry could not be examined "
                        f"({exc.__class__.__name__}); NOT audited"
                    ),
                }
            )
            continue
        linked = stat.S_ISLNK(info.st_mode)
        if linked:
            found.extend(_link_hits(path, needle))
        if stat.S_ISDIR(info.st_mode):
            is_dir = True
        elif linked:
            try:
                target_info = path.stat()
            except FileNotFoundError:
                is_dir = False
            except OSError as exc:
                found.append(
                    {
                        "file": str(path),
                        "line": 0,
                        "status": True,
                        "text": (
                            f"object-store entry could not be examined "
                            f"({exc.__class__.__name__}); NOT audited"
                        ),
                    }
                )
                continue
            else:
                is_dir = stat.S_ISDIR(target_info.st_mode)
        else:
            is_dir = False
        if not is_dir:
            continue
        if depth >= MAX_OBJECT_DEPTH:
            found.append(
                {
                    "file": str(path),
                    "line": 0,
                    "status": True,
                    "text": (
                        "linked object-store subtree not traversed (depth bound); NOT audited"
                        if linked
                        else "object-store directory at the depth bound not traversed; NOT audited"
                    ),
                }
            )
            continue
        children = list_children(path, depth + 1)
        if linked:
            # A linked directory's entries are inventoried for links; nested directories inside it are
            # reported rather than assumed clean, because following links through them can loop.
            for child, _ in children:
                try:
                    child_info = child.lstat()
                except FileNotFoundError:
                    continue
                except OSError as exc:
                    found.append(
                        {
                            "file": str(child),
                            "line": 0,
                            "status": True,
                            "text": (
                                f"object-store entry could not be examined "
                                f"({exc.__class__.__name__}); NOT audited"
                            ),
                        }
                    )
                    continue
                if stat.S_ISLNK(child_info.st_mode):
                    found.extend(_link_hits(child, needle))
                elif stat.S_ISDIR(child_info.st_mode):
                    found.append(
                        {
                            "file": str(child),
                            "line": 0,
                            "status": True,
                            "text": "directory inside a linked object-store subtree not traversed; NOT audited",
                        }
                    )
            continue
        pending.extend(children)
    if exhausted:
        found.append(
            {
                "file": str(store),
                "line": 0,
                "status": True,
                "text": f"more than {MAX_OBJECT_ENTRIES} object-store entries; NOT fully audited",
            }
        )
    return found


def _is_pointer_filename(name: str) -> bool:
    """True for editable-install/venv pointer files skipped by vendor pruning."""
    return name in POINTER_FILE_NAMES or name.endswith(".pth")


def _direct_url_path_values(text: str) -> tuple[list[str], str]:
    """Filesystem paths from a ``direct_url.json`` payload, plus a parse-error marker.

    The traversal is iterative so a deeply nested document cannot exceed Python's recursion
    limit in this helper; ``json.loads`` itself raises ``RecursionError`` for extreme nesting,
    and ``ValueError``/``TypeError`` for malformed input, all of which the caller reports as
    malformed metadata instead of letting the error escape or be swallowed.
    """
    try:
        data = json.loads(text)
    except RecursionError:
        return [], "RecursionError"
    except ValueError:
        return [], "ValueError"
    except TypeError:
        return [], "TypeError"
    paths: list[str] = []
    stack: list[tuple[object, int]] = [(data, 0)]
    while stack:
        node, depth = stack.pop()
        if depth > MAX_DIRECT_URL_DEPTH:
            return [], "nesting depth exceeded"
        if isinstance(node, str):
            if node.startswith("file:"):
                parsed = urlparse(node)
                if parsed.scheme == "file" and parsed.path:
                    value = unquote(parsed.path)
                    if value and value not in paths:
                        paths.append(value)
            elif node.startswith(("/", "~")) and node not in paths:
                paths.append(node)
        elif isinstance(node, dict):
            stack.extend((value, depth + 1) for value in reversed(list(node.values())))
        elif isinstance(node, list):
            stack.extend((item, depth + 1) for item in reversed(node))
    return paths, ""


def _pointer_path_values(pointer: Path, line: str) -> list[str]:
    """Path-like values in one line of a .pth or pyvenv.cfg pointer file."""
    if not line or line.startswith(("#", ";")):
        return []
    if pointer.name.endswith(".pth"):
        if line.startswith("import ") or line.startswith("import\t"):
            return []
        return [line]
    if pointer.name == "pyvenv.cfg":
        value = line.split("=", 1)[1].strip() if "=" in line else line
        if not value:
            return []
        try:
            words = shlex.split(value, posix=True)
        except ValueError:
            words = value.split()
        values: list[str] = []
        for word in words:
            candidate = word.strip("'\"")
            if (
                candidate.startswith(("/", "~"))
                or _unresolved_specifier(candidate)
            ) and candidate not in values:
                values.append(candidate)
        return values
    return []


def _line_containing(lines: list[str], value: str) -> int:
    """Return the 1-based line holding ``value`` literally, or 0 when no line does."""
    for number, line in enumerate(lines, start=1):
        if value in line:
            return number
    return 0


def _pointer_value_hits(
    pointer: Path,
    number: int,
    line: str,
    value: str,
    needle: str,
    *,
    base: Path | None = None,
    home_root=None,
) -> list[dict]:
    """Hits for one path value extracted from a pointer file."""
    hits: list[dict] = []
    if not value:
        return hits
    if _matches(value, needle):
        if _matches(line, needle):
            # The literal file scan already reports this raw spelling.
            return hits
        hits.append(
            {
                "file": str(pointer),
                "line": number,
                "text": f"{line[:120]} — {value}",
            }
        )
        return hits
    if _is_home_variable_path(value):
        resolved_homes = _resolve_home_variable(
            value, _home_roots(home_root)
        )
        if not resolved_homes:
            hits.append(
                {
                    "file": str(pointer),
                    "line": number,
                    "status": True,
                    "text": (
                        f"{line[:120]} — uses a home-directory shorthand; NOT audited"
                    ),
                }
            )
            return hits
        for resolved in resolved_homes:
            hits.extend(
                _pointer_value_hits(
                    pointer,
                    number,
                    line,
                    resolved,
                    needle,
                    home_root=home_root,
                )
            )
        return hits
    if value.startswith("~"):
        resolved_tildes = _resolve_tilde_path(
            value, _home_roots(home_root)
        )
        if not resolved_tildes:
            expanded, error = _safe_expanduser(value)
            if expanded is None:
                hits.append(
                    {
                        "file": str(pointer),
                        "line": number,
                        "status": True,
                        "text": (
                            f"{line[:120]} — uses a home-directory shorthand "
                            f"({error}); NOT audited"
                        ),
                    }
                )
                return hits
            resolved_tildes = [str(expanded)]
        for resolved in resolved_tildes:
            hits.extend(
                _pointer_value_hits(
                    pointer,
                    number,
                    line,
                    resolved,
                    needle,
                    home_root=home_root,
                )
            )
        return hits
    if not value.startswith("/"):
        if base is None:
            return hits
        value = os.path.abspath(os.path.normpath(os.path.join(str(base), value)))
    if _matches(value, needle):
        hits.append(
            {
                "file": str(pointer),
                "line": number,
                "text": f"{line[:120]} — {value}",
            }
        )
        return hits
    normalized = os.path.abspath(value)
    if normalized != value and _matches(normalized, needle):
        hits.append(
            {
                "file": str(pointer),
                "line": number,
                "text": f"{line[:120]} — normalizes to {normalized}",
            }
        )
        return hits
    for link_hit in _link_hits(Path(value), needle):
        hit = {
            "file": str(pointer),
            "line": number,
            "text": f"{line[:120]} — {link_hit.get('text', '')}",
        }
        if link_hit.get("status"):
            hit["status"] = True
        hits.append(hit)
    return hits


def _scan_pointer_file(
    path: Path,
    needle: str,
    *,
    check_links: bool = True,
    include_literal: bool = True,
    home_root=None,
) -> list[dict]:
    """Read one .pth/direct_url.json/pyvenv.cfg file and inspect its path values."""
    hits: list[dict] = []
    if check_links:
        hits.extend(_link_hits(path, needle))
    info, error = _stat_or_none(path)
    if error is not None:
        hits.append(
            {
                "file": str(path),
                "line": 0,
                "status": True,
                "text": (
                    f"pointer file could not be examined "
                    f"({error.__class__.__name__}); NOT audited"
                ),
            }
        )
        return hits
    if info is None or not stat.S_ISREG(info.st_mode):
        return hits
    try:
        with path.open("rb") as handle:
            raw = handle.read(MAX_METADATA_BYTES + 1)
    except FileNotFoundError:
        return hits
    except (OSError, ValueError) as exc:
        hits.append(
            {
                "file": str(path),
                "line": 0,
                "status": True,
                "text": (
                    f"pointer file could not be read "
                    f"({exc.__class__.__name__}); NOT audited"
                ),
            }
        )
        return hits
    if len(raw) > MAX_METADATA_BYTES:
        hits.append(
            {
                "file": str(path),
                "line": 0,
                "status": True,
                "text": (
                    f"larger than {MAX_METADATA_BYTES} bytes; pointer NOT audited"
                ),
            }
        )
        return hits
    text = raw.decode("utf-8", "ignore")
    # `git grep` runs with `-I`, so it skips a file it classifies as binary (a NUL in the first
    # 8000 bytes). Outside POINTER_DIR_NAMES the literal file scan normally reports raw matches
    # and this pass suppresses them to avoid duplicates; for a binary pointer file that
    # assumption is false, so report the literal match here instead of losing it.
    if b"\x00" in raw[:GIT_BINARY_PROBE_BYTES]:
        include_literal = True
    lines = text.splitlines()
    for number, line in enumerate(lines, start=1):
        stripped = line.strip()
        if not stripped:
            continue
        if _matches(line, needle):
            if include_literal:
                hits.append(
                    {
                        "file": str(path),
                        "line": number,
                        "text": stripped[:200],
                    }
                )
            continue
        for value in _pointer_path_values(path, stripped):
            hits.extend(
                _pointer_value_hits(
                    path,
                    number,
                    stripped,
                    value,
                    needle,
                    base=path.parent if path.name.endswith(".pth") else None,
                    home_root=home_root,
                )
            )
    if path.name == "direct_url.json":
        values, parse_error = _direct_url_path_values(text)
        if parse_error:
            hits.append(
                {
                    "file": str(path),
                    "line": 0,
                    "status": True,
                    "text": (
                        f"direct_url.json could not be parsed "
                        f"({parse_error}); NOT audited"
                    ),
                }
            )
        for value in values:
            line_number = _line_containing(lines, value)
            line_text = lines[line_number - 1].strip() if line_number else text[:120]
            hits.extend(
                _pointer_value_hits(
                    path,
                    line_number,
                    line_text,
                    value,
                    needle,
                    home_root=home_root,
                )
            )
    return hits


def _scan_pointer_tree(
    root: Path,
    needle: str,
    exclude_paths: list[Path] | None = None,
    *,
    home_root=None,
) -> list[dict]:
    """Inspect pointer files and links inside a pruned venv/local directory tree."""
    hits: list[dict] = []
    excluded = exclude_paths or []

    def _excluded(path: Path) -> bool:
        return any(path == item or item in path.parents for item in excluded)

    pending: list[tuple[Path, Path]] = []
    priority_pending: list[tuple[Path, Path]] = []
    visited: set[str] = set()
    budget = [MAX_POINTER_ENTRIES]
    directory_limit = min(MAX_POINTER_DIRECTORIES, MAX_POINTER_ENTRIES)
    directory_budget = [directory_limit]
    directory_reported = [False]

    def _queue_directory(
        path: Path, *, linked: bool, count: bool = True
    ) -> None:
        try:
            resolved = path.resolve()
        except (OSError, RuntimeError) as exc:
            hits.append(
                {
                    "file": str(path),
                    "line": 0,
                    "status": True,
                    "text": (
                        f"linked pointer directory could not be resolved "
                        f"({exc.__class__.__name__}); NOT audited"
                        if linked
                        else f"pointer directory could not be resolved "
                        f"({exc.__class__.__name__}); NOT audited"
                    ),
                }
            )
            return
        key = str(resolved)
        if key in visited:
            return
        priority = count and path.name in POINTER_DIR_NAMES
        if count and not priority:
            if directory_budget[0] <= 0:
                if not directory_reported[0]:
                    directory_reported[0] = True
                    hits.append(
                        {
                            "file": str(path),
                            "line": 0,
                            "status": True,
                            "text": (
                                f"more than {directory_limit} pointer directory entries; "
                                "NOT fully audited"
                            ),
                        }
                    )
                return
            directory_budget[0] -= 1
        visited.add(key)
        if priority:
            priority_pending.append((resolved, resolved))
        else:
            pending.append((resolved, resolved))

    root_info, root_error = _lstat_or_none(root)
    if root_error is not None:
        return [
            {
                "file": str(root),
                "line": 0,
                "status": True,
                "text": (
                    f"pointer directory could not be examined "
                    f"({root_error.__class__.__name__}); NOT audited"
                ),
            }
        ]
    if root_info is None:
        return hits
    if stat.S_ISLNK(root_info.st_mode):
        hits.extend(_link_hits(root, needle))
        target_info, target_error = _stat_or_none(root)
        if target_error is not None:
            hits.append(
                {
                    "file": str(root),
                    "line": 0,
                    "status": True,
                    "text": (
                        f"linked pointer directory target could not be examined "
                        f"({target_error.__class__.__name__}); NOT audited"
                    ),
                }
            )
            return hits
        if target_info is None:
            hits.append(
                {
                    "file": str(root),
                    "line": 0,
                    "status": True,
                    "text": (
                        "linked pointer directory target does not exist; NOT audited"
                    ),
                }
            )
            return hits
        if not stat.S_ISDIR(target_info.st_mode):
            hits.append(
                {
                    "file": str(root),
                    "line": 0,
                    "status": True,
                    "text": (
                        "linked pointer directory target is not a directory; NOT audited"
                    ),
                }
            )
            return hits
        _queue_directory(root, linked=True, count=False)
    elif not stat.S_ISDIR(root_info.st_mode):
        return hits
    else:
        _queue_directory(root, linked=False, count=False)
    while pending or priority_pending:
        if priority_pending:
            current, resolved_current = priority_pending.pop()
        else:
            current, resolved_current = pending.pop()
        if _excluded(current) or _excluded(resolved_current):
            continue
        def _pointer_listing_error(exc: OSError) -> None:
            hits.append(
                {
                    "file": str(current),
                    "line": 0,
                    "status": True,
                    "text": (
                        f"pointer directory listing was interrupted "
                        f"({exc.__class__.__name__}); NOT audited"
                    ),
                }
            )

        try:
            entries = _scandir_paths(current, on_error=_pointer_listing_error)
        except FileNotFoundError:
            continue
        except OSError as exc:
            hits.append(
                {
                    "file": str(current),
                    "line": 0,
                    "status": True,
                    "text": (
                        f"pointer directory could not be listed "
                        f"({exc.__class__.__name__}); NOT audited"
                    ),
                }
            )
            continue
        for entry in entries:
            if _excluded(entry):
                continue
            info, error = _lstat_or_none(entry)
            if error is not None:
                hits.append(
                    {
                        "file": str(entry),
                        "line": 0,
                        "status": True,
                        "text": (
                            f"pointer entry could not be examined "
                            f"({error.__class__.__name__}); NOT audited"
                        ),
                    }
                )
                continue
            if info is None:
                continue
            if (
                _is_pointer_filename(entry.name)
                or stat.S_ISLNK(info.st_mode)
                or (
                    stat.S_ISDIR(info.st_mode)
                    and entry.name in POINTER_DIR_NAMES
                )
            ):
                if budget[0] <= 0:
                    hits.append(
                        {
                            "file": str(root),
                            "line": 0,
                            "status": True,
                            "text": (
                                f"more than {MAX_POINTER_ENTRIES} pointer entries; "
                                "NOT fully audited"
                            ),
                        }
                    )
                    return hits
                budget[0] -= 1
            if stat.S_ISLNK(info.st_mode):
                hits.extend(_link_hits(entry, needle))
                target_info, target_error = _stat_or_none(entry)
                is_pointer_file = _is_pointer_filename(entry.name)
                if target_error is not None:
                    hits.append(
                        {
                            "file": str(entry),
                            "line": 0,
                            "status": True,
                            "text": (
                                "pointer file target could not be examined "
                                if is_pointer_file
                                else "linked pointer entry could not be examined "
                            )
                            + f"({target_error.__class__.__name__}); NOT audited",
                        }
                    )
                    continue
                if target_info is None:
                    hits.append(
                        {
                            "file": str(entry),
                            "line": 0,
                            "status": True,
                            "text": (
                                "linked pointer entry target does not exist; NOT audited"
                            ),
                        }
                    )
                    continue
                if stat.S_ISDIR(target_info.st_mode):
                    # A symlinked child directory (for example venvs/gpu) still holds
                    # pointer metadata; follow it with loop protection and the shared budget.
                    _queue_directory(entry, linked=True)
                    continue
                if is_pointer_file and stat.S_ISREG(target_info.st_mode):
                    hits.extend(
                        _scan_pointer_file(
                            entry,
                            needle,
                            check_links=False,
                            home_root=home_root,
                        )
                    )
                continue
            if stat.S_ISDIR(info.st_mode):
                _queue_directory(entry, linked=False)
            elif _is_pointer_filename(entry.name):
                hits.extend(
                    _scan_pointer_file(
                        entry, needle, home_root=home_root
                    )
                )
    return hits


def _repo_pointer_paths(repo: Path) -> tuple[list[str] | None, list[dict]]:
    """Bounded pointer-only inventory from git, instead of walking every checkout directory."""
    patterns = [
        ":(glob)**/*.pth",
        ":(glob)**/pyvenv.cfg",
        ":(glob)**/direct_url.json",
        *(
            pattern
            for name in sorted(POINTER_DIR_NAMES)
            for pattern in (
                f":(glob)**/{name}",
                f":(glob)**/{name}/*",
                f":(glob)**/{name}/*/*",
            )
        ),
    ]
    excluded_vendor = [
        f":(exclude,glob)**/{name}/**"
        for name in sorted(REPO_VENDOR_DIR_NAMES - POINTER_DIR_NAMES)
    ]
    try:
        code, text, error, truncated = _run_capture_bounded(
            [
                "git",
                "-C",
                str(repo),
                "ls-files",
                "-z",
                "--cached",
                "--others",
                "--",
                *patterns,
                *excluded_vendor,
            ],
            limit=MAX_INVENTORY_OUTPUT,
            errors="surrogateescape",
        )
    except (OSError, subprocess.SubprocessError) as exc:
        return None, [
            {
                "file": f"{repo}/<unaudited pointers>",
                "line": 0,
                "status": True,
                "text": (
                    f"git ls-files failed ({exc.__class__.__name__}); "
                    "pointer entries NOT audited"
                ),
            }
        ]
    hits: list[dict] = []
    if truncated:
        hits.append(
            {
                "file": f"{repo}/<unaudited pointers>",
                "line": 0,
                "status": True,
                "text": (
                    "git ls-files pointer inventory command timed out; "
                    "pointer entries NOT fully audited"
                    if _capture_timed_out(error)
                    else f"git ls-files pointer inventory exceeded "
                    f"{MAX_INVENTORY_OUTPUT} bytes; pointer entries NOT fully audited"
                ),
            }
        )
    elif code != 0:
        return None, [
            {
                "file": f"{repo}/<unaudited pointers>",
                "line": 0,
                "status": True,
                "text": (
                    f"git ls-files failed (exit {code}); pointer entries NOT audited"
                ),
            }
        ]
    if error.strip():
        hits.append(
            {
                "file": f"{repo}/<unaudited pointers>",
                "line": 0,
                "status": True,
                "text": (
                    "git ls-files reported diagnostics; pointer entries NOT fully audited"
                ),
            }
        )
    listed = text.split("\0")
    if listed and listed[-1] == "":
        listed.pop()
    return listed, hits


def _git_binary_attribute_paths(
    repo: Path, relative_paths: list[str]
) -> tuple[set[str], list[dict]]:
    """Paths Git's ``grep -I`` treats as binary through attributes rather than content.

    ``git grep -I`` skips a path whose ``diff`` attribute is unset (the ``binary`` macro or
    ``-diff``) or names a userdiff driver configured with ``diff.<driver>.binary=true``, even
    when the file is plain text. The pointer pass normally suppresses literal hits because the
    literal grep reports them; ask Git for this classification so a skipped pointer file
    reports its own literal hit instead of losing it. NUL-containing files are detected from
    their bytes in ``_scan_pointer_file()``.
    """
    binary: set[str] = set()
    hits: list[dict] = []
    if not relative_paths:
        return binary, hits
    attributes: dict[str, str] = {}
    for start in range(0, len(relative_paths), MAX_GIT_ATTR_BATCH):
        batch = relative_paths[start : start + MAX_GIT_ATTR_BATCH]
        try:
            code, text, error, truncated = _run_capture_bounded(
                [
                    "git",
                    "-C",
                    str(repo),
                    "check-attr",
                    "-z",
                    "diff",
                    "--",
                    *batch,
                ],
                limit=MAX_INVENTORY_OUTPUT,
                errors="surrogateescape",
            )
        except (OSError, subprocess.SubprocessError) as exc:
            hits.append(
                {
                    "file": f"{repo}/<unaudited pointers>",
                    "line": 0,
                    "status": True,
                    "text": (
                        f"git check-attr failed ({exc.__class__.__name__}); "
                        "binary pointer literal coverage NOT audited"
                    ),
                }
            )
            return set(relative_paths), hits
        if truncated:
            hits.append(
                {
                    "file": f"{repo}/<unaudited pointers>",
                    "line": 0,
                    "status": True,
                    "text": (
                        "git check-attr command timed out; "
                        "binary pointer literal coverage NOT audited"
                        if _capture_timed_out(error)
                        else f"git check-attr output exceeded {MAX_INVENTORY_OUTPUT} bytes; "
                        "binary pointer literal coverage NOT audited"
                    ),
                }
            )
            return set(relative_paths), hits
        if code != 0:
            detail = (error or "").strip().splitlines()
            hits.append(
                {
                    "file": f"{repo}/<unaudited pointers>",
                    "line": 0,
                    "status": True,
                    "text": (
                        f"git check-attr exited {code}"
                        + (f": {detail[0][:120]}" if detail else "")
                        + "; binary pointer literal coverage NOT audited"
                    ),
                }
            )
            return set(relative_paths), hits
        if error.strip():
            hits.append(
                {
                    "file": f"{repo}/<unaudited pointers>",
                    "line": 0,
                    "status": True,
                    "text": (
                        "git check-attr reported diagnostics; "
                        "binary pointer literal coverage NOT fully audited"
                    ),
                }
            )
            return set(relative_paths), hits
        fields = text.split("\0")
        for index in range(0, len(fields) - 2, 3):
            path, attribute, value = fields[index : index + 3]
            if path and attribute == "diff":
                attributes[path] = value
    drivers = {
        value
        for value in attributes.values()
        if value not in {"set", "unset", "unspecified"}
    }
    binary_drivers: set[str] = set()
    if drivers:
        try:
            code, text, error, truncated = _run_capture_bounded(
                [
                    "git",
                    "-C",
                    str(repo),
                    "config",
                    "--type=bool",
                    "--null",
                    "--get-regexp",
                    r"^diff\..+\.binary$",
                ],
                limit=MAX_GIT_CONFIG_OUTPUT,
            )
        except (OSError, subprocess.SubprocessError) as exc:
            hits.append(
                {
                    "file": f"{repo}/<unaudited pointers>",
                    "line": 0,
                    "status": True,
                    "text": (
                        f"git config could not classify binary pointer files "
                        f"({exc.__class__.__name__}); binary pointer literal coverage NOT audited"
                    ),
                }
            )
            return set(relative_paths), hits
        if truncated:
            hits.append(
                {
                    "file": f"{repo}/<unaudited pointers>",
                    "line": 0,
                    "status": True,
                    "text": (
                        "git config command timed out; "
                        "binary pointer literal coverage NOT audited"
                        if _capture_timed_out(error)
                        else f"git config output exceeded {MAX_GIT_CONFIG_OUTPUT} bytes; "
                        "binary pointer literal coverage NOT audited"
                    ),
                }
            )
            return set(relative_paths), hits
        if code not in (0, 1):
            detail = (error or "").strip().splitlines()
            hits.append(
                {
                    "file": f"{repo}/<unaudited pointers>",
                    "line": 0,
                    "status": True,
                    "text": (
                        f"git config exited {code} while classifying binary pointer files"
                        + (f": {detail[0][:120]}" if detail else "")
                        + "; binary pointer literal coverage NOT audited"
                    ),
                }
            )
            return set(relative_paths), hits
        driver_binary: dict[str, bool] = {}
        for record in text.split("\0"):
            key, separator, value = record.partition("\n")
            if (
                separator
                and key.startswith("diff.")
                and key.endswith(".binary")
                and value in {"true", "false"}
            ):
                driver_binary[key[len("diff.") : -len(".binary")]] = value == "true"
        binary_drivers.update(
            driver for driver, is_binary in driver_binary.items() if is_binary
        )
    for path, value in attributes.items():
        if value == "unset" or (
            value not in {"set", "unspecified"} and value in binary_drivers
        ):
            binary.add(path)
    return binary, hits


def _scan_repo_pointers(
    repo: Path,
    needle: str,
    exclude_paths: list[Path] | None = None,
    pointer_paths: list[str] | None = None,
    home_root=None,
) -> list[dict]:
    """Inspect pointer entries inside a checkout without walking every directory."""
    hits: list[dict] = []
    excluded = exclude_paths or []

    def _excluded(path: Path) -> bool:
        return any(path == item or item in path.parents for item in excluded)

    if pointer_paths is None:
        listed, listing_hits = _repo_pointer_paths(repo)
        hits.extend(listing_hits)
        if listed is None:
            return hits
        pointer_paths = listed
    candidates: list[tuple[Path, bool, bool, bool, str]] = []
    seen: set[str] = set()
    budget = [MAX_POINTER_ENTRIES]

    def _take_budget() -> bool:
        if budget[0] <= 0:
            hits.append(
                {
                    "file": str(repo),
                    "line": 0,
                    "status": True,
                    "text": (
                        f"more than {MAX_POINTER_ENTRIES} pointer entries; "
                        "NOT fully audited"
                    ),
                }
            )
            return False
        budget[0] -= 1
        return True

    for relative in pointer_paths:
        if not relative:
            continue
        clean = relative.rstrip("/")
        if not clean:
            continue
        parts = Path(clean).parts
        if not parts:
            continue
        entry = repo.joinpath(*parts)
        if _excluded(entry):
            continue
        pointer_index = next(
            (index for index, part in enumerate(parts) if part in POINTER_DIR_NAMES),
            None,
        )
        if pointer_index is not None:
            if any(
                part in REPO_SEARCH_SKIP for part in parts[:pointer_index]
            ):
                continue
            under_pointer_dir = True
        elif any(part in REPO_SEARCH_SKIP for part in parts[:-1]):
            continue
        else:
            under_pointer_dir = False
        is_pointer_name = _is_pointer_filename(parts[-1])
        is_pointer_dir_name = parts[-1] in POINTER_DIR_NAMES
        if not (under_pointer_dir or is_pointer_name or is_pointer_dir_name):
            continue
        if relative.endswith("/"):
            continue
        key = str(entry)
        if key not in seen:
            seen.add(key)
            candidates.append(
                (
                    entry,
                    is_pointer_name,
                    is_pointer_dir_name,
                    under_pointer_dir,
                    clean,
                )
            )
    binary_attribute_paths, attribute_hits = _git_binary_attribute_paths(
        repo,
        [
            clean
            for _entry, is_pointer_name, _is_dir, under_pointer_dir, clean in candidates
            if is_pointer_name and not under_pointer_dir
        ],
    )
    hits.extend(attribute_hits)
    for (
        entry,
        is_pointer_name,
        is_pointer_dir_name,
        under_pointer_dir,
        clean,
    ) in candidates:
        info, error = _lstat_or_none(entry)
        if error is not None:
            hits.append(
                {
                    "file": str(entry),
                    "line": 0,
                    "status": True,
                    "text": (
                        f"pointer entry could not be examined "
                        f"({error.__class__.__name__}); NOT audited"
                    ),
                }
            )
            continue
        if info is None:
            continue
        if not (
            is_pointer_name
            or is_pointer_dir_name
            or stat.S_ISLNK(info.st_mode)
        ):
            continue
        if not _take_budget():
            return hits
        if is_pointer_name:
            hits.extend(
                _scan_pointer_file(
                    entry,
                    needle,
                    check_links=True,
                    include_literal=(
                        under_pointer_dir or clean in binary_attribute_paths
                    ),
                    home_root=home_root,
                )
            )
        elif stat.S_ISLNK(info.st_mode):
            if is_pointer_dir_name:
                hits.extend(
                    _scan_pointer_tree(
                        entry,
                        needle,
                        excluded,
                        home_root=home_root,
                    )
                )
                continue
            target_info, target_error = _stat_or_none(entry)
            if (
                target_error is None
                and target_info is not None
                and stat.S_ISDIR(target_info.st_mode)
            ):
                hits.extend(
                    _scan_pointer_tree(
                        entry,
                        needle,
                        excluded,
                        home_root=home_root,
                    )
                )
            else:
                hits.extend(_link_hits(entry, needle))
                if target_error is not None:
                    hits.append(
                        {
                            "file": str(entry),
                            "line": 0,
                            "status": True,
                            "text": (
                                "linked pointer entry target could not be examined "
                                f"({target_error.__class__.__name__}); NOT audited"
                            ),
                        }
                    )
                elif target_info is None:
                    hits.append(
                        {
                            "file": str(entry),
                            "line": 0,
                            "status": True,
                            "text": (
                                "linked pointer entry target does not exist; NOT audited"
                            ),
                        }
                    )
    return hits


def scan_alternates(repository: Path, needle: str) -> list[dict]:
    """Findings for a checkout whose object database borrows from another repository.

    ``git clone --shared`` (and ``--reference``) records the borrowed object store in
    ``<gitdir>/objects/info/alternates``, one path per line. Those paths are relative to the
    **object database** (``<gitdir>/objects``), not to the checkout, and an alternate may itself
    carry alternates. ``git grep`` and ``git ls-files`` never read that file, so a surviving clone
    with clean worktree files certified a repository whose objects live in the tree being deleted —
    and deleting the tree corrupts the clone. Chains are followed with a bound; Git history is never
    traversed.
    """
    found: list[dict] = []
    gitdir = _git_dir(repository)
    if gitdir is None:
        return found
    pending: list[Path] = [_common_git_dir(gitdir) / "objects"]
    visited: set[str] = set()
    while pending and len(visited) < MAX_ALTERNATE_CHAIN:
        current = pending.pop()
        key = str(current)
        if key in visited:
            continue
        visited.add(key)
        # The object store itself can be the dependency: `.git/objects` as a directory symlink into
        # the tree leaves nothing behind in `info/alternates`, and discovery prunes `.git`, so this
        # was the one hop that neither the link walk nor the alternates walk looked at.
        found.extend(_link_hits(current, needle))
        # Loose-object directories and packs live below the store root: a link on any of them, on a
        # pack file, or inside a linked pack directory removes history on deletion, and only the
        # store root and `info/alternates` were inspected before.
        found.extend(_scan_object_subtrees(current, needle))
        index = current / "info" / "alternates"
        # The index file itself can be the dependency: a link to an alternates file means deleting
        # the tree removes the pointer that keeps the borrowed objects reachable.
        found.extend(_link_hits(index, needle))
        try:
            info = index.stat()
        except FileNotFoundError:
            continue
        except OSError as exc:
            found.append(
                {
                    "file": str(index),
                    "line": 0,
                    "status": True,
                    "text": f"could not be examined ({exc.__class__.__name__}); NOT audited",
                }
            )
            continue
        if not stat.S_ISREG(info.st_mode):
            continue
        try:
            raw, truncated = _read_metadata(index)
        except OSError as exc:
            found.append(
                {
                    "file": str(index),
                    "line": 0,
                    "status": True,
                    "text": f"could not be read ({exc.__class__.__name__}); NOT audited",
                }
            )
            continue
        if truncated:
            found.append(
                {
                    "file": str(index),
                    "line": 0,
                    "status": True,
                    "text": f"larger than {MAX_METADATA_BYTES} bytes; NOT fully audited",
                }
            )
        for entry in raw.decode("utf-8", "ignore").splitlines():
            entry = entry.strip()
            if not entry or entry.startswith("#"):
                continue
            # Keep `..` components: `/opt/alias/../objects` traverses the symlink `alias` on the
            # kernel before `..` applies; normalising it first erased that hop.
            if Path(entry).is_absolute():
                lexical = entry
            else:
                base = current if current.is_absolute() else Path(os.getcwd()) / current
                lexical = str(base / entry)
            if (
                _matches(lexical, needle)
                or _matches(os.path.abspath(lexical), needle)
                or _matches(entry, needle)
            ):
                found.append({"file": str(index), "line": 0, "text": f"alternate -> {entry}"})
                continue
            try:
                real = str(Path(lexical).resolve())
            except (OSError, RuntimeError, ValueError):
                found.append(
                    {
                        "file": str(index),
                        "line": 0,
                        "status": True,
                        "text": "an alternate object store could not be resolved; NOT audited",
                    }
                )
                continue
            if real != lexical and _matches(real, needle):
                found.append(
                    {
                        "file": str(index),
                        "line": 0,
                        "text": f"alternate -> {entry} (resolves to {real})",
                    }
                )
                continue
            pending.append(Path(lexical))
    # The bound protects against a hostile or cyclic graph; it must never turn into a silent gap.
    if pending:
        found.append(
            {
                "file": str(index) if pending else "<alternates>",
                "line": 0,
                "status": True,
                "text": (
                    f"{len(pending)} alternate object store(s) remained uninspected "
                    f"(chain limit {MAX_ALTERNATE_CHAIN}); NOT fully audited"
                ),
            }
        )
    return found


#: Unit directives whose value names a filesystem path. Systemd lets a unit depend on a directory
#: through a symlink outside the audited tree (`WorkingDirectory=/opt/active` while `/opt/active`
#: links into the tree); the literal text never spells the audited path, so the value has to be
#: resolved. Lists (paths, mounts) carry space-separated values; `-` ignores a missing path and `!`
#: negates a condition.
UNIT_EXEC_DIRECTIVES = {
    "ExecStart",
    "ExecStartPre",
    "ExecStartPost",
    "ExecReload",
    "ExecStop",
    "ExecStopPost",
    "ExecCondition",
}
UNIT_PATH_DIRECTIVES = {
    "WorkingDirectory",
    "RootDirectory",
    "RootImage",
    "EnvironmentFile",
    "PIDFile",
    "StandardInput",
    "StandardOutput",
    "StandardError",
    "RequiresMountsFor",
    "ReadWritePaths",
    "ReadOnlyPaths",
    "InaccessiblePaths",
    "BindPaths",
    "BindReadOnlyPaths",
    "MountImages",
    "ExtensionImages",
    "ExtensionDirectories",
    "LoadCredential",
    "LoadCredentialEncrypted",
    "ListenFIFO",
    "ListenSequentialPacket",
    "ListenStream",
    "ListenDatagram",
    "ProtectSystem",
    "ProtectHome",
    "TemporaryFileSystem",
    # .path units watch a path; .mount/.automount units name the source and mount point.
    "PathExists",
    "PathExistsGlob",
    "PathChanged",
    "PathModified",
    "DirectoryNotEmpty",
    "What",
    "Where",
    "StateDirectory",
    "RuntimeDirectory",
    "LogsDirectory",
    "CacheDirectory",
    "ConfigurationDirectory",
    "ConditionPathExists",
    "ConditionPathExistsGlob",
    "ConditionPathIsDirectory",
    "ConditionPathIsSymbolicLink",
    "ConditionPathIsMountPoint",
    "ConditionPathIsReadWrite",
    "ConditionDirectoryNotEmpty",
    "ConditionFileNotEmpty",
    "ConditionFileIsExecutable",
    "AssertPathExists",
    "AssertPathExistsGlob",
    "AssertPathIsDirectory",
    "AssertPathIsSymbolicLink",
    "AssertPathIsMountPoint",
    "AssertPathIsReadWrite",
    "AssertDirectoryNotEmpty",
    "AssertFileNotEmpty",
    "AssertFileIsExecutable",
} | UNIT_EXEC_DIRECTIVES

#: `Environment=` values are arbitrary environment strings, not paths. Only a specifier-bearing
#: value that contains a path separator is retained: it may name a path the audit cannot resolve.
UNIT_ENVIRONMENT_DIRECTIVES = {"Environment"}

#: `Standard*` directives may name a file through a stream scheme instead of taking the raw path.
UNIT_STREAM_DIRECTIVES = {"StandardInput", "StandardOutput", "StandardError"}
UNIT_STREAM_PATH_SCHEMES = {"file", "append", "truncate"}

#: Directives whose value is a glob pattern; systemd watches every path it expands to.
#: `EnvironmentFile=` accepts globs too; its matches are both link-inspected and content-scanned.
UNIT_GLOB_DIRECTIVES = {
    "PathExistsGlob",
    "ConditionPathExistsGlob",
    "AssertPathExistsGlob",
    "EnvironmentFile",
}
#: Type-wide drop-in directories (`service.d`, `socket.d`, ...): systemd reads them for every
#: unit of that type, besides the per-unit `<name>.<type>.d/` form.
UNIT_TYPE_DROPIN_DIRS = {
    f"{suffix[1:]}.d"
    for suffix in (
        ".service",
        ".socket",
        ".device",
        ".mount",
        ".automount",
        ".swap",
        ".target",
        ".path",
        ".timer",
        ".slice",
        ".scope",
    )
}
#: File-name suffixes of systemd unit files; a `.conf` drop-in lives under `<unit>.d/`.
UNIT_FILE_SUFFIXES = {
    ".service",
    ".socket",
    ".device",
    ".mount",
    ".automount",
    ".swap",
    ".target",
    ".path",
    ".timer",
    ".slice",
    ".scope",
}
#: Bound on directory entries inspected while expanding glob directive values.
MAX_GLOB_ENTRIES = 5000
#: Glob metacharacters systemd treats as wildcards.
UNIT_GLOB_MAGIC = re.compile(r"[*?\[]")

#: Binding directives take `source[:destination[:options]]` per space-separated entry; only the
#: source and destination are paths. `TemporaryFileSystem=` takes `path[:options]`.
UNIT_BIND_DIRECTIVES = {
    "BindPaths",
    "BindReadOnlyPaths",
    "MountImages",
    "ExtensionImages",
}
UNIT_TEMPFS_DIRECTIVES = {"TemporaryFileSystem"}
#: `LoadCredential=` takes `ID[:PATH]`; only the optional PATH part is a filesystem path.
UNIT_CREDENTIAL_DIRECTIVES = {"LoadCredential", "LoadCredentialEncrypted"}
#: A colon systemd did not escape (`\:` belongs to the path itself).
UNESCAPED_COLON = re.compile(r"(?<!\\):")


def _split_binding(token: str, limit: int = 2) -> list[str]:
    """The path parts of a binding/temporary-filesystem value, colons and escaped colons handled."""
    pieces = UNESCAPED_COLON.split(token, maxsplit=limit)
    return [piece.replace("\\:", ":") for piece in pieces]


def _split_environment_paths(value: str) -> list[str]:
    """Path components of a colon-separated environment value (`\\:` escapes a colon)."""
    return [piece.replace("\\:", ":") for piece in UNESCAPED_COLON.split(value) if piece]


def _shell_embedded_paths(command: str) -> list[str]:
    """Absolute, home-relative and specifier-bearing path words inside a shell command string."""
    try:
        lexer = shlex.shlex(command, posix=True, punctuation_chars=";&|<>()")
        lexer.whitespace_split = True
        words = list(lexer)
    except ValueError:
        words = command.split()
    paths: list[str] = []
    for word in words:
        value = word.strip("'\"()<>;&|")
        value = re.sub(r"^\d*[<>]+", "", value)
        if not value:
            continue
        candidates = [value]
        if "=" in value:
            candidates.append(value.split("=", 1)[1])
        for candidate in candidates:
            for component in _split_environment_paths(candidate):
                component = component.strip("'\"()<>;&|")
                if not component:
                    continue
                if (
                    component.startswith(("/", "~"))
                    or _is_home_variable_path(component)
                    or _unresolved_specifier(component)
                ) and component not in paths:
                    paths.append(component)
    return paths


#: C-style escapes systemd accepts in unit values (systemd.syntax(7)).
SYSTEMD_ESCAPES = {
    "a": "\a",
    "b": "\b",
    "f": "\f",
    "n": "\n",
    "r": "\r",
    "t": "\t",
    "v": "\v",
    "s": " ",
    "\\": "\\",
    '"': '"',
    "'": "'",
}


def _contains_nul_escape(value: str) -> bool:
    """True when a systemd string contains an escape that decodes to NUL."""
    index = 0
    while index < len(value):
        if value[index] != "\\" or index + 1 >= len(value):
            index += 1
            continue
        nxt = value[index + 1]
        if nxt == "^" and index + 2 < len(value) and value[index + 2] == "@":
            return True
        if nxt in SYSTEMD_ESCAPES:
            index += 2
        elif nxt == "x" and re.fullmatch(r"[0-9A-Fa-f]{2}", value[index + 2 : index + 4]):
            if int(value[index + 2 : index + 4], 16) == 0:
                return True
            index += 4
        elif nxt in "01234567":
            end = index + 1
            while end < len(value) and end < index + 4 and value[end] in "01234567":
                end += 1
            if int(value[index + 1 : end], 8) == 0:
                return True
            index = end
        elif nxt == "u" and re.fullmatch(r"[0-9A-Fa-f]{4}", value[index + 2 : index + 6]):
            if int(value[index + 2 : index + 6], 16) == 0:
                return True
            index += 6
        elif nxt == "U" and re.fullmatch(r"[0-9A-Fa-f]{8}", value[index + 2 : index + 10]):
            if int(value[index + 2 : index + 10], 16) == 0:
                return True
            index += 10
        else:
            index += 2
    return False


def _decode_systemd_escapes(value: str) -> str:
    r"""Decode systemd C-style escapes (`\x20`, `\s`, octal, `\u`/`\U`, ...)."""
    out: list[str] = []
    index = 0
    while index < len(value):
        char = value[index]
        if char != "\\" or index + 1 >= len(value):
            out.append(char)
            index += 1
            continue
        nxt = value[index + 1]
        if nxt in SYSTEMD_ESCAPES:
            out.append(SYSTEMD_ESCAPES[nxt])
            index += 2
        elif nxt == "^" and index + 2 < len(value) and value[index + 2] == "@":
            out.append(value[index : index + 3])
            index += 3
        elif nxt == "x" and re.fullmatch(r"[0-9A-Fa-f]{2}", value[index + 2 : index + 4]):
            codepoint = int(value[index + 2 : index + 4], 16)
            if codepoint == 0:
                out.append(value[index : index + 4])
            else:
                out.append(chr(codepoint))
            index += 4
        elif nxt in "01234567":
            end = index + 1
            while end < len(value) and end < index + 4 and value[end] in "01234567":
                end += 1
            codepoint = int(value[index + 1 : end], 8)
            if codepoint == 0:
                out.append(value[index:end])
            else:
                out.append(chr(codepoint))
            index = end
        elif nxt == "u" and re.fullmatch(r"[0-9A-Fa-f]{4}", value[index + 2 : index + 6]):
            codepoint = int(value[index + 2 : index + 6], 16)
            if codepoint == 0 or 0xD800 <= codepoint <= 0xDFFF:
                out.append(value[index : index + 6])
            else:
                out.append(chr(codepoint))
            index += 6
        elif nxt == "U" and re.fullmatch(r"[0-9A-Fa-f]{8}", value[index + 2 : index + 10]):
            codepoint = int(value[index + 2 : index + 10], 16)
            if (
                codepoint == 0
                or codepoint > 0x10FFFF
                or 0xD800 <= codepoint <= 0xDFFF
            ):
                out.append(value[index : index + 10])
            else:
                out.append(chr(codepoint))
            index += 10
        else:
            out.append(char)
            out.append(nxt)
            index += 2
    return "".join(out)


def _systemd_split(value: str) -> list[str]:
    r"""Split a unit value the way systemd does: quotes and C-style escapes, not shell words.

    ``shlex.split`` removed the backslash of ``\x20`` instead of decoding it to a space, so
    ``WorkingDirectory=/opt/active\x20dir`` was inspected as ``/opt/activex20dir`` and the
    dependency was missed.
    """
    tokens: list[str] = []
    current: list[str] = []
    quote = ""
    index = 0
    while index < len(value):
        char = value[index]
        if quote:
            if char == quote:
                quote = ""
                index += 1
            elif char == "\\" and index + 1 < len(value):
                current.append(char)
                current.append(value[index + 1])
                index += 2
            else:
                current.append(char)
                index += 1
        elif char in "\"'":
            quote = char
            index += 1
        elif char.isspace():
            if current:
                tokens.append("".join(current))
                current = []
            index += 1
        elif char == "\\" and index + 1 < len(value):
            current.append(char)
            current.append(value[index + 1])
            index += 2
        else:
            current.append(char)
            index += 1
    if current:
        tokens.append("".join(current))
    return [_decode_systemd_escapes(token) for token in tokens]


def _unresolved_specifier(value: str) -> bool:
    """True when a unit value still holds a systemd specifier (`%h`, `%i`, `%t`, ..., not `%%`)."""
    return "%" in value.replace("%%", "")


def _unit_path_values(line: str) -> list[tuple[str, str]]:
    """The (directive, path) pairs a unit directive line names, prefixes stripped.

    Absolute paths, unresolved specifiers and home-directory shorthands (`~`, `~user`) are
    returned: the last two need context the audit does not resolve and must be reported as
    incomplete coverage instead of being dropped.
    """
    key, separator, raw = line.partition("=")
    if not separator:
        return []
    key = key.strip()
    if key not in UNIT_PATH_DIRECTIVES and key not in UNIT_ENVIRONMENT_DIRECTIVES:
        return []
    value = raw.strip()
    if not value:
        return []
    if key in UNIT_CREDENTIAL_DIRECTIVES:
        candidates = []
        for token in _systemd_split(value):
            parts = _split_binding(token, limit=1)
            if len(parts) >= 2 and parts[0] and parts[1]:
                candidates.append(parts[1])
    elif key in UNIT_ENVIRONMENT_DIRECTIVES:
        candidates = _systemd_split(value)
    elif key in UNIT_EXEC_DIRECTIVES:
        tokens = _systemd_split(value)
        if not tokens:
            return []
        candidates = [tokens[0].lstrip("-@+!:")]
        for index, token in enumerate(tokens[1:], start=1):
            candidates.append(token)
            previous = tokens[index - 1]
            is_shell_command = previous == "-c" or (
                previous.startswith("-")
                and not previous.startswith("--")
                and "c" in previous[1:]
            )
            if "=" in token and not is_shell_command:
                # `ExecStart=/usr/bin/env --chdir=/opt/active /usr/bin/true`: the option's value
                # is a path even though the token itself starts with `--`, not `/`.
                option_value = token.split("=", 1)[1]
                if (
                    option_value.startswith(("/", "~"))
                    or _is_home_variable_path(option_value)
                    or _unresolved_specifier(option_value)
                ):
                    candidates.append(option_value)
            if is_shell_command:
                # `ExecStart=/bin/sh -c 'cd /opt/active && ./run'`: the quoted shell command is one
                # token, so its embedded paths need extracting and inspecting individually.
                candidates.extend(_shell_embedded_paths(token))
    else:
        if key in UNIT_STREAM_DIRECTIVES:
            tokens = _systemd_split(value)
            if not tokens:
                return []
            candidates = []
            for index, token in enumerate(tokens):
                if index == 0 and ":" in token:
                    scheme, _, rest = token.partition(":")
                    if scheme not in UNIT_STREAM_PATH_SCHEMES:
                        return []
                    token = rest.strip()
                candidates.append(token)
        else:
            if key.startswith(("Condition", "Assert")):
                # Conditions support both the negation prefix `!` and the trigger prefix `|`.
                value = value.lstrip("!|")
            candidates = _systemd_split(value)
    paths: list[tuple[str, str]] = []
    for token in candidates:
        while (
            key not in UNIT_EXEC_DIRECTIVES
            and key not in UNIT_ENVIRONMENT_DIRECTIVES
            and token[:1] in ("-", "+")
        ):
            # `-` ignores a missing path; `+` keeps the path in the namespace (ReadWritePaths=+…).
            token = token[1:]
        if key in UNIT_BIND_DIRECTIVES:
            # source[:destination[:options]] — options are not paths.
            values = _split_binding(token, limit=2)[:2]
        elif key in UNIT_TEMPFS_DIRECTIVES:
            values = _split_binding(token, limit=1)[:1]
        elif key in UNIT_ENVIRONMENT_DIRECTIVES:
            # `Environment=KEY=/opt/active` names a path in the value after `=`, not in the whole
            # assignment token; colon-separated lists (PATH=...) name several paths.
            values = _split_environment_paths(
                token.split("=", 1)[1] if "=" in token else token
            )
        else:
            values = [token]
        for value in values:
            if key in UNIT_ENVIRONMENT_DIRECTIVES:
                if value and (
                    value.startswith(("/", "~"))
                    or _is_home_variable_path(value)
                    or (_unresolved_specifier(value) and "/" in value)
                ):
                    if (key, value) not in paths:
                        paths.append((key, value))
                continue
            if value and (
                value.startswith(("/", "~"))
                or _is_home_variable_path(value)
                or _unresolved_specifier(value)
            ):
                if (key, value) not in paths:
                    paths.append((key, value))
    return paths


def _directive_hit(unit: Path, number: int, line: str, hit: dict) -> dict:
    """A unit directive hit carrying the line and the link evidence behind it."""
    detail = f"{line.strip()[:120]} — {hit.get('text', '')}"
    result = {"file": str(unit), "line": number, "text": detail}
    if hit.get("status"):
        result["status"] = True
    return result


def _expand_unit_glob(
    pattern: str, remaining: list[int]
) -> tuple[list[Path], list[Path], bool]:
    """Expand a systemd path glob under a shared entry budget.

    Returns ``(matches, intermediate_symlinks, incomplete)``. The walk descends component by
    component: literal components are joined, wildcard components match the entries of each
    current directory. An unreadable directory or an exhausted budget marks coverage incomplete
    instead of returning a partial match list as if it were the whole set.
    """
    parts = Path(_collapse_leading_slashes(pattern)).parts
    if not parts or parts[0] != "/":
        return [], [], False
    roots = [Path("/")]
    intermediates: list[Path] = []
    incomplete = False
    for index, component in enumerate(parts[1:]):
        next_roots: list[Path] = []
        if UNIT_GLOB_MAGIC.search(component):
            for base in roots:
                try:
                    iterator = os.scandir(base)
                except NotADirectoryError:
                    # An earlier wildcard matched a regular file: it has no children to list,
                    # which is "no match" here, not skipped coverage.
                    continue
                except OSError:
                    incomplete = True
                    continue
                exhausted = False
                try:
                    for entry in iterator:
                        if remaining[0] <= 0:
                            exhausted = True
                            break
                        remaining[0] -= 1
                        if fnmatch.fnmatchcase(entry.name, component):
                            next_roots.append(base / entry.name)
                finally:
                    iterator.close()
                if exhausted:
                    incomplete = True
                    break
        else:
            for base in roots:
                candidate = base / component
                candidate_info, candidate_error = _lstat_or_none(candidate)
                if candidate_error is not None:
                    if isinstance(candidate_error, NotADirectoryError):
                        # An earlier wildcard matched a regular file; it cannot contain this
                        # component. That is "no match", not missing coverage.
                        continue
                    incomplete = True
                    continue
                if candidate_info is not None:
                    next_roots.append(candidate)
        roots = next_roots
        if index < len(parts) - 2:
            for path in next_roots:
                path_info, path_error = _lstat_or_none(path)
                if path_error is not None:
                    incomplete = True
                    continue
                if path_info is not None and stat.S_ISLNK(path_info.st_mode):
                    intermediates.append(path)
        if not roots:
            break
    return roots, intermediates, incomplete


def _environment_directory_hits(
    directory: Path, needle: str, seen: set[str], home_root=None
) -> list[dict]:
    """Content hits for a directory named by EnvironmentFile=.

    systemd reads every file when the directive names a directory. Each file goes through the
    bounded regular-file rules in ``scan_file``; links are inspected, and unlistable directories,
    the depth bound and the entry budget are reported as incomplete coverage.
    """
    found: list[dict] = []
    budget = [MAX_GLOB_ENTRIES]
    visited: set[str] = set()

    def walk(current: Path, depth: int) -> None:
        try:
            key = str(current.resolve())
        except (OSError, RuntimeError, ValueError):
            found.append(
                {
                    "file": str(current),
                    "line": 0,
                    "status": True,
                    "text": "environment directory could not be resolved; NOT audited",
                }
            )
            return
        if key in visited:
            return
        visited.add(key)
        if depth > 32:
            found.append(
                {
                    "file": str(current),
                    "line": 0,
                    "status": True,
                    "text": "environment directory depth exceeded the traversal bound; NOT audited",
                }
            )
            return
        def _environment_listing_error(exc: OSError) -> None:
            found.append(
                {
                    "file": str(current),
                    "line": 0,
                    "status": True,
                    "text": (
                        f"environment directory listing was interrupted "
                        f"({exc.__class__.__name__}); NOT audited"
                    ),
                }
            )

        try:
            entries = _scandir_paths(current, on_error=_environment_listing_error)
        except OSError as exc:
            found.append(
                {
                    "file": str(current),
                    "line": 0,
                    "status": True,
                    "text": f"environment directory could not be listed ({exc.__class__.__name__}); NOT audited",
                }
            )
            return
        for entry in entries:
            if budget[0] <= 0:
                found.append(
                    {
                        "file": str(current),
                        "line": 0,
                        "status": True,
                        "text": f"environment directory exceeded {MAX_GLOB_ENTRIES} entries; NOT fully audited",
                    }
                )
                return
            budget[0] -= 1
            entry_info, entry_error = _lstat_or_none(entry)
            if entry_error is not None:
                found.append(
                    {
                        "file": str(entry),
                        "line": 0,
                        "status": True,
                        "text": (
                            f"environment entry could not be examined "
                            f"({entry_error.__class__.__name__}); NOT audited"
                        ),
                    }
                )
                continue
            if entry_info is None:
                continue
            linked = stat.S_ISLNK(entry_info.st_mode)
            if linked:
                found.extend(_link_hits(entry, needle))
            if stat.S_ISDIR(entry_info.st_mode):
                walk(entry, depth + 1)
                continue
            if linked:
                target_info, target_error = _stat_or_none(entry)
                if target_error is not None:
                    found.append(
                        {
                            "file": str(entry),
                            "line": 0,
                            "status": True,
                            "text": (
                                f"environment entry could not be examined "
                                f"({target_error.__class__.__name__}); NOT audited"
                            ),
                        }
                    )
                    continue
                if target_info is not None and stat.S_ISDIR(target_info.st_mode):
                    walk(entry, depth + 1)
                    continue
            found.extend(
                _environment_content_hits(entry, needle, seen, home_root=home_root)
            )

    walk(directory, 0)
    return found


def _environment_content_hits(
    path: Path, needle: str, seen: set[str], home_root=None
) -> list[dict]:
    """Content hits for one EnvironmentFile path, bounded and deduplicated by resolved identity.

    ``scan_file(..., check_links=False, unit_semantics=False)`` contributes the file's own lines
    and the bounded-read/type status notes; link hits are attached to the unit directive by the
    caller. An environment file is never parsed as a unit, so two files naming each other cannot
    recurse, and the ``seen`` set stops a glob and a literal directive scanning it twice.
    """
    try:
        identity = str(path.resolve())
    except (OSError, RuntimeError, ValueError):
        return [
            {
                "file": str(path),
                "line": 0,
                "status": True,
                "text": "environment file could not be resolved; NOT audited",
            }
        ]
    if identity in seen:
        return []
    seen.add(identity)
    path_info, path_error = _stat_or_none(path)
    if path_error is not None:
        return [
            {
                "file": str(path),
                "line": 0,
                "status": True,
                "text": (
                    f"environment file could not be examined "
                    f"({path_error.__class__.__name__}); NOT audited"
                ),
            }
        ]
    if path_info is not None and stat.S_ISDIR(path_info.st_mode):
        return _environment_directory_hits(path, needle, seen, home_root=home_root)
    return scan_file(
        path,
        needle,
        check_links=False,
        unit_semantics=False,
        environment_semantics=True,
        home_root=home_root,
    )


def _execution_content_hits(
    path: Path, needle: str, seen: set[str], home_root=None
) -> list[dict]:
    """Content hits for one execution path (the executable or an absolute script argument).

    ``scan_file(..., check_links=False, unit_semantics=False)`` contributes lines and the
    bounded-read/type status notes; link hits are attached to the unit directive by the caller.
    An execution file is never parsed as a unit, so two paths naming each other cannot recurse,
    and the ``seen`` set stops repeated Exec* directives scanning the same file twice.
    """
    try:
        identity = str(path.resolve())
    except (OSError, RuntimeError, ValueError):
        return [
            {
                "file": str(path),
                "line": 0,
                "status": True,
                "text": "execution path could not be resolved; NOT audited",
            }
        ]
    if identity in seen:
        return []
    seen.add(identity)
    return scan_file(
        path, needle, check_links=False, unit_semantics=False, home_root=home_root
    )


def _unit_glob_hits(
    unit: Path,
    number: int,
    line: str,
    pattern: str,
    needle: str,
    remaining: list[int],
    *,
    environment: bool = False,
    seen_env: set[str] | None = None,
    home_root=None,
) -> list[dict]:
    """Hits for a glob-valued directive whose expanded paths link into the audited tree."""
    found: list[dict] = []
    matches, intermediates, incomplete = _expand_unit_glob(pattern, remaining)
    seen: set[tuple[str, str]] = set()
    for path in [*intermediates, *matches]:
        if _matches(str(path), needle):
            key = (str(path), "glob-match")
            if key not in seen:
                seen.add(key)
                found.append(
                    _directive_hit(
                        unit,
                        number,
                        line,
                        {"text": f"glob expands to the audited path: {path}"},
                    )
                )
        for hit in _link_hits(path, needle):
            key = (str(path), hit.get("text", ""))
            if key in seen:
                continue
            seen.add(key)
            found.append(_directive_hit(unit, number, line, hit))
    if environment:
        env_seen = seen_env if seen_env is not None else set()
        for path in matches:
            found.extend(
                _environment_content_hits(
                    path, needle, env_seen, home_root=home_root
                )
            )
    if incomplete:
        found.append(
            {
                "file": str(unit),
                "line": number,
                "status": True,
                "text": (
                    f"{line.strip()[:120]} — glob {pattern!r} expansion incomplete "
                    f"(bound {MAX_GLOB_ENTRIES} entries or unreadable directory); NOT audited"
                ),
            }
        )
    return found


def _unit_path_hits(
    unit: Path,
    number: int,
    line: str,
    needle: str,
    env_seen: set[str] | None = None,
    exec_seen: set[str] | None = None,
    display_line: str | None = None,
    home_root=None,
) -> list[dict]:
    """Hits for path-valued unit directives whose path links into the audited tree.

    The literal scan only sees what the line spells. A directive such as `WorkingDirectory=/opt/active`
    fails when `/opt/active` links into the tree; resolving each supported path and walking its link
    chain is what exposes that dependency.
    """
    found: list[dict] = []
    shown_line = display_line if display_line is not None else line
    remaining = [MAX_GLOB_ENTRIES]
    seen_env = env_seen if env_seen is not None else set()
    seen_exec = exec_seen if exec_seen is not None else set()
    specifier_reported = False
    decoded_line = _decode_systemd_escapes(line) if "\\" in line else line
    decoded_line_hit = (
        decoded_line != line
        and _matches(decoded_line, needle)
        and not _matches(line, needle)
    )
    for key, value in _unit_path_values(line):
        if _unresolved_specifier(value):
            # `%h/old-checkout` depends on the manager/user context we do not have here. Dropping
            # the value silently would call it clean; report the directive as unaudited instead.
            if (
                not specifier_reported
                and (value.startswith(("/", "%", "~")) or "/" in value)
            ):
                found.append(
                    {
                        "file": str(unit),
                        "line": number,
                        "status": True,
                        "text": f"{shown_line.strip()[:120]} — uses a systemd specifier; NOT audited",
                    }
                )
                specifier_reported = True
            continue
        if _contains_nul_escape(value):
            found.append(
                {
                    "file": str(unit),
                    "line": number,
                    "status": True,
                    "text": (
                        f"{shown_line.strip()[:120]} — contains a NUL escape; "
                        "NOT audited"
                    ),
                }
            )
            continue
        if _is_home_variable_path(value):
            resolved_homes = _resolve_home_variable(value, _home_roots(home_root))
            if not resolved_homes:
                if not _matches(line, needle):
                    found.append(
                        {
                            "file": str(unit),
                            "line": number,
                            "status": True,
                            "text": (
                                f"{shown_line.strip()[:120]} — uses a "
                                "home-directory shorthand; NOT audited"
                            ),
                        }
                    )
                continue
            for resolved in resolved_homes:
                found.extend(
            _resolved_unit_path_hits(
                unit,
                number,
                key,
                line,
                shown_line,
                resolved,
                needle,
                remaining,
                seen_env,
                seen_exec,
                match_label="resolves to",
                home_root=home_root,
            )
                )
            continue
        if value.startswith("~"):
            if not value.startswith("~/"):
                # Bare `~` and `~user` resolve through the unit's User= at runtime; the
                # audited home is not necessarily that user's home, so keep the explicit
                # unaudited note unless the literal scan already reported the line.
                if not _matches(line, needle):
                    found.append(
                        {
                            "file": str(unit),
                            "line": number,
                            "status": True,
                            "text": (
                                f"{shown_line.strip()[:120]} — uses a "
                                "home-directory shorthand; NOT audited"
                            ),
                        }
                    )
                continue
            resolved_homes = _resolve_tilde_path(value, _home_roots(home_root))
            if not resolved_homes:
                if not _matches(line, needle):
                    found.append(
                        {
                            "file": str(unit),
                            "line": number,
                            "status": True,
                            "text": (
                                f"{shown_line.strip()[:120]} — uses a "
                                "home-directory shorthand; NOT audited"
                            ),
                        }
                    )
                continue
            for resolved in resolved_homes:
                found.extend(
            _resolved_unit_path_hits(
                unit,
                number,
                key,
                line,
                shown_line,
                resolved,
                needle,
                remaining,
                seen_env,
                seen_exec,
                match_label="resolves to",
                home_root=home_root,
            )
                )
            continue
        value = value.replace("%%", "%")
        if not value.startswith("/"):
            continue
        found.extend(
        _resolved_unit_path_hits(
            unit,
            number,
            key,
            line,
            shown_line,
            value,
            needle,
            remaining,
            seen_env,
            seen_exec,
            match_label="decodes to",
            home_root=home_root,
        )
        )
    if decoded_line_hit and not any(
        "decodes to" in str(hit.get("text", ""))
        or "normalizes to" in str(hit.get("text", ""))
        for hit in found
    ):
        # A quoted shell argument can embed an escaped path that is not itself a path-valued
        # token, so `_unit_path_values` drops it. The decoded line still names the tree.
        found.append(
            {
                "file": str(unit),
                "line": number,
                "text": f"{shown_line.strip()[:120]} — decodes to {decoded_line.strip()[:200]}",
            }
        )
    return found


def _resolved_unit_path_hits(
    unit: Path,
    number: int,
    key: str,
    line: str,
    shown_line: str,
    value: str,
    needle: str,
    remaining: list[int],
    seen_env: set[str],
    seen_exec: set[str],
    *,
    match_label: str,
    home_root=None,
) -> list[dict]:
    """Inspect one concrete absolute unit path value.

    Shared by absolute, ``$HOME`` and tilde spellings: a home-relative value resolves to the same
    kind of path at runtime, so it must receive the same glob expansion, link-chain inspection and
    ``EnvironmentFile``/``Exec*`` content scan as the value written out absolutely. Returning only
    the link hits for a home-relative spelling let an external script or environment file name the
    audited tree while the gate exited clean.
    """
    found: list[dict] = []
    if _matches(value, needle):
        if _matches(line, needle):
            return found  # the literal line scan already reports this line
        found.append(
            {
                "file": str(unit),
                "line": number,
                "text": f"{shown_line.strip()[:120]} — {match_label} {value}",
            }
        )
        return found
    normalized = os.path.abspath(value)
    if normalized != value and _matches(normalized, needle):
        if _matches(line, needle):
            return found  # the literal line scan already reports this line
        # `/srv/x/../old` is `/srv/old` on the kernel: the literal needle is absent and
        # _link_hits sees no link, so the normalised absolute spelling must be checked too.
        # Keep `value` unchanged for the link-chain inspection below.
        found.append(
            {
                "file": str(unit),
                "line": number,
                "text": f"{shown_line.strip()[:120]} — normalizes to {normalized}",
            }
        )
        return found
    if key == "EnvironmentFile":
        if UNIT_GLOB_MAGIC.search(value):
            found.extend(
                _unit_glob_hits(
                    unit,
                    number,
                    shown_line,
                    value,
                    needle,
                    remaining,
                    environment=True,
                    seen_env=seen_env,
                    home_root=home_root,
                )
            )
            return found
        path = Path(value)
        for hit in _link_hits(path, needle):
            found.append(_directive_hit(unit, number, shown_line, hit))
        found.extend(
            _environment_content_hits(path, needle, seen_env, home_root=home_root)
        )
        return found
    if key in UNIT_GLOB_DIRECTIVES and UNIT_GLOB_MAGIC.search(value):
        found.extend(
            _unit_glob_hits(
                unit, number, line, value, needle, remaining, home_root=home_root
            )
        )
        return found
    for hit in _link_hits(Path(value), needle):
        found.append(_directive_hit(unit, number, shown_line, hit))
    if key in UNIT_EXEC_DIRECTIVES:
        # The executable or an absolute script argument may itself be a script that names the
        # audited tree, outside the unit file and outside the scanned roots.
        found.extend(
            _execution_content_hits(
                Path(value), needle, seen_exec, home_root=home_root
            )
        )
    return found


def _unit_logical_lines(text: str) -> list[tuple[int, str]]:
    """Systemd logical lines: a trailing backslash joins the next physical line.

    The number is the first physical line, so a hit still points at the directive the reader edits.
    """
    logical: list[tuple[int, str]] = []
    buffer = ""
    start = 0
    for number, line in enumerate(text.splitlines(), start=1):
        if buffer and line.lstrip().startswith(("#", ";")):
            # systemd ignores comment lines between a continued directive and its continuation.
            continue
        if not buffer:
            start = number
        if line.endswith("\\"):
            buffer += line[:-1] + " "
            continue
        logical.append((start, buffer + line))
        buffer = ""
    if buffer:
        logical.append((start, buffer))
    return logical


def _cron_command_text(line: str) -> str:
    """The command portion of a cron job line, in user or system crontab format.

    A user crontab puts the command after the five schedule fields; a system crontab
    (/etc/crontab, /etc/cron.d) inserts a username between the schedule and the command.
    Both accept a one-token macro schedule such as ``@reboot`` in place of the five fields.
    """
    stripped = line.strip()
    if not stripped or stripped.startswith("#"):
        return ""
    if CRON_ENV_ASSIGNMENT.match(stripped):
        # Standalone crontab environment assignment (PATH=...): no schedule fields, but its
        # colon-separated values still name paths and must be inspected.
        return stripped
    if stripped[0] == "@":
        fields = stripped.split(None, 3)
        if len(fields) < 2 or fields[0].lower() not in CRON_MACROS:
            return ""
        if len(fields) >= 4 and fields[1].isdigit():
            # Anacron macro period: `@monthly 45 job-id command`.
            return fields[3]
        # The remainder is the command, or `username command` in a system crontab.
        return stripped.split(None, 1)[1]
    anacron_fields = stripped.split(None, 3)
    if (
        len(anacron_fields) >= 4
        and anacron_fields[0].isdigit()
        and anacron_fields[1].isdigit()
    ):
        cron_fields = stripped.split(None, 5)
        if len(cron_fields) < 6 or not _looks_like_cron_schedule(cron_fields[:5]):
            # Anacron numeric period: `period delay job-id command`; assignments and
            # comments were already handled above.
            return anacron_fields[3]
    fields = stripped.split(None, 5)
    if len(fields) < 6:
        return ""
    # For a system crontab this still begins with the username field; the absolute-path
    # tokens that follow it are what the caller inspects.
    return fields[5]


def _cron_command_paths(line: str) -> list[str]:
    """Absolute and home-relative paths in a cron command, after its schedule/macro and username."""
    command = _cron_command_text(line)
    if not command:
        return []
    try:
        tokens = shlex.split(command, posix=True)
    except ValueError:
        tokens = command.split()
    paths: list[str] = []
    for index, token in enumerate(tokens):
        previous = tokens[index - 1] if index else ""
        shell_command = (
            previous == "-c"
            or (
                previous.startswith("-")
                and not previous.startswith("--")
                and "c" in previous[1:]
            )
        )
        candidates: list[str] = []
        if shell_command:
            candidates.extend(_shell_embedded_paths(token))
        else:
            if "=" in token:
                candidates.append(token.split("=", 1)[1])
            if "=" not in token or token.startswith(("/", "~")):
                candidates.append(token)
        for candidate in candidates:
            value = candidate.strip("'\"()<>;&|")
            # A redirect keeps its file-descriptor prefix in the shlex token
            # (`2>/opt/active/err.log`); strip `\d*[<>]+` like _shell_embedded_paths does so
            # the target is link-checked instead of being discarded as a non-path token.
            value = re.sub(r"^\d*[<>]+", "", value)
            for component in _split_environment_paths(value):
                if (
                    component.startswith(("/", "~"))
                    or _is_home_variable_path(component)
                ) and component not in paths:
                    paths.append(component)
    return paths


def _cron_file_owner(path: Path) -> str:
    """The user whose crontab a per-user spool file holds, or ``""``."""
    parts = path.parts
    if len(parts) < 2:
        return ""
    if parts[-2] in {"crontabs", "tabs"}:
        return parts[-1]
    if parts[-2] == "cron" and "spool" in parts[:-2]:
        return parts[-1]
    return ""


def _cron_system_crontab(path: Path) -> bool:
    """True for system crontab files whose job lines carry a username field."""
    return path.name == "crontab" or path.parent.name == "cron.d"


def _cron_job_user(line: str, system_user_field: bool) -> str:
    """The username from a system-crontab job line, or ``""`` when absent or malformed."""
    if not system_user_field:
        return ""
    stripped = line.strip()
    if not stripped or stripped.startswith("#") or CRON_ENV_ASSIGNMENT.match(stripped):
        return ""
    if stripped[0] == "@":
        fields = stripped.split(None, 3)
        if len(fields) < 3 or fields[0].lower() not in CRON_MACROS:
            return ""
        if len(fields) >= 4 and fields[1].isdigit():
            return ""  # anacron macro line: no username field
        user = fields[1]
    else:
        anacron_fields = stripped.split(None, 3)
        if (
            len(anacron_fields) >= 4
            and anacron_fields[0].isdigit()
            and anacron_fields[1].isdigit()
        ):
            cron_fields = stripped.split(None, 5)
            if len(cron_fields) < 6 or not _looks_like_cron_schedule(cron_fields[:5]):
                return ""  # anacron numeric line: no username field
        fields = stripped.split(None, 6)
        if len(fields) < 6:
            return ""
        user = fields[5]
    if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_.-]*", user):
        return ""
    return user


def _cron_line_hits(
    line: str,
    number: int,
    source: str,
    needle: str,
    seen_exec: set[str],
    home_root=None,
    cron_user: str | None = None,
    system_user_field: bool = False,
) -> list[dict]:
    """Inspect execution paths of one cron job line that did not match the needle literally."""
    hits: list[dict] = []
    line_matched_literally = _matches(line, needle)
    user = cron_user or (
        _cron_job_user(line, system_user_field) if system_user_field else ""
    )
    owner_home = _passwd_home(user) if user else ""
    if user:
        # A job owned by a known user expands `~`/`$HOME` against that user's passwd home,
        # never against the auditor's shell home; an unresolvable owner home is unaudited.
        homes: tuple[str, ...] = (owner_home,) if owner_home else ()
    else:
        homes = _home_roots(home_root)
    for value in _cron_command_paths(line):
        if _is_home_variable_path(value):
            resolved_homes = _resolve_home_variable(value, homes)
            if not resolved_homes:
                if not line_matched_literally:
                    hits.append(
                        {
                            "file": source,
                            "line": number,
                            "status": True,
                            "text": (
                                f"{line.strip()[:120]} — uses a home-directory "
                                "shorthand; NOT audited"
                            ),
                        }
                    )
                continue
            inspection_paths = [Path(item) for item in resolved_homes]
            expanded_paths = list(resolved_homes)
        else:
            if value.startswith("~"):
                resolved_tilde = _resolve_tilde_path(
                    value, homes
                )
                if not resolved_tilde:
                    if not line_matched_literally:
                        hits.append(
                            {
                                "file": source,
                                "line": number,
                                "status": True,
                                "text": (
                                    f"{line.strip()[:120]} — uses a "
                                    "home-directory shorthand; NOT audited"
                                ),
                            }
                        )
                    continue
                inspection_paths = [Path(item) for item in resolved_tilde]
                expanded_paths = list(resolved_tilde)
            else:
                path = Path(value)
                inspection_paths = [path]
                expanded_paths = [str(path)]
        matched_expansion = False
        if not line_matched_literally:
            for expanded in expanded_paths:
                normalized = os.path.abspath(expanded)
                if _matches(expanded, needle) or _matches(normalized, needle):
                    if normalized != expanded:
                        detail = f"normalizes to {normalized}"
                    else:
                        detail = f"expands to {expanded}"
                    hits.append(
                        {
                            "file": source,
                            "line": number,
                            "text": f"{line.strip()[:120]} — {detail}",
                        }
                    )
                    matched_expansion = True
                    break
        if matched_expansion:
            continue
        for path in inspection_paths:
            for link_hit in _link_hits(path, needle):
                hit = {
                    "file": source,
                    "line": number,
                    "text": f"{line.strip()[:120]} — {link_hit.get('text', '')}",
                }
                if link_hit.get("status"):
                    hit["status"] = True
                hits.append(hit)
            # A cron command naming an external script can invoke the audited tree without
            # spelling it in the crontab line; scan the file's content like an ExecStart path.
            hits.extend(
                _execution_content_hits(path, needle, seen_exec, home_root=home_root)
            )
    return hits


def scan_file(
    path: Path,
    needle: str,
    *,
    check_links: bool = True,
    unit_semantics: bool = True,
    environment_semantics: bool = False,
    cron_semantics: bool = False,
    seen_cron: set[str] | None = None,
    home_root=None,
) -> list[dict]:
    """Return every line of ``path`` that mentions ``needle``.

    Only regular files are read: opening a FIFO with no writer blocks forever, and a
    device node would never end.
    """
    hits: list[dict] = []
    # A symlink INTO the tree is a dependency even when its own content says nothing: the needle sits
    # in the link target, directly or through a further link.
    # `/etc/systemd/system/foo.service -> /srv/old/deploy/foo.service` was clean.
    if check_links:
        hits.extend(_link_hits(path, needle))
    try:
        mode = path.stat().st_mode
    except FileNotFoundError:
        return hits  # vanished between listing and stat: nothing to inspect
    except (OSError, ValueError) as exc:
        # A directory can be listable while search permission on it is denied, which makes every
        # file's stat fail. Silence here would call an uninspected tree clean. A link hit already
        # recorded above is a real dependency and must survive the incomplete-audit note.
        return [
            *hits,
            {
                "file": str(path),
                "line": 0,
                "status": True,
                "text": f"could not be examined ({exc.__class__.__name__}); NOT audited",
            },
        ]
    if not stat.S_ISREG(mode):
        return hits
    try:
        oversized = path.stat().st_size > MAX_SCAN_BYTES
    except FileNotFoundError:
        return hits
    except (OSError, ValueError) as exc:
        return [
            *hits,
            {
                "file": str(path),
                "line": 0,
                "status": True,
                "text": f"size could not be read ({exc.__class__.__name__}); NOT audited",
            },
        ]
    if oversized:
        # An oversized binary (e.g. /usr/bin/python3) is data, not an unaudited text file: probe
        # the first bytes for NUL before emitting the note that would force exit 6.
        try:
            with path.open("rb") as handle:
                head = handle.read(min(2048, MAX_SCAN_BYTES + 1))
        except FileNotFoundError:
            return hits
        except (OSError, ValueError) as exc:
            return [
                *hits,
                {
                    "file": str(path),
                    "line": 0,
                    "status": True,
                    "text": f"could not be probed for content ({exc.__class__.__name__}); NOT audited",
                },
            ]
        if b"\x00" in head:
            return hits
        # Skipping it silently would call an uninspected text file clean; the recorded link hit is a
        # known dependency and must not be discarded by the note (exit 1, not 6).
        return [
            *hits,
            {
                "file": str(path),
                "line": 0,
                "status": True,
                "text": f"larger than {MAX_SCAN_BYTES} bytes; NOT audited",
            },
        ]
    probe = _is_probably_text(path)
    if probe is None:
        return [
            *hits,
            {
                "file": str(path),
                "line": 0,
                "status": True,
                "text": "could not be probed for content; NOT audited",
            },
        ]
    if not probe:
        return hits
    try:
        with path.open("rb") as handle:
            raw = handle.read(MAX_SCAN_BYTES + 1)
    except (OSError, ValueError) as exc:
        # Readable enough to stat but not to read: reporting nothing would call this clean.
        return [
            *hits,
            {
                "file": str(path),
                "line": 0,
                "status": True,
                "text": f"could not read this file ({exc.__class__.__name__}); NOT audited",
            },
        ]
    if len(raw) > MAX_SCAN_BYTES:
        # The stat() size check is a snapshot: an actively written file can grow past the cap
        # before the read. Bound the read itself and report the file as uninspected.
        return [
            *hits,
            {
                "file": str(path),
                "line": 0,
                "status": True,
                "text": f"larger than {MAX_SCAN_BYTES} bytes; NOT audited",
            },
        ]
    text = raw.decode("utf-8", errors="ignore")
    literal_needle = (
        _expand_needle(needle, home_root) if home_root is not None else needle
    )
    for number, line in enumerate(text.splitlines(), start=1):
        if _matches(line, literal_needle):
            hits.append({"file": str(path), "line": number, "text": line.strip()[:200]})
    if unit_semantics:
        env_seen: set[str] = set()
        exec_seen: set[str] = set()
        for number, line in _unit_logical_lines(text):
            hits.extend(
                _unit_path_hits(
                    path,
                    number,
                    line,
                    needle,
                    env_seen,
                    exec_seen,
                    home_root=home_root,
                )
            )
    if environment_semantics:
        # EnvironmentFile entries are `KEY=VALUE` assignments without the `Environment=` prefix;
        # inspect path-valued assignment values for links/specifiers/home shorthands too.
        for number, line in enumerate(text.splitlines(), start=1):
            stripped = line.strip()
            if not stripped or stripped.startswith(("#", ";")) or "=" not in stripped:
                continue
            hits.extend(
                _unit_path_hits(
                    path,
                    number,
                    "Environment=" + stripped,
                    needle,
                    display_line=stripped,
                    home_root=home_root,
                )
            )
    if cron_semantics:
        cron_seen = seen_cron if seen_cron is not None else set()
        cron_user = _cron_file_owner(path)
        system_user_field = _cron_system_crontab(path)
        for number, line in enumerate(text.splitlines(), start=1):
            if _matches(line, needle):
                continue  # the literal line scan already reports this line
            hits.extend(
                _cron_line_hits(
                    line,
                    number,
                    str(path),
                    needle,
                    cron_seen,
                    home_root=home_root,
                    cron_user=cron_user,
                    system_user_field=system_user_field,
                )
            )
    return hits


def _scan_local_user_files(
    local_root: Path,
    needle: str,
    exclude_paths: list[Path],
    *,
    home_root=None,
) -> list[dict]:
    """Content-scan regular files under ``.local/bin`` and ``.local/share/applications``.

    ``.local`` stays pruned as vendor/cache policy, but scripts in ``bin`` and desktop entries in
    ``share/applications`` routinely reference paths outside the home. Symlinks are already
    inspected by ``_scan_pointer_tree``; this scans the regular files it does not read.
    """
    hits: list[dict] = []

    def excluded(path: Path) -> bool:
        return any(path == item or item in path.parents for item in exclude_paths)

    for subdirs in LOCAL_USER_CONTENT_SUBDIRS:
        start = local_root.joinpath(*subdirs)
        if excluded(start):
            continue
        info, error = _stat_or_none(start)
        if error is not None:
            hits.append(
                {
                    "file": str(start),
                    "line": 0,
                    "status": True,
                    "text": (
                        f"user application directory could not be examined "
                        f"({error.__class__.__name__}); NOT audited"
                    ),
                }
            )
            continue
        if info is None or not stat.S_ISDIR(info.st_mode):
            continue
        unreadable: list[str] = []

        def on_error(err: OSError) -> None:
            unreadable.append(str(getattr(err, "filename", "?")))

        for dirpath, dirnames, filenames in os.walk(start, onerror=on_error):
            current = Path(dirpath)
            if excluded(current):
                dirnames[:] = []
                continue
            kept_dirs: list[str] = []
            for name in dirnames:
                path = current / name
                if excluded(path):
                    continue
                dir_info, dir_error = _lstat_or_none(path)
                if dir_error is not None:
                    hits.append(
                        {
                            "file": str(path),
                            "line": 0,
                            "status": True,
                            "text": (
                                f"user application directory could not be examined "
                                f"({dir_error.__class__.__name__}); NOT audited"
                            ),
                        }
                    )
                    continue
                if dir_info is None:
                    continue
                if stat.S_ISLNK(dir_info.st_mode):
                    # os.walk does not descend linked directories; reporting them keeps a
                    # linked script directory from reading as clean.
                    hits.append(
                        {
                            "file": str(path),
                            "line": 0,
                            "status": True,
                            "text": "linked directory not traversed; NOT audited",
                        }
                    )
                    continue
                if stat.S_ISDIR(dir_info.st_mode):
                    kept_dirs.append(name)
            dirnames[:] = kept_dirs
            for name in filenames:
                path = current / name
                if excluded(path):
                    continue
                file_info, file_error = _lstat_or_none(path)
                if file_error is not None:
                    hits.append(
                        {
                            "file": str(path),
                            "line": 0,
                            "status": True,
                            "text": (
                                f"user application file could not be examined "
                                f"({file_error.__class__.__name__}); NOT audited"
                            ),
                        }
                    )
                    continue
                if file_info is None or not (
                    stat.S_ISREG(file_info.st_mode)
                    or stat.S_ISLNK(file_info.st_mode)
                ):
                    # Sockets/FIFOs/devices are not files. A symlink's target content is read
                    # below when it resolves to a regular file; its link hit was already
                    # reported by _scan_pointer_tree.
                    continue
                hits.extend(
                    scan_file(
                        path,
                        needle,
                        check_links=False,
                        unit_semantics=False,
                        home_root=home_root,
                    )
                )
        if unreadable:
            hits.append(
                {
                    "file": f"{start}/<{len(unreadable)} unreadable directories>",
                    "status": True,
                    "line": 0,
                    "text": (
                        "user application directories could not be listed: "
                        + ", ".join(unreadable[:5])
                    ),
                }
            )
    return hits


def scan_tree(
    root: Path,
    needle: str,
    exclude: Path | None = None,
    *,
    cron_semantics: bool = False,
    seen_cron: set[str] | None = None,
    home_root=None,
) -> list[dict]:
    """Scan every text file under ``root``, skipping VCS/vendor directories."""
    hits: list[dict] = []
    exclude_paths = _exclude_path_variants(root, exclude)

    def excluded(path: Path) -> bool:
        return any(path == candidate or candidate in path.parents for candidate in exclude_paths)

    # Inspect the external name before resolve/exclude erase a root link into the audited tree.
    # The excluded tree's own path is not an external dependency, even if it is itself a link.
    lexical_root = Path(os.path.abspath(root))
    # Not only when the root is a link: `/opt/active/home` is a plain directory whose *parent*
    # links into the tree, and the resolve() below erases that before os.walk sees anything.
    # scan_file, not the link check alone: a root that is a link to a file still has content.
    if exclude is None or not any(lexical_root == candidate for candidate in exclude_paths):
        hits.extend(
            scan_file(
                root,
                needle,
                cron_semantics=cron_semantics,
                seen_cron=seen_cron,
                home_root=home_root,
            )
        )
    root_info, root_error = _stat_or_none(root)
    if root_error is not None:
        hits.append(
            {
                "file": str(root),
                "line": 0,
                "status": True,
                "text": (
                    f"tree root could not be examined "
                    f"({root_error.__class__.__name__}); NOT audited"
                ),
            }
        )
        return hits
    if root_info is None or not stat.S_ISDIR(root_info.st_mode):
        return hits
    try:
        root = root.resolve()
    except (OSError, RuntimeError) as exc:
        hits.append(
            {
                "file": str(root),
                "line": 0,
                "status": True,
                "text": (
                    f"tree root could not be resolved "
                    f"({exc.__class__.__name__}); NOT audited"
                ),
            }
        )
        return hits
    skipped_dirs = 0
    unreadable_dirs: list[str] = []

    def on_error(error: OSError) -> None:
        # os.walk silently prunes a directory it cannot list, which reads as "clean".
        unreadable_dirs.append(str(getattr(error, "filename", "?")))

    linked_dirs: list[str] = []
    for dirpath, dirnames, filenames in os.walk(root, onerror=on_error):
        current = Path(dirpath)
        # Exclusion FIRST. Counting prunes or inspecting symlinks before this check made the excluded
        # checkout's own `models/` directory produce an "incomplete audit" note about itself, and a
        # directory symlink inside it a self-reference — exit 6 or 1 caused by the tree we skip.
        if excluded(current):
            dirnames[:] = []
            continue
        # os.walk does not descend into directory symlinks, and they are absent from `filenames`,
        # so they were neither scanned nor counted as pruned: `~/.config/app -> /srv/old` produced a
        # silent clean result in both directions.
        for name in dirnames:
            candidate = Path(dirpath) / name
            if excluded(candidate):
                continue
            candidate_info, candidate_error = _lstat_or_none(candidate)
            if candidate_error is not None:
                unreadable_dirs.append(str(candidate))
                continue
            if candidate_info is not None and stat.S_ISLNK(candidate_info.st_mode):
                if name in POINTER_DIR_NAMES:
                    hits.extend(
                        _scan_pointer_tree(
                            candidate,
                            needle,
                            exclude_paths,
                            home_root=home_root,
                        )
                    )
                    if name == ".local":
                        hits.extend(
                            _scan_local_user_files(
                                candidate,
                                needle,
                                exclude_paths,
                                home_root=home_root,
                            )
                        )
                else:
                    if name not in SKIP_DIR_NAMES:
                        linked_dirs.append(str(candidate))
                    hits.extend(_link_hits(candidate, needle))
            elif (
                candidate_info is not None
                and stat.S_ISDIR(candidate_info.st_mode)
                and name in POINTER_DIR_NAMES
            ):
                # Editable-install pointers inside a skipped venv/local tree still name live
                # dependencies; inspect those before pruning the directory itself.
                hits.extend(
                    _scan_pointer_tree(
                        candidate,
                        needle,
                        exclude_paths,
                        home_root=home_root,
                    )
                )
                if name == ".local":
                    hits.extend(
                        _scan_local_user_files(
                            candidate,
                            needle,
                            exclude_paths,
                            home_root=home_root,
                        )
                    )
        skipped_dirs += sum(1 for d in dirnames if d in SKIP_DIR_NAMES)
        dirnames[:] = [d for d in dirnames if d not in SKIP_DIR_NAMES]
        current = Path(dirpath)
        if excluded(current):
            dirnames[:] = []
            continue
        for name in filenames:
            file_path = current / name
            if excluded(file_path):
                continue
            if not cron_semantics and name in POINTER_DIR_NAMES:
                # os.walk puts a dangling or non-directory symlink in filenames, so a
                # broken .venv/venvs pointer entry never reaches the symlink branch above.
                info, _error = _lstat_or_none(file_path)
                if info is not None and stat.S_ISLNK(info.st_mode):
                    hits.extend(
                        _scan_pointer_tree(
                            file_path,
                            needle,
                            exclude_paths,
                            home_root=home_root,
                        )
                    )
                    continue
            if not cron_semantics and _is_pointer_filename(name):
                hits.extend(
                    _scan_pointer_file(
                        file_path, needle, home_root=home_root
                    )
                )
            else:
                hits.extend(
                    scan_file(
                        file_path,
                        needle,
                        cron_semantics=cron_semantics,
                        seen_cron=seen_cron,
                        home_root=home_root,
                    )
                )
    if unreadable_dirs:
        hits.append(
            {
                "file": f"{root}/<{len(unreadable_dirs)} unreadable directories>",
                "status": True,
                "line": 0,
                "text": (
                    "directories that could not be listed were NOT scanned: "
                    + ", ".join(unreadable_dirs[:5])
                ),
            }
        )
    if linked_dirs:
        hits.append(
            {
                "file": f"{root}/<{len(linked_dirs)} symlinked directories>",
                "status": True,
                "line": 0,
                "text": (
                    "directory symlinks were not descended (os.walk does not follow them) and their "
                    "contents were NOT scanned: " + ", ".join(linked_dirs[:5])
                ),
            }
        )
    if skipped_dirs:
        hits.append(
            {
                "file": f"{root}/<{skipped_dirs} pruned directories>",
                "line": 0,
                "policy": True,
                "text": (
                    "vendor/cache directories were pruned by name (SKIP_DIR_NAMES) as policy, not "
                    "an unscanned root; pass an explicit root if one of them matters"
                ),
            }
        )
    return hits


def scan_units(dirs, needle: str, *, home_root=None) -> list[dict]:
    """Scan systemd unit files *and drop-ins* in the given directories.

    Drop-ins (``<unit>.service.d/override.conf``) are the standard way to override
    ``WorkingDirectory`` or ``EnvironmentFile`` without editing the unit, so skipping them
    would report a unit clean while it still starts from the deleted path.
    """
    hits: list[dict] = []
    bases: list[Path] = []
    for directory in dirs:
        raw = str(directory)
        if raw == "~" or raw.startswith("~/"):
            expanded_roots = _resolve_tilde_path(raw, _home_roots(home_root))
        else:
            expanded_roots = []
        if expanded_roots:
            bases.extend(Path(item) for item in expanded_roots)
            continue
        base, expansion_error = _safe_expanduser(directory)
        if base is None:
            hits.append(
                {
                    "file": str(directory),
                    "line": 0,
                    "status": True,
                    "text": (
                        f"unit directory could not be expanded "
                        f"({expansion_error}); NOT audited"
                    ),
                }
            )
            continue
        bases.append(base)
    for base in bases:
        # The root can be the dependency itself: `--units-dir -> /srv/old/systemd`. Directory
        # listing follows that link, so the tree's units were listed and read while the link — the one
        # external dependency in this scan — was never judged, and the units themselves need not
        # spell the audited path. Inspect it before is_dir(), which also drops a dangling link.
        hits.extend(_link_hits(base, needle))
        base_info, base_error = _stat_or_none(base)
        if base_error is not None:
            hits.append(
                {
                    "file": str(base),
                    "line": 0,
                    "status": True,
                    "text": (
                        f"unit directory could not be examined "
                        f"({base_error.__class__.__name__}); NOT audited"
                    ),
                }
            )
            continue
        if base_info is None or not stat.S_ISDIR(base_info.st_mode):
            continue
        def _unit_listing_error(exc: OSError) -> None:
            hits.append(
                {
                    "file": str(base),
                    "line": 0,
                    "status": True,
                    "text": (
                        f"unit directory listing was interrupted "
                        f"({exc.__class__.__name__}); NOT audited"
                    ),
                }
            )

        try:
            entries = _scandir_paths(base, on_error=_unit_listing_error)
        except OSError as exc:
            hits.append(
                {
                    "file": str(base),
                    "line": 0,
                    "status": True,
                    "text": f"unit directory could not be listed ({exc.__class__.__name__}); NOT audited",
                }
            )
            continue
        # Every unit type, not just services: a `.path` unit watching a directory under the
        # deleted tree, or a `.mount` unit naming it, is a live reference.
        for entry in entries:
            entry_info, entry_error = _lstat_or_none(entry)
            if entry_error is not None:
                hits.append(
                    {
                        "file": str(entry),
                        "line": 0,
                        "status": True,
                        "text": (
                            f"unit entry could not be examined "
                            f"({entry_error.__class__.__name__}); NOT audited"
                        ),
                    }
                )
                continue
            if entry_info is None:
                continue
            linked = stat.S_ISLNK(entry_info.st_mode)
            # Directory links themselves can depend on the old tree even when their files do not
            # spell its path. Inspect before is_dir(), which also filters out dangling links.
            if entry.suffix in {".d", ".wants", ".requires"} and linked:
                hits.extend(scan_file(entry, needle, home_root=home_root))
            target_info = entry_info
            if linked:
                target_info, target_error = _stat_or_none(entry)
                if target_error is not None:
                    hits.append(
                        {
                            "file": str(entry),
                            "line": 0,
                            "status": True,
                            "text": (
                                f"linked unit entry could not be examined "
                                f"({target_error.__class__.__name__}); NOT audited"
                            ),
                        }
                    )
                    continue
            entry_is_dir = target_info is not None and stat.S_ISDIR(target_info.st_mode)
            entry_is_file = target_info is not None and stat.S_ISREG(target_info.st_mode)
            if entry_is_dir and entry.suffix in {".d", ".wants", ".requires"}:
                def _dropin_listing_error(exc: OSError) -> None:
                    hits.append(
                        {
                            "file": str(entry),
                            "line": 0,
                            "status": True,
                            "text": (
                                f"drop-in directory listing was interrupted "
                                f"({exc.__class__.__name__}); NOT audited"
                            ),
                        }
                    )

                try:
                    # Path.glob swallows an unlistable directory, so the except below would never
                    # fire; iterdir propagates the error instead.
                    raw_children = _scandir_paths(entry, on_error=_dropin_listing_error)
                except OSError as exc:
                    dropins = []
                    hits.append(
                        {
                            "file": str(entry),
                            "line": 0,
                            "status": True,
                            "text": (
                                f"drop-in directory could not be listed "
                                f"({exc.__class__.__name__}); NOT audited"
                            ),
                        }
                    )
                else:
                    dropins = []
                    for conf in raw_children:
                        if not (
                            conf.suffix == ".conf"
                            if entry.suffix == ".d"
                            else conf.suffix in UNIT_SUFFIXES
                        ):
                            continue
                        conf_info, conf_error = _lstat_or_none(conf)
                        if conf_error is not None:
                            hits.append(
                                {
                                    "file": str(conf),
                                    "line": 0,
                                    "status": True,
                                    "text": (
                                        f"drop-in could not be examined "
                                        f"({conf_error.__class__.__name__}); NOT audited"
                                    ),
                                }
                            )
                            continue
                        if conf_info is not None and (
                            stat.S_ISLNK(conf_info.st_mode)
                            or stat.S_ISREG(conf_info.st_mode)
                        ):
                            dropins.append(conf)
                for conf in dropins:
                    hits.extend(scan_file(conf, needle, home_root=home_root))
            elif entry.suffix in UNIT_SUFFIXES and (linked or entry_is_file):
                hits.extend(scan_file(entry, needle, home_root=home_root))
    return hits


def scan_cron(
    dirs,
    crontab_lines,
    needle: str,
    crontab_note: str = "",
    *,
    home_root=None,
    exclude: Path | None = None,
) -> list[dict]:
    """Scan cron roots (directories *or* files such as /etc/crontab) and the user crontab.

    Every file in a cron root is parsed for cron commands as well as matched literally: a job
    naming an external script outside the other roots is still a scheduled dependency. System
    crontabs carry a username between the schedule and the command, and both formats accept
    macro schedules such as ``@reboot``.

    ``exclude`` is the audited tree itself. A cron root that contains it (an ancestor such as
    ``--cron-dir ~`` with ``--path ~/repo``) must not walk into the tree being deleted: every file
    inside it that spells its own path would otherwise be reported as a live cron reference.

    `crontab_note` is set when the user crontab could not be READ. That is not the same as an empty
    crontab: an unreadable one is an unscanned category, and a deletion gate that reports "safe to
    remove" from an unscanned category is the one mistake it must never make.
    """
    hits: list[dict] = []
    if crontab_note:
        hits.append(
            {"file": "<user crontab>", "status": True, "line": 0, "text": crontab_note}
        )
    seen_exec: set[str] = set()
    roots: list[Path] = []
    for entry in dirs:
        expanded, expansion_error = _expand_audited_roots(entry, home_root)
        if not expanded and expansion_error is not None:
            hits.append(
                {
                    "file": str(entry),
                    "line": 0,
                    "status": True,
                    "text": (
                        f"cron root could not be expanded "
                        f"({expansion_error}); NOT audited"
                    ),
                }
            )
            continue
        roots.extend(expanded)
    for path in roots:
        exclude_paths = _exclude_path_variants(path, exclude)

        def excluded(candidate: Path) -> bool:
            return any(
                candidate == item or item in candidate.parents for item in exclude_paths
            )

        path_info, path_error = _stat_or_none(path)
        if path_error is not None:
            hits.append(
                {
                    "file": str(path),
                    "line": 0,
                    "status": True,
                    "text": (
                        f"cron root could not be examined "
                        f"({path_error.__class__.__name__}); NOT audited"
                    ),
                }
            )
            continue
        if path_info is not None and not (
            stat.S_ISDIR(path_info.st_mode) or stat.S_ISREG(path_info.st_mode)
        ):
            hits.append(
                {
                    "file": str(path),
                    "line": 0,
                    "status": True,
                    "text": (
                        "cron root is neither a directory nor a regular file; NOT audited"
                    ),
                }
            )
            continue
        if excluded(path):
            # The cron root itself is inside the tree being deleted: it disappears with the tree,
            # so its content and any link under it (file or directory symlink) are not external
            # dependencies.
            continue
        if path_info is not None and stat.S_ISREG(path_info.st_mode):
            resolved = path
            try:
                resolved = path.resolve()
            except (OSError, RuntimeError):
                # An unresolvable root cannot be placed against the tree; the lexical spelling
                # decides, and scan_file reports the link/stat failure as NOT audited.
                pass
            if excluded(resolved):
                # The root is outside the tree but points into it: the external link itself is a
                # live dependency even though its target's content is not scanned.
                hits.extend(_link_hits(path, needle))
                continue
            hits.extend(
                scan_file(
                    path,
                    needle,
                    cron_semantics=True,
                    seen_cron=seen_exec,
                    home_root=home_root,
                )
            )
        else:
            hits.extend(
                scan_tree(
                    path,
                    needle,
                    exclude=exclude,
                    cron_semantics=True,
                    seen_cron=seen_exec,
                    home_root=home_root,
                )
            )
    for number, line in enumerate(crontab_lines, start=1):
        if _matches(line, needle):
            hits.append({"file": "crontab", "line": number, "text": line.strip()[:200]})
            continue
        hits.extend(
            _cron_line_hits(
                line,
                number,
                "crontab",
                needle,
                seen_exec,
                home_root=home_root,
            )
        )
    return hits


#: Command wrappers that run another program: the executed program is later in their argv, so
#: only that program (not the path arguments forwarded to it) is a dependency of the wrapper.
#: Each entry lists the options that consume the next argument; `_CMD_WRAPPER_FLAGS` lists the
#: options that take no value.
_CMD_WRAPPERS = {
    "env": {
        "-u", "--unset", "-C", "--chdir", "-S", "--split-string", "-P",
        "-a", "--argv0", "-f", "--file",
    },
    "timeout": {"-s", "--signal", "-k", "--kill-after"},
    "nice": {"-n", "--adjustment"},
    "stdbuf": {"-i", "--input", "-o", "--output", "-e", "--error"},
    "setsid": set(),
    "nohup": set(),
    "sudo": {
        "-u", "-g", "-p", "-C", "-D", "-r", "-t", "-T", "-U", "-R", "-a", "-c",
        "--user", "--group", "--host", "--prompt", "--close-from", "--chdir",
        "--role", "--type", "--other-user", "--command-timeout", "--chroot",
        "--auth-type", "--login-class",
    },
    "doas": {"-u", "-C"},
    "ionice": {
        "-c", "--class", "-n", "--classdata", "-p", "--pid", "-P", "--pgid",
        "-u", "--uid",
    },
    "chrt": {"-T", "--sched-runtime", "-P", "--sched-period", "-D", "--sched-deadline"},
    "taskset": set(),
}
#: Wrapper options that do not consume a value.
_CMD_WRAPPER_FLAGS = {
    "env": {
        "-i", "--ignore-environment", "-0", "--null", "-v", "--debug", "-",
        "--ignore-signal", "--default-signal", "--block-signal",
        "--list-signal-handling", "-h", "--help", "-V", "--version",
    },
    "timeout": {
        "-f", "--foreground", "-p", "--preserve-status", "-v", "--verbose",
        "-h", "--help", "-V", "--version",
    },
    "nice": {"-h", "--help", "-V", "--version"},
    "stdbuf": {"-h", "--help", "-V", "--version"},
    "setsid": {
        "-c", "--ctty", "-f", "--fork", "-w", "--wait", "-h", "--help",
        "-V", "--version",
    },
    "nohup": {"-h", "--help", "-V", "--version"},
    "sudo": {
        "-A", "--askpass", "-b", "--background", "-B", "--bell", "-e", "--edit",
        "-h", "--help", "-i", "--login", "-K", "--remove-timestamp",
        "-k", "--reset-timestamp", "-l", "--list", "-n", "--non-interactive",
        "-S", "--stdin", "-s", "--shell", "-V", "--version", "-v", "--validate",
        "--preserve-env",
    },
    "doas": {"-n", "-s", "-L", "-h", "--help"},
    "ionice": {"-t", "--ignore", "-h", "--help", "-V", "--version"},
    "chrt": {
        "-b", "--batch", "-d", "--deadline", "-f", "--fifo", "-i", "--idle",
        "-o", "--other", "-r", "--rr", "-R", "--reset-on-fork", "-a",
        "--all-tasks", "-m", "--max", "-p", "--pid", "-v", "--verbose",
        "-h", "--help", "-V", "--version",
    },
    "taskset": {
        "-a", "--all-tasks", "-p", "--pid", "-c", "--cpu-list", "-h", "--help",
        "-V", "--version",
    },
}
#: Wrappers whose command is preceded by positional operands (timeout's DURATION, chrt's
#: priority, taskset's mask/cpu-list).
_CMD_WRAPPER_OPERANDS = {"timeout": 1, "chrt": 1, "taskset": 1}
_SHELL_NAMES = frozenset(
    {"sh", "bash", "dash", "zsh", "ksh", "ash", "mksh", "fish"}
)
#: Inline-code flags per interpreter family: the next token is code, not a path argument.
_INLINE_CODE_FLAGS = {
    "shell": {"-c"},
    "python": {"-c"},
    "perl": {"-e", "-E"},
    "ruby": {"-e"},
    "node": {"-e", "--eval", "-p", "--print"},
    "php": {"-r", "-B", "-R", "-E"},
    "lua": {"-e"},
}
#: Families that keep parsing options after inline code: Perl/Ruby/Lua allow repeated code,
#: PHP combines `-B`/`-R`/`-E` phases, and Node accepts options such as `--require` after `-e`.
#: Later operands stay argv, not a script.
_CONTINUE_AFTER_INLINE_FAMILIES = frozenset({"perl", "ruby", "lua", "node", "php"})
#: Interpreter flags that take a separate value worth matching (include paths, options).
_INTERPRETER_VALUE_FLAGS = {
    "shell": {"-o", "+o", "-O", "+O", "--rcfile", "--init-file"},
    "python": {"-W", "-X", "--check-hash-based-pycs"},
    "perl": {"-I", "-M", "-m"},
    "ruby": {"-I", "-r", "-C", "-E", "-K", "-T", "--encoding"},
    "node": {
        "-r", "--require", "--loader", "--import", "-C", "--conditions",
        "--title", "--input-type", "--env-file", "--env-file-if-exists",
        "--inspect-port", "--diagnostic-dir", "--watch-path",
        "--test-name-pattern", "--test-reporter", "--test-reporter-destination",
        "--openssl-config", "--experimental-loader", "--test-concurrency",
        "--report-signal", "--report-filename", "--report-dir",
        "--heap-prof-dir", "--cpu-prof-dir", "--max-old-space-size",
        "--max-http-header-size", "--stack-size", "--icu-data-dir",
        "--redirect-warnings", "--trace-event-file-pattern",
        "--trace-event-categories", "--disable-warning",
        "--experimental-default-type", "--experimental-config-file",
    },
    "php": {"-c", "-d", "-z", "-S", "-t", "--define", "--php-ini"},
    "lua": {"-l"},
}
#: Interpreter flags whose value IS the script path (PHP's `-f script` / `-F script`).
_SCRIPT_FLAGS = {"php": {"-f", "-F"}}
#: PHP accepts configuration options after the script-selection option; later positional
#: operands are the script's arguments, not another script.
_CONTINUE_AFTER_SCRIPT_FAMILIES = frozenset({"php"})
#: Interpreter options that take no value (long options; short clusters are checked against
#: `_INTERPRETER_SHORT_FLAGS`). Anything unknown stays unclassified and is reported, not exempted.
_INTERPRETER_FLAGS = {
    "shell": {
        "--debug", "--debugger", "--dump-po-strings", "--dump-strings", "--help",
        "--login", "--noediting", "--noprofile", "--norc", "--posix",
        "--pretty-print", "--restricted", "--verbose", "--version", "--wordexp",
        "--rpm-requires",
    },
    "python": {
        "-b", "-B", "-d", "-E", "-h", "-i", "-I", "-O", "-OO", "-P", "-q", "-s",
        "-S", "-u", "-v", "-V", "-x", "-?", "--help", "--version", "--usage",
    },
    "perl": set(),
    "ruby": {
        "-0", "-a", "-c", "-d", "-F", "-h", "-i", "-l", "-n", "-p", "-s", "-S",
        "-t", "-u", "-U", "-v", "-V", "-w", "-W", "-x", "-y",
        "--disable-gems", "--enable-gems", "--help", "--version", "--verbose",
        "--debug", "--copyright",
    },
    "node": set(),
    "php": {
        "-a", "-l", "-v", "-h", "-m", "-i", "--version", "--help", "--info",
        "--modules", "--ini", "--rf", "--rc", "--rz", "--ri", "--re",
    },
    "lua": {"-i", "-v", "-E", "-W"},
}
#: Single-letter short options accepted as plain flags per non-shell interpreter. Combined
#: clusters such as `python3 -OO` or `ruby -w` stay classified; other letters are unknown.
_INTERPRETER_SHORT_FLAGS = {
    "python": set("bBdEhiIOPqsSuvVx"),
    "perl": set("0abcCdDeEfFghilMmnpPsStTuUvVwWxX"),
    "ruby": set("0acdFhilnpsStuUvVwWxy"),
    "node": set("cehiprvC"),
    "php": set("aemhilv"),
    "lua": set("ivEW"),
}


def _interpreter_family(name: str) -> str | None:
    if name in _SHELL_NAMES:
        return "shell"
    if name in {"python", "pythonw", "pypy", "pypy3"} or name.startswith(
        ("python2", "python3")
    ):
        return "python"
    for prefix, family in (
        ("perl", "perl"),
        ("ruby", "ruby"),
        ("node", "node"),
        ("php", "php"),
        ("lua", "lua"),
    ):
        if name.startswith(prefix):
            return family
    return None


def _cmdline_path(token: str, cwd: str) -> str:
    """Resolve a command-line path token against the ancestor's cwd when it is relative."""
    if token.startswith("/") or not cwd:
        return token
    return os.path.normpath(os.path.join(cwd, token))


def _append_candidates(
    tokens: list[str], argv: list[str], start: int, cwd: str
) -> None:
    """Add every remaining token and its path-shaped suffixes as fail-safe candidates.

    Used when an option or launcher cannot be classified: the option may consume a path
    (`-I/srv/old/lib`, `--config=/srv/old/...`) or the next token may be the real script, so
    none of the remainder may be discarded silently.
    """
    for arg in argv[start:]:
        resolved = _cmdline_path(arg, cwd)
        tokens.append(resolved)
        position = arg.find("/")
        while position != -1:
            suffix = _cmdline_path(arg[position:], cwd)
            if suffix != resolved:
                tokens.append(suffix)
            position = arg.find("/", position + 1)


def _skip_command_wrapper(
    argv: list[str], index: int, cwd: str, tokens: list[str]
) -> tuple[int, bool]:
    """Index of the program a wrapper such as `timeout`/`env` runs, and whether it was classified.

    The wrapper's own option values are live dependencies too (`sudo --chroot /srv/old`,
    `sudo -D/srv/old`, `env FOO=/srv/old`), so they are recorded in ``tokens`` while the options
    are consumed. An option the wrapper table does not know leaves the invocation unclassified
    (``False``): the caller then reports any remaining path instead of exempting it.
    """
    wrapper = Path(argv[index]).name
    value_flags = _CMD_WRAPPERS[wrapper]
    plain_flags = _CMD_WRAPPER_FLAGS.get(wrapper, set())
    i = index + 1
    while i < len(argv):
        token = argv[i]
        if token == "--":
            i += 1
            break
        if token in value_flags:
            if i + 1 >= len(argv):
                _append_candidates(tokens, argv, i + 1, cwd)
                return len(argv), False
            tokens.append(_cmdline_path(argv[i + 1], cwd))
            i += 2
            continue
        if token in plain_flags:
            i += 1
            continue
        if token.startswith("-") and token != "-":
            flag, separator, attached = token.partition("=")
            if separator and attached and flag in (value_flags | plain_flags):
                tokens.append(_cmdline_path(attached, cwd))
                i += 1
                continue
            matched = False
            if not token.startswith("--"):
                for value_flag in value_flags:
                    if (
                        not value_flag.startswith("--")
                        and token.startswith(value_flag)
                        and len(token) > len(value_flag)
                    ):
                        tokens.append(_cmdline_path(token[len(value_flag) :], cwd))
                        matched = True
                        break
            if not matched and wrapper == "nice" and token[1:].isdigit():
                matched = True  # legacy `nice -10 COMMAND`
            if (
                not matched
                and token.startswith("-")
                and not token.startswith("--")
                and token[1:].isalpha()
                and all(f"-{ch}" in plain_flags for ch in token[1:])
            ):
                matched = True  # short flag cluster, e.g. `sudo -EH`
            if matched:
                i += 1
                continue
            _append_candidates(tokens, argv, i, cwd)
            return len(argv), False
        if (
            wrapper in {"env", "sudo", "doas"}
            and "=" in token
            and not token.startswith("=")
        ):
            tokens.append(token)
            i += 1
            continue
        break
    i += _CMD_WRAPPER_OPERANDS.get(wrapper, 0)
    return min(i, len(argv)), True


def _interpreter_executed_tokens(
    argv: list[str], index: int, family: str, cwd: str
) -> tuple[list[str], bool]:
    """The script/inline code an interpreter runs and whether the invocation was classified."""
    tokens: list[str] = []
    inline_flags = _INLINE_CODE_FLAGS[family]
    value_flags = _INTERPRETER_VALUE_FLAGS[family]
    script_flags = _SCRIPT_FLAGS.get(family, set())
    plain_flags = _INTERPRETER_FLAGS.get(family, set())
    short_flags = _INTERPRETER_SHORT_FLAGS.get(family, set())
    continue_after_inline = family in _CONTINUE_AFTER_INLINE_FAMILIES
    continue_after_script = family in _CONTINUE_AFTER_SCRIPT_FAMILIES
    saw_inline = False
    saw_script = False
    stdin_mode = False
    i = index + 1
    while i < len(argv):
        token = argv[i]
        if token == "--":
            i += 1
            break
        if token == "-" or (
            not token.startswith("-")
            and not (family == "shell" and token.startswith("+"))
        ):
            break
        if token in inline_flags:
            if i + 1 >= len(argv):
                return tokens, False
            tokens.append(argv[i + 1])
            saw_inline = True
            if continue_after_inline:
                i += 2
                continue
            return tokens, True
        flag, separator, attached = token.partition("=")
        if separator and flag in inline_flags and family != "shell":
            tokens.append(attached)
            saw_inline = True
            if continue_after_inline:
                i += 1
                continue
            return tokens, True
        attached_inline = False
        if family != "shell":
            for inline_flag in inline_flags:
                if (
                    not inline_flag.startswith("--")
                    and token.startswith(inline_flag)
                    and len(token) > len(inline_flag)
                ):
                    tokens.append(token[len(inline_flag) :])
                    attached_inline = True
                    break
        if attached_inline:
            saw_inline = True
            if continue_after_inline:
                i += 1
                continue
            return tokens, True
        if flag in script_flags:
            if separator:
                tokens.append(_cmdline_path(attached, cwd))
            elif i + 1 < len(argv):
                tokens.append(_cmdline_path(argv[i + 1], cwd))
            else:
                return tokens, False
            saw_script = True
            if not continue_after_script:
                return tokens, True
            i += 1 if separator else 2
            continue
        attached_script = False
        for script_flag in script_flags:
            if (
                not script_flag.startswith("--")
                and token.startswith(script_flag)
                and len(token) > len(script_flag)
            ):
                tokens.append(_cmdline_path(token[len(script_flag) :], cwd))
                attached_script = True
                break
        if attached_script:
            saw_script = True
            if not continue_after_script:
                return tokens, True
            i += 1
            continue
        if family == "python" and flag == "-m":
            return tokens, i + 1 < len(argv)  # a module name is not a filesystem path
        if flag in value_flags:
            if separator:
                tokens.append(_cmdline_path(attached, cwd))
                i += 1
            else:
                if i + 1 >= len(argv):
                    return tokens, False
                tokens.append(_cmdline_path(argv[i + 1], cwd))
                i += 2
            continue
        attached_value = False
        for value_flag in value_flags:
            if (
                not value_flag.startswith("--")
                and token.startswith(value_flag)
                and len(token) > len(value_flag)
            ):
                tokens.append(_cmdline_path(token[len(value_flag) :], cwd))
                attached_value = True
                break
        if attached_value:
            i += 1
            continue
        if token in plain_flags:
            i += 1
            continue
        if family == "node" and token.startswith("--no-"):
            i += 1
            continue
        if family == "perl" and token.startswith(("-0", "-C", "-x")):
            if token.startswith("-x") and len(token) > 2:
                tokens.append(_cmdline_path(token[2:], cwd))
            i += 1
            continue
        if family == "ruby" and token.startswith(("-W", "-x")):
            if token.startswith("-x") and len(token) > 2:
                tokens.append(_cmdline_path(token[2:], cwd))
            i += 1
            continue
        # Combined short options (`bash -ec`, `ruby -we`, `python3 -OO`).
        if token[0] in "-+" and len(token) > 1 and token[1:].isalpha():
            letters = token[1:]
            short_inline = {
                flag[1] for flag in inline_flags if not flag.startswith("--")
            }
            if family == "shell":
                value_chars = {
                    value_flag[1]
                    for value_flag in value_flags
                    if not value_flag.startswith("--") and value_flag[0] == token[0]
                }
                has_inline = token[0] == "-" and any(
                    ch in short_inline for ch in letters
                )
                if has_inline and any(ch in value_chars for ch in letters):
                    _append_candidates(tokens, argv, i, cwd)
                    return tokens, False
                if has_inline:
                    if i + 1 >= len(argv):
                        return tokens, False
                    tokens.append(argv[i + 1])
                    return tokens, True
                operand_count = sum(1 for ch in letters if ch in value_chars)
                if i + operand_count >= len(argv):
                    _append_candidates(tokens, argv, i, cwd)
                    return tokens, False
                for offset in range(1, operand_count + 1):
                    tokens.append(_cmdline_path(argv[i + offset], cwd))
                if token[0] == "-" and "s" in letters:
                    stdin_mode = True
                i += 1 + operand_count
                continue
            if token[0] == "-" and any(ch in short_inline for ch in letters):
                if i + 1 >= len(argv):
                    return tokens, False
                tokens.append(argv[i + 1])
                saw_inline = True
                if continue_after_inline:
                    i += 2
                    continue
                return tokens, True
            if all(ch in short_flags for ch in letters):
                i += 1
                continue
        # Unknown option: do not guess whether it consumes the next token or the real script.
        _append_candidates(tokens, argv, i, cwd)
        return tokens, False
    if i < len(argv) and not saw_inline and not saw_script and not stdin_mode:
        tokens.append(_cmdline_path(argv[i], cwd))
    return tokens, True


def _ancestor_command_tokens(
    argv: list[str], cwd: str
) -> tuple[list[str], bool]:
    """Tokens an ancestor executes or consumes, and whether its invocation was classified.

    `sh /opt/gate.sh --path /srv/old` forwards the path: the shell runs a script outside the
    tree and the path is only an argument, so it is exempt. A recognized launcher with an
    unknown option, or an unrecognized launcher (`java -jar /srv/old/supervisor.jar`), cannot be
    proven to forward only; it stays unclassified and `scan_processes` reports the path instead
    of exempting it.
    """
    tokens: list[str] = []
    i = 0
    classified = True
    while i < len(argv):
        program = Path(argv[i]).name
        tokens.append(_cmdline_path(argv[i], cwd))
        if program in _CMD_WRAPPERS:
            i, classified = _skip_command_wrapper(argv, i, cwd, tokens)
            if not classified:
                break
            continue
        family = _interpreter_family(program)
        if family is not None:
            interpreter_tokens, classified = _interpreter_executed_tokens(
                argv, i, family, cwd
            )
            tokens.extend(interpreter_tokens)
        else:
            _append_candidates(tokens, argv, i + 1, cwd)
            classified = False
        break
    return tokens, classified


def scan_processes(proc_root: Path, needle: str) -> list[dict]:
    """Find running processes whose cwd or command line mentions the path.

    A process that was started from the directory keeps the directory alive even after the
    files are gone — and it is the classic reason a "deleted" tree is still in use.
    """
    hits: list[dict] = []
    unreadable = 0
    root = Path(proc_root)
    root_info, root_error = _stat_or_none(root)
    if root_error is not None:
        return [
            *hits,
            {
                "file": str(root),
                "line": 0,
                "status": True,
                "text": (
                    f"process root could not be examined "
                    f"({root_error.__class__.__name__}); NOT audited"
                ),
            },
        ]
    if root_info is None or not stat.S_ISDIR(root_info.st_mode):
        return hits
    try:
        entries = list(root.iterdir())
    except OSError as exc:
        return [
            *hits,
            {
                "file": str(root),
                "line": 0,
                "status": True,
                "text": f"process root could not be listed ({exc.__class__.__name__}); NOT audited",
            },
        ]
    for entry in entries:
        if not entry.name.isdecimal() or entry.name in {str(p) for p in SELF_PIDS}:
            continue
        cwd = ""
        try:
            cwd = os.readlink(entry / "cwd")
        except (FileNotFoundError, ProcessLookupError):
            pass  # the process ended or has no cwd: nothing to inspect
        except OSError:
            # Permission denied or hidepid: the process was NOT inspected, and reading that as
            # "no match" is the fail-open a deletion gate must never take.
            unreadable += 1
        if _matches(cwd, needle):
            hits.append({"file": f"{root}/{entry.name}/cwd", "line": 0, "text": cwd})
            continue
        try:
            raw, truncated = _read_metadata(entry / "cmdline", MAX_METADATA_BYTES)
        except (FileNotFoundError, ProcessLookupError):
            continue  # the process ended between listing and reading: nothing to inspect
        except OSError:
            # Readable cwd but an unreadable command line: counting it as "no match" would call
            # a possibly-live reference clean. A non-regular file (FIFO, device) is refused before
            # open() so an injected proc root cannot hang the audit.
            unreadable += 1
            continue
        if truncated:
            # The bounded read cannot see the whole command line; report it rather than certify it.
            unreadable += 1
            continue
        # Remove only the terminating NUL separator: an empty argument (`python3 -W "" …`)
        # must stay in argv so the option/value pairing does not shift.
        parts = raw.split(b"\x00")
        if parts and parts[-1] == b"":
            parts.pop()
        argv = [part.decode(errors="ignore") for part in parts]
        cmdline = " ".join(argv)
        # PID exclusion above says "this is us"; a substring test on the script name does not.
        # `tail -f …/audit_legacy_references.py.log /srv/old/data` is a real dependency and was
        # skipped merely for mentioning the script.
        # An ancestor's command line is exempt only when it is provably merely forwarding the
        # path: requiring the audit script name missed wrappers (`sh /opt/gate.sh --path
        # /srv/old`) that invoke the audit with `"$@"`. The analysis is deliberately conservative:
        # what the ancestor executes — program, interpreter script, inline code, option values —
        # is checked, and anything it cannot classify (an unknown option, an unrecognized
        # launcher) falls back to reporting the path instead of exempting it (#355). An executed
        # token can also name the path where the cmdline boundary check cannot see it
        # (`php -f/srv/old/script.php`), so a positive execution match is authoritative.
        if int(entry.name) in CMDLINE_EXEMPT_PIDS:
            tokens, classified = _ancestor_command_tokens(argv, cwd)
            executed = any(_matches(token, needle) for token in tokens)
            if not executed:
                if classified:
                    continue  # provably only forwarding the path: exempt
                if not _matches(cmdline, needle):
                    continue  # unclassified but nothing references the audited path
        elif not _matches(cmdline, needle):
            continue
        hits.append(
            {
                "file": f"{root}/{entry.name}/cmdline",
                "line": 0,
                "text": cmdline.strip()[:200],
            }
        )
    if unreadable:
        hits.append(
            {
                "file": f"{root}/<{unreadable} processes>",
                "status": True,
                "line": 0,
                "text": (
                    f"{unreadable} process(es) could not be inspected (permission or hidepid); "
                    "run the audit as a user that can read their cwd"
                ),
            }
        )
    return hits


def find_repos(
    repos_root: Path,
    exclude: Path | None = None,
    unreadable: list[str] | None = None,
    pruned: list[str] | None = None,
) -> list[Path]:
    """Every git checkout at or below ``repos_root`` (nested ones included).

    A checkout one level deeper than ``repos_root`` used to be skipped silently, which let
    the gate report "safe to remove" while a live reference sat in a nested repository.
    Bare repositories (``HEAD`` + ``objects`` + ``refs`` at the root, as left by
    ``git clone --mirror``) are checkouts too and their metadata lives in that directory.
    """
    found: list[Path] = []
    # Resolve BEFORE walking: a relative `--repos-root .` yields relative candidates while `exclude`
    # is absolute, so the old checkout never matched and was reported as its own external dependency.
    expanded_root, expansion_error = _safe_expanduser(repos_root)
    if expanded_root is None:
        if unreadable is not None:
            unreadable.append(
                f"{repos_root} (could not be expanded: {expansion_error})"
            )
        return found
    exclude_paths = _exclude_path_variants(expanded_root, exclude)
    try:
        root = expanded_root.resolve()
    except (OSError, RuntimeError) as exc:
        if unreadable is not None:
            unreadable.append(
                f"{repos_root} (could not be resolved: {exc.__class__.__name__})"
            )
        return found
    root_info, root_error = _stat_or_none(root)
    if root_error is not None:
        if unreadable is not None:
            unreadable.append(
                f"{root} (could not be examined: {root_error.__class__.__name__})"
            )
        return found
    if root_info is None or not stat.S_ISDIR(root_info.st_mode):
        return found
    if exclude is not None and root in exclude_paths:
        # The caller pointed the search at the tree that is about to be deleted, and the walk below
        # excludes exactly that tree. Returning an empty list would certify a search that inspected
        # nothing outside the tree — the fail-open this gate exists to prevent.
        if unreadable is not None:
            unreadable.append(f"{root} (the repository root IS the audited tree)")
        return found

    # Deliberately narrower than SKIP_DIR_NAMES: source directories such as ".local" or "models" can
    # hold real checkouts; only the shared vendor/cache/CI names are pruned.
    def on_error(error: OSError) -> None:
        # The caller's collector, not a local list: a local one would be filled and dropped.
        if unreadable is not None:
            unreadable.append(str(getattr(error, "filename", "?")))

    linked: list[str] = []
    pruned_dirs: list[str] = []
    for dirpath, dirnames, _ in os.walk(root, onerror=on_error):
        # A directory symlink is not descended by os.walk, so a checkout reachable only through it
        # was neither searched nor recorded — the same blind spot scan_tree had. Exclusion comes
        # first so the tree we deliberately skip cannot report itself.
        current = Path(dirpath)
        if exclude_paths and any(
            current == candidate or candidate in current.parents for candidate in exclude_paths
        ):
            dirnames[:] = []
            continue
        for name in dirnames:
            candidate = current / name
            if exclude_paths and any(
                candidate == item or item in candidate.parents
                for item in exclude_paths
            ):
                continue
            candidate_info, candidate_error = _lstat_or_none(candidate)
            if candidate_error is not None:
                if unreadable is not None:
                    unreadable.append(
                        f"{candidate} (could not be examined: "
                        f"{candidate_error.__class__.__name__})"
                    )
                continue
            if candidate_info is not None and stat.S_ISLNK(candidate_info.st_mode):
                if name not in REPO_SEARCH_SKIP:
                    linked.append(str(candidate))
        # .git is repository metadata, not another checkout. Other pruned names are policy pruning:
        # retain the performance bound, and report the omission separately from a scan gap.
        pruned_dirs.extend(
            str(current / d) for d in dirnames if d in REPO_SEARCH_SKIP - {".git"}
        )
        dirnames[:] = [d for d in dirnames if d not in REPO_SEARCH_SKIP]
        try:
            entries = os.listdir(current)
        except OSError as exc:
            on_error(exc)
            continue
        bare = ".git" not in entries and {"HEAD", "objects", "refs"} <= set(entries)
        if ".git" in entries or bare:
            found.append(current)
            if bare:
                # A bare repository holds only metadata below its root; descending into objects
                # and refs would walk every loose object looking for checkouts that cannot exist.
                dirnames[:] = []
                continue
            # Keep descending: an independent clone can live *inside* another checkout
            # (tools/dep), and the parent's `git grep` cannot see it because those files are
            # untracked there.
    if linked and unreadable is not None:
        unreadable.append(
            f"<{len(linked)} symlinked directories not searched>: " + ", ".join(linked[:5])
        )
    if pruned_dirs and pruned is not None:
        pruned.extend(pruned_dirs)
    return found


def _run_capture_bounded(
    argv: list[str], limit: int, timeout: float = 120.0, errors: str = "replace"
) -> tuple[int, str, str, bool]:
    """Run a command and stop it as soon as its output passes ``limit`` bytes.

    Spooling the whole output to a file first is not a bound: tonnes of small matching files fill the
    temporary filesystem — or tmpfs memory — before any check happens. The child's streams are
    drained here and it is killed the moment the cap is crossed. The return value is
    ``(returncode, stdout, stderr, truncated)``. ``errors`` is the stdout decode handler; filename
    inventories pass ``surrogateescape`` so a non-UTF-8 byte survives the round trip to the filesystem.
    """
    popen_kwargs = {"start_new_session": True} if os.name == "posix" else {}
    process = subprocess.Popen(
        argv,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        **popen_kwargs,
    )
    chunks: list[bytes] = []
    stderr_chunks: list[bytes] = []
    total = 0
    truncated = False
    timed_out = False

    def terminate() -> None:
        pid = getattr(process, "pid", None)
        if pid and hasattr(os, "killpg"):
            try:
                os.killpg(pid, signal.SIGKILL)
                return
            except (OSError, ValueError):
                pass
        try:
            process.kill()
        except (OSError, AttributeError, ValueError):
            pass

    def drain_stderr() -> None:
        kept = 0
        try:
            while True:
                chunk = process.stderr.read1(65536)
                if not chunk:
                    break
                if kept < MAX_GREP_STDERR:
                    take = chunk[: MAX_GREP_STDERR - kept]
                    stderr_chunks.append(take)
                    kept += len(take)
        except (OSError, ValueError):
            pass

    reader = threading.Thread(target=drain_stderr, daemon=True)
    reader.start()
    deadline = time.monotonic() + max(0.0, timeout)
    stdout = process.stdout
    stdout_fd: int | None = None
    try:
        stdout_fd = stdout.fileno()
    except (AttributeError, OSError, ValueError):
        stdout_fd = None
    try:
        while True:
            chunk = b""
            if stdout_fd is not None:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    timed_out = True
                    break
                try:
                    ready, _, _ = select.select([stdout_fd], [], [], remaining)
                except (OSError, ValueError):
                    timed_out = True
                    break
                else:
                    if not ready:
                        timed_out = True
                        break
                    try:
                        chunk = os.read(stdout_fd, 65536)
                    except OSError:
                        chunk = b""
            if stdout_fd is None:
                try:
                    read1 = getattr(stdout, "read1", None)
                    chunk = (
                        read1(65536) if read1 is not None else stdout.read(65536)
                    )
                except (OSError, TypeError, ValueError):
                    chunk = b""
            if not chunk:
                break
            if total + len(chunk) > limit:
                chunks.append(chunk[: limit - total])
                truncated = True
                break
            chunks.append(chunk)
            total += len(chunk)
        if timed_out or truncated:
            terminate()
        reader.join(timeout=5)
        try:
            returncode = process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            terminate()
            try:
                returncode = process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                returncode = -9
    finally:
        if timed_out or truncated:
            terminate()
        for stream in (process.stdout, process.stderr):
            try:
                stream.close()
            except (OSError, ValueError):
                pass
    stdout_text = b"".join(chunks).decode("utf-8", errors)
    stderr_text = b"".join(stderr_chunks).decode("utf-8", "replace")
    if timed_out:
        truncated = True
        stderr_text = (
            f"{stderr_text}\n{CAPTURE_TIMEOUT_NOTE}"
            if stderr_text
            else CAPTURE_TIMEOUT_NOTE
        )
    return (
        returncode,
        stdout_text,
        stderr_text,
        truncated,
    )


def _capture_timed_out(stderr: str) -> bool:
    return CAPTURE_TIMEOUT_NOTE in stderr


def _run_git_grep(argv: list[str], limit: int, timeout: float = 120.0) -> tuple[int, str, str, bool]:
    """Run ``git grep`` with a bounded capture; see ``_run_capture_bounded``.

    ``-z`` prints paths verbatim, so non-UTF-8 names must decode with ``surrogateescape``
    (like the git inventories) to keep naming the real file instead of U+FFFD.
    """
    return _run_capture_bounded(argv, limit, timeout, errors="surrogateescape")


def scan_repos(
    repos_root: Path, needle: str, exclude: Path | None = None
) -> list[dict]:
    """Scan tracked, untracked and ignored files in every checkout under ``repos_root``.

    Failures are recorded as findings rather than skipped: ``git grep`` exits 1 on
    "no match" and >1 on error, and a repo that could not be audited must not read as clean
    — a deletion gate that fails open is worse than no gate.
    """
    hits: list[dict] = []
    # The repository root can be a link into the tree as well. find_repos() resolves it before
    # walking, so that link was erased before anything judged it, and the exclusion then skipped
    # every entry: a clean "no repositories" for a root that points straight into the tree.
    expanded_root, expansion_error = _safe_expanduser(repos_root)
    if expanded_root is None:
        return [
            {
                "file": str(repos_root),
                "line": 0,
                "status": True,
                "text": (
                    f"repository root could not be expanded "
                    f"({expansion_error}); NOT audited"
                ),
            }
        ]
    hits.extend(_link_hits(Path(os.path.abspath(expanded_root)), needle))
    unreadable: list[str] = []
    pruned: list[str] = []
    found = find_repos(repos_root, exclude=exclude, unreadable=unreadable, pruned=pruned)
    if unreadable:
        # A directory the walk could not list is not "no repositories here".
        hits.append(
            {
                "file": f"{repos_root}/<{len(unreadable)} unscanned directories>",
                "status": True,
                "line": 0,
                "text": "directories that were NOT searched for repositories: "
                + ", ".join(unreadable[:5]),
            }
        )
    if pruned:
        # Policy pruning is reported for transparency but is not an unscanned root: otherwise a
        # normal checkout with node_modules/.venv could never produce a clean audit.
        hits.append(
            {
                "file": f"{repos_root}/<{len(pruned)} pruned directories>",
                "line": 0,
                "policy": True,
                "text": (
                    "vendor/CI directories were pruned by name (REPO_SEARCH_SKIP) and not "
                    "searched for repositories: " + ", ".join(pruned[:5])
                ),
            }
        )
    pointer_excludes: list[Path] = []
    if exclude is not None:
        pointer_excludes.append(exclude)
        try:
            resolved_exclude = exclude.resolve()
        except (OSError, RuntimeError):
            resolved_exclude = None
        if resolved_exclude is not None and resolved_exclude != exclude:
            pointer_excludes.append(resolved_exclude)
    seen_hook_dirs: set[str] = set()
    seen_origins: set[str] = set()
    for candidate in found:
        # A linked worktree or a submodule is a checkout whose Git metadata lives elsewhere. The
        # pointer is the only trace of that dependency, and git grep never reads it.
        hits.extend(scan_git_pointer(candidate, needle))
        # A shared/reference clone borrows its object store; that pointer is not worktree content.
        hits.extend(scan_alternates(candidate, needle))
        # Configuration is a dependency too, and git never reports it as one.
        hits.extend(scan_git_config(candidate, needle))
        hits.extend(
            scan_git_config_semantics(
                candidate,
                needle,
                seen_hook_dirs=seen_hook_dirs,
                seen_origins=seen_origins,
            )
        )
        hits.extend(scan_git_hooks(candidate, needle))
        hits.extend(scan_git_refs(candidate, needle))
        hits.extend(scan_git_common_dir(candidate, needle))
        # A bare repository has no worktree: `git ls-files`/`git grep` reject it outright, while
        # its config, hooks, refs and object store were just inspected above.
        if _is_bare_repository(candidate):
            continue
        pointer_paths, pointer_listing_hits = _repo_pointer_paths(candidate)
        hits.extend(pointer_listing_hits)
        if pointer_paths is not None:
            hits.extend(
                _scan_repo_pointers(
                    candidate,
                    needle,
                    pointer_excludes,
                    pointer_paths=pointer_paths,
                )
            )
        # When the audited tree sits inside this checkout, `git grep` would walk into it and report
        # the tree's own files as external dependencies — defeating the self-exclusion and scanning
        # its large runtime assets. Exclude that subtree as a pathspec.
        # Vendor/cache directories are excluded from both inventories and grep while root-level
        # ignored files such as `.env` remain searchable.
        pathspec: list[str] = [
            "--",
            *(f":(exclude,glob)**/{name}/**" for name in sorted(REPO_VENDOR_DIR_NAMES)),
        ]
        if exclude is not None:
            try:
                relative = exclude.resolve().relative_to(candidate.resolve())
            except (ValueError, OSError):
                relative = None
            if relative is not None and relative.parts:
                # Literal: a directory named `old[1]` must exclude itself, not its sibling `old1` as a
                # glob would — and with `old1` excluded, a reference in it was never reported.
                pathspec.append(f":(exclude,literal){relative.as_posix()}")
        # Bound what git grep walks and may return: an ignored multi-gigabyte log with the needle on
        # every line was scanned in full, and unbounded capture buffered it — an OOM, not a note.
        oversized: list[str] = []
        try:
            inventory_code, inventory_text, inventory_err, inventory_truncated = _run_capture_bounded(
                ["git", "-C", str(candidate), "ls-files", "-z", "--cached", "--others", *pathspec],
                limit=MAX_INVENTORY_OUTPUT,
                errors="surrogateescape",
            )
        except (OSError, subprocess.SubprocessError) as exc:
            hits.append(
                {
                    "file": f"{candidate}/<unaudited content>",
                    "status": True,
                    "line": 0,
                    "text": f"git ls-files failed ({exc.__class__.__name__}); files could not be bounded",
                }
            )
        else:
            # A killed child exits non-zero AND leaves truncated=True; the truncation diagnostic
            # must not depend on which of the two lands first, and the partial inventory stays
            # usable for the oversize check below.
            if inventory_truncated:
                hits.append(
                    {
                        "file": f"{candidate}/<unaudited content>",
                        "status": True,
                        "line": 0,
                        "text": (
                            "git ls-files inventory command timed out; "
                            "file list NOT fully inventoried"
                            if _capture_timed_out(inventory_err)
                            else f"git ls-files inventory exceeded "
                            f"{MAX_INVENTORY_OUTPUT} bytes; "
                            "file list NOT fully inventoried"
                        ),
                    }
                )
            elif inventory_code != 0:
                hits.append(
                    {
                        "file": f"{candidate}/<unaudited content>",
                        "status": True,
                        "line": 0,
                        "text": f"git ls-files failed (exit {inventory_code}); files could not be bounded",
                    }
                )
            if inventory_code == 0 or inventory_truncated:
                listed = inventory_text.split("\0")
                if inventory_truncated and listed and not inventory_text.endswith("\0"):
                    listed = listed[:-1]
                for path in set(listed) - {""}:
                    entry = candidate / path
                    try:
                        info = entry.lstat()
                    except OSError:
                        continue
                    if stat.S_ISREG(info.st_mode) and info.st_size > MAX_SCAN_BYTES:
                        # Probe the head like scan_file: an oversized binary is data, not an
                        # unaudited text file that would force exit 6.
                        try:
                            with entry.open("rb") as handle:
                                head = handle.read(min(2048, MAX_SCAN_BYTES + 1))
                        except FileNotFoundError:
                            continue
                        except OSError:
                            oversized.append(path)
                            continue
                        if b"\x00" not in head:
                            oversized.append(path)
                if oversized:
                    hits.append(
                        {
                            "file": f"{candidate}/<oversized files>",
                            "status": True,
                            "line": 0,
                            "text": f"{len(oversized)} file(s) larger than {MAX_SCAN_BYTES} bytes; "
                            f"NOT content-scanned: {', '.join(oversized[:5])}",
                        }
                    )
        if len(oversized) > MAX_OVERSIZED_PATHSPEC:
            hits.append(
                {
                    "file": f"{candidate}/<unaudited content>",
                    "status": True,
                    "line": 0,
                    "text": f"{len(oversized)} oversized files exceed the exclude list bound; "
                    "content NOT scanned",
                }
            )
            continue
        grep_pathspec = list(pathspec)
        if oversized:
            exclusions = [f":(exclude,literal){path}" for path in oversized]
            grep_pathspec = (
                [*grep_pathspec, *exclusions]
                if grep_pathspec and grep_pathspec[0] == "--"
                else ["--", *exclusions]
            )
        try:
            code, out_text, err_text, truncated = _run_git_grep(
                [
                    "git",
                    "-C",
                    str(candidate),
                    "grep",
                    # `color.grep=always` wraps matches in ANSI escapes; the escape before the needle
                    # ends in `m`, which the leading-boundary check reads as a path character, so a
                    # real reference `git` found was reported by this scanner as absent.
                    "--color=never",
                    "-I",
                    "--line-number",
                    # NUL-separate the fields (`path\0lineno\0match`): plain `path:lineno:match`
                    # splits a tracked path containing ':' (notes:old.md) at the wrong colon.
                    "-z",
                    # --untracked alone still skips .gitignore'd files; a gitignored .env can
                    # hold the only reference.
                    "--untracked",
                    "--no-exclude-standard",
                    "--fixed-strings",
                    *(
                        argument
                        for one in _expand_needle(needle)
                        for argument in ("-e", one)
                    ),
                    *grep_pathspec,
                ],
                limit=MAX_GREP_OUTPUT,
            )
        except (OSError, subprocess.SubprocessError) as exc:
            hits.append(
                {
                    "file": f"{candidate}/<unaudited>",
                    "status": True,
                    "line": 0,
                    "text": f"git grep failed ({exc.__class__.__name__}); repository not audited",
                }
            )
            continue
        if truncated:
            hits.append(
                {
                    "file": f"{candidate}/<unaudited content>",
                    "status": True,
                    "line": 0,
                    "text": (
                        "git grep command timed out; repository NOT fully audited"
                        if _capture_timed_out(err_text)
                        else f"git grep output exceeded {MAX_GREP_OUTPUT} bytes; "
                        "repository NOT fully audited"
                    ),
                }
            )
            continue
        # git grep never reads symlinks, tracked OR untracked. Inventory both (including ignored
        # files), then scan each link's target and content. A failed inventory is not a clean repo.
        entry_excludes = _exclude_path_variants(Path(candidate), exclude)
        try:
            links_code, links_text, links_err, links_truncated = _run_capture_bounded(
                ["git", "-C", str(candidate), "ls-files", "--cached", "--others", "-z", *pathspec],
                limit=MAX_INVENTORY_OUTPUT,
                errors="surrogateescape",
            )
        except (OSError, subprocess.SubprocessError) as exc:
            hits.append(
                {
                    "file": f"{candidate}/<unaudited symlinks>",
                    "line": 0,
                    "status": True,
                    "text": f"git ls-files failed ({exc.__class__.__name__}); symlinks NOT audited",
                }
            )
        else:
            # Same ordering as the content inventory: truncation is reported regardless of the
            # killed child's exit code, and the partial list is still inspected for links.
            if links_truncated:
                hits.append(
                    {
                        "file": f"{candidate}/<unaudited symlinks>",
                        "line": 0,
                        "status": True,
                        "text": (
                            "git ls-files inventory command timed out; "
                            "symlinks NOT fully audited"
                            if _capture_timed_out(links_err)
                            else f"git ls-files inventory exceeded "
                            f"{MAX_INVENTORY_OUTPUT} bytes; "
                            "symlinks NOT fully audited"
                        ),
                    }
                )
            elif links_code != 0:
                hits.append(
                    {
                        "file": f"{candidate}/<unaudited symlinks>",
                        "line": 0,
                        "status": True,
                        "text": f"git ls-files failed (exit {links_code}); symlinks NOT audited",
                    }
                )
            if links_code == 0 or links_truncated:
                listed = links_text.split("\0")
                if links_truncated and listed and not links_text.endswith("\0"):
                    listed = listed[:-1]
                for path in set(listed) - {""}:
                    link = candidate / path
                    if any(
                        link == item or item in link.parents
                        for item in entry_excludes
                    ):
                        continue
                    try:
                        mode = link.lstat().st_mode
                    except FileNotFoundError:
                        continue  # a tracked file can legitimately be deleted in the worktree
                    except OSError as exc:
                        hits.append(
                            {
                                "file": str(link),
                                "line": 0,
                                "status": True,
                                "text": f"file type could not be read ({exc.__class__.__name__}); NOT audited",
                            }
                        )
                        continue
                    if stat.S_ISLNK(mode):
                        hits.extend(scan_file(link, needle))
                    elif (
                        stat.S_ISREG(mode)
                        and path not in oversized
                        and _looks_like_systemd_unit(path)
                    ):
                        # git grep only searches the literal needle; a tracked unit or drop-in
                        # with an escaped path (\x2d) or a linked directive would be missed.
                        hits.extend(scan_file(link, needle))

        # Git can emit read/stat errors yet exit 1 (no matches) or 0 (another file matched).
        # Exit status alone therefore cannot establish a complete scan. Keep actual hits too.
        if err_text.strip():
            hits.append(
                {
                    "file": f"{candidate}/<unaudited content>",
                    "line": 0,
                    "status": True,
                    "text": "git grep reported diagnostics; repository NOT fully audited",
                }
            )
        if code == 1:
            continue  # no matches; any diagnostics above still prevent a clean audit
        # returncode 1 is "searched, no match". Anything else — including a negative code from a
        # signal such as the OOM killer — means the repository was not audited.
        if code not in (0, 1):
            hits.append(
                {
                    "file": f"{candidate}/<unaudited>",
                    "line": 0,
                    "status": True,
                    "text": f"git grep exited {code}; repository not audited",
                }
            )
            continue
        # `git grep --line-number -z` emits `path\0lineno\0match\n` per hit, with the path
        # verbatim: colons and even newlines in it stay part of the path instead of colliding
        # with the line-number field.
        for record in re.finditer(r"([^\0]+)\0([^\0]*)\0([^\n]*)\n?", out_text):
            location, lineno, text = record.groups()
            # CRLF files keep the CR before ``\n``; splitlines() used to drop it with the break.
            text = text.rstrip("\r")
            number = int(lineno) if lineno.isdigit() else 0
            # `git grep --fixed-strings` is a plain substring match, so a needle of /srv/old
            # also hits /srv/old-loop. The boundary test is what makes the finding real.
            if not _matches(text, needle):
                continue
            hits.append(
                {
                    "file": f"{candidate}/{location}",
                    "line": number,
                    "text": text.strip()[:200],
                }
            )
    return hits


def _looks_like_systemd_unit(relative: str) -> bool:
    """True for a unit file name or a drop-in under `<unit>.d/*.conf`."""
    path = Path(relative)
    suffix = path.suffix.lower()
    if suffix in UNIT_FILE_SUFFIXES:
        return True
    if suffix != ".conf":
        return False
    for part in path.parts[:-1]:
        lowered = part.lower()
        if lowered in UNIT_TYPE_DROPIN_DIRS:
            return True
        if lowered.endswith(".d") and Path(part[:-2]).suffix.lower() in UNIT_FILE_SUFFIXES:
            return True
    return False


def normalize_needle(raw: str, home_root=None) -> str:
    """The canonical string to search for.

    ``--path "/srv/old "`` with a stray space from a copy-paste matched nothing anywhere and let
    the gate reach exit 0 "safe to remove" for a tree that live units still reference — the one
    way this tool must never be wrong. Whitespace is stripped, ``~`` expanded, ``.``/``..``
    resolved and a trailing slash dropped. The supplied spelling is kept; scanners additionally
    search its resolved spelling, but an unrelated reverse symlink alias cannot be inferred from
    the supplied path alone.
    """
    cleaned = (raw or "").strip()
    if not cleaned:
        return ""
    if cleaned == "~" or cleaned.startswith("~/"):
        homes = _home_roots(home_root)
        if home_root:
            explicit_homes = _home_root_variants("", "", str(home_root))
            ordered_homes = list(explicit_homes) + [
                home for home in homes if home not in explicit_homes
            ]
            resolved = _resolve_tilde_path(cleaned, tuple(ordered_homes))
        else:
            resolved = _resolve_tilde_path(cleaned, homes)
        if resolved:
            path = Path(resolved[0])
            expansion_error = None
        else:
            path, expansion_error = _safe_expanduser(cleaned)
    else:
        path, expansion_error = _safe_expanduser(cleaned)
    if path is None:
        raise ValueError(
            f"--path could not be expanded ({expansion_error}): {raw!r} names an unknown home "
            "directory; check the username spelling"
        )
    # Lexical only. `resolve()` follows symlinks, which would rewrite the needle: with /srv/old a
    # link to /mnt/checkout, a unit containing `WorkingDirectory=/srv/old` would be missed and the
    # gate could answer "safe to remove" for a path a live unit depends on. normpath collapses
    # "..", "." and duplicate separators without touching a single link.
    if not path.is_absolute():
        raise ValueError(
            f"--path must be absolute, got {raw!r}: a relative needle such as '.' can never match "
            "a unit's WorkingDirectory, so the run would report a live tree as safe"
        )
    needle = os.path.normpath(str(path)).rstrip("/") or "/"
    return _collapse_leading_slashes(needle)


def _output_safe(value):
    """Make strings printable on a UTF-8 stdout.

    Git file inventories decode non-UTF-8 names with ``surrogateescape`` so the bytes survive the
    round trip to the filesystem; a lone surrogate then raised UnicodeEncodeError in ``print`` and
    killed the CLI with a traceback instead of listing the hit or note.
    """
    if isinstance(value, str):
        return value.encode("utf-8", "replace").decode("utf-8")
    if isinstance(value, dict):
        return {key: _output_safe(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_output_safe(item) for item in value]
    return value


def collect(args) -> dict:
    home = args.home if args.home and str(args.home).strip() else None
    needle = normalize_needle(str(args.path), home_root=home)
    needles = _expand_needle(needle, home_root=home)
    root = Path(needle) if needle else Path("/")
    # A blank root is an unscanned root, never the current directory: `Path("")` is `.`, so an
    # explicit `--units-dir ""` / `--cron-dir ""` / `--proc-root ""` used to scan the caller's cwd
    # and still report a clean audit.
    units = [entry for entry in args.units_dir if str(entry).strip()]
    cron = [entry for entry in args.cron_dir if str(entry).strip()]
    proc_root = args.proc_root if str(args.proc_root).strip() else ""
    repos_root = args.repos_root if args.repos_root and str(args.repos_root).strip() else None
    proc_paths: list[Path] = []
    proc_error: str | None = None
    if proc_root:
        proc_paths, proc_error = _expand_audited_roots(proc_root, home)
    repos_paths: list[Path] = []
    repos_error: str | None = None
    if repos_root:
        repos_paths, repos_error = _expand_audited_roots(repos_root, home)
    home_path, home_error = _safe_expanduser(home) if home else (None, None)

    def expansion_status(label: str, raw: str, error: str | None) -> list[dict]:
        return [
            {
                "file": str(raw),
                "line": 0,
                "status": True,
                "text": (
                    f"{label} root could not be expanded ({error}); NOT audited"
                ),
            }
        ]

    global _AUDITED_HOME
    previous_audited_home = _AUDITED_HOME
    _AUDITED_HOME = str(home) if home else None
    try:
        processes = (
            expansion_status("process", proc_root, proc_error)
            if proc_error
            else [
                hit
                for path in proc_paths
                for hit in scan_processes(path, needles)
            ]
        )
        repos = (
            expansion_status("repository", repos_root, repos_error)
            if repos_error
            else [
                hit
                for path in repos_paths
                for hit in scan_repos(path, needles, exclude=root)
            ]
            if repos_paths
            else None
        )
        dotfiles = (
            expansion_status("dotfile", home, home_error)
            if home_error
            else scan_tree(home_path, needles, exclude=root)
            if home_path is not None
            else None
        )
        result = {
            "needle": needle,
            "units": scan_units(units, needles),
            "cron": scan_cron(
                cron,
                args.crontab_lines,
                needles,
                getattr(args, "crontab_note", ""),
                exclude=root,
            ),
            "processes": processes,
            # None means "not scanned" — reporting it as an empty list would read as "checked,
            # clean", which is the one mistake a deletion gate must never make.
            "repos": repos,
            "dotfiles": dotfiles,
        }
    finally:
        _AUDITED_HOME = previous_audited_home
    return result


def main(argv=None) -> int:
    global _AUDITED_HOME
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {VERSION}")
    parser.add_argument(
        "--path",
        required=True,
        help=(
            "the absolute path that must disappear; both its supplied and resolved spellings are "
            "searched, but literal text using another symlink alias must use the supplied spelling"
        ),
    )
    # No list defaults here: with action="append", argparse appends to the default, so a
    # caller scoping the scan would silently ALSO scan the host's real unit directories.
    parser.add_argument(
        "--units-dir",
        action="append",
        default=None,
        help="systemd unit directories (repeatable; default: the host's)",
    )
    parser.add_argument(
        "--cron-dir",
        action="append",
        default=None,
        help="cron directories (repeatable; default: the host's)",
    )
    parser.add_argument("--proc-root", default="/proc", help="process table root")
    parser.add_argument(
        "--repos-root", default=None, help="scan git checkouts under this directory"
    )
    parser.add_argument(
        "--home", default=None, help="scan dotfiles/configs under this directory"
    )
    parser.add_argument(
        "--no-crontab",
        action="store_true",
        help="skip the current user's crontab (keeps a scan hermetic in tests)",
    )
    parser.add_argument("--json", action="store_true", help="machine-readable output")
    args = parser.parse_args(argv)

    if not args.path.strip():
        parser.error("--path must not be empty")
    expanded_path, path_expansion_error = _safe_expanduser(args.path.strip())
    if expanded_path is None:
        parser.error(
            f"--path could not be expanded ({path_expansion_error}): "
            f"{args.path.strip()!r} names an unknown home directory; check the username spelling"
        )
    if not expanded_path.is_absolute():
        parser.error(
            "--path must be an absolute path: a relative needle such as '.' can never match a "
            "unit's WorkingDirectory, and the run would declare a live tree safe"
        )

    args.units_explicit = args.units_dir is not None
    args.cron_explicit = args.cron_dir is not None
    args.home_explicit = args.home is not None
    args.repos_explicit = args.repos_root is not None
    if args.units_dir is None:
        previous_audited_home = _AUDITED_HOME
        _AUDITED_HOME = str(args.home) if args.home and str(args.home).strip() else None
        try:
            args.units_dir = default_unit_dirs()
        finally:
            _AUDITED_HOME = previous_audited_home
    if args.cron_dir is None:
        # /etc/crontab is the *system* crontab file, not a directory, and it is where
        # distro- and admin-level jobs usually live.
        args.cron_dir = list(DEFAULT_CRON_ROOTS)

    if args.no_crontab:
        args.crontab_lines = []
    else:
        # "no crontab for <user>" is a complete answer (this user has none); every other non-zero
        # exit, and any failure to run the command at all, means the crontab was NOT read. Treating
        # both as an empty list made a broken `crontab` binary produce "the path is safe to remove"
        # with exit 0 — measured 2026-12-08 with a stub that exits 1.
        args.crontab_lines = []
        args.crontab_note = ""
        try:
            completed = subprocess.run(
                ["crontab", "-l"],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=30,
            )
        except (OSError, subprocess.SubprocessError) as error:
            args.crontab_note = f"the user crontab could not be read ({error.__class__.__name__})"
        else:
            stderr = (completed.stderr or "").strip()
            if completed.returncode == 0:
                args.crontab_lines = completed.stdout.splitlines()
            elif "no crontab for" in stderr.lower():
                pass  # a real, empty answer
            else:
                detail = stderr.splitlines()[0][:120] if stderr else f"exit {completed.returncode}"
                args.crontab_note = f"the user crontab could not be read ({detail})"

    report = collect(args)

    # A root the caller named explicitly but that does not exist must not read as "none, clean":
    # a typo'd `--home /home/flpi` produced a final exit 0 "safe to remove". Defaults are exempt —
    # /etc/cron.monthly legitimately need not exist.
    # Existence is not enough: a regular FILE passed as --home / --repos-root / --units-dir exists,
    # so the check passed while the scanner returned an empty list for it — a clean result for an
    # unscanned category. `--cron-dir` legitimately accepts regular files (/etc/crontab), but not
    # FIFOs/sockets/devices, and `--proc-root` was never validated at all.
    root_errors: dict[tuple[str, str], str] = {}
    audited_home = args.home if args.home and str(args.home).strip() else None

    def _bad_root(key: str, value, explicit: bool) -> bool:
        if not explicit:
            return False
        entries = value if isinstance(value, list) else [value]
        wants_dir = key in {"units", "dotfiles", "repos", "processes"}
        accepts_dir_or_file = key == "cron"
        for entry in entries:
            if entry is None or not str(entry).strip():
                return True
            # Resolve `~/...` against every audited home, exactly as collect()/scan_cron()/
            # scan_units()/default_unit_dirs() do. Expanding against the process `$HOME` alone
            # treated a root the scan did inspect as missing whenever `$HOME` differed from
            # `--home` (e.g. `HOME=/root --home /home/flip --cron-dir '~/cron'`).
            paths, expansion_error = _expand_audited_roots(str(entry), audited_home)
            if not paths:
                root_errors[(key, str(entry))] = expansion_error or "RuntimeError"
                return True
            entry_error: str | None = None
            entry_ok = False
            for path in paths:
                path_info, path_error = _stat_or_none(path)
                if path_error is not None:
                    entry_error = entry_error or path_error.__class__.__name__
                    continue
                if path_info is None:
                    continue
                if wants_dir and not stat.S_ISDIR(path_info.st_mode):
                    continue
                if accepts_dir_or_file and not (
                    stat.S_ISDIR(path_info.st_mode) or stat.S_ISREG(path_info.st_mode)
                ):
                    continue
                entry_ok = True
                break
            if entry_ok:
                continue
            if entry_error is not None:
                root_errors[(key, str(entry))] = entry_error
            return True
        return False

    missing = [
        (key, value)
        for key, value, explicit in (
            ("units", args.units_dir, args.units_explicit),
            ("cron", args.cron_dir, args.cron_explicit),
            ("dotfiles", args.home, args.home_explicit),
            ("repos", args.repos_root, args.repos_explicit),
            ("processes", args.proc_root, True),
        )
        if _bad_root(key, value, explicit)
    ]
    for key, value in missing:
        entries = value if isinstance(value, list) else [value]
        shown = ", ".join(str(entry) for entry in entries)
        errors = [
            f"{entry} ({root_errors[(key, str(entry))]})"
            for entry in entries
            if (key, str(entry)) in root_errors
        ]
        unreadable = f"; could not be examined: {', '.join(errors)}" if errors else ""
        expected = "a directory or a regular file" if key == "cron" else "a directory"
        note = {
            "file": f"<{key} root>",
            "status": True,
            "line": 0,
            "text": (
                f"a root you named explicitly is missing or is not {expected} (blank entries are "
                f"missing roots): {shown}{unreadable} — nothing was scanned there, so this is not "
                "a clean audit"
            ),
        }
        report[key] = (report[key] or []) + [note]

    # A root the caller named that lies inside the tree is the same non-answer as a missing one.
    # Everything it holds is deleted along with the path, so a clean result there is not evidence
    # about what still depends on the path — and it used to end in exit 0 "safe to remove", which
    # is the one verdict this gate must never reach from a scan that could not prove anything.
    # Explicit roots only, exactly like the existence check: the host defaults are not the caller's
    # declaration of scope, and a default that happens to sit inside the tree must not make a
    # scoped run incomplete.
    trees = [Path(report["needle"])]
    try:
        resolved_tree = Path(report["needle"]).resolve()
    except (OSError, RuntimeError):
        resolved_tree = trees[0]
    if resolved_tree not in trees:
        trees.append(resolved_tree)

    def _inside_trees(entry) -> list[tuple[Path, Path, bool]]:
        """Every ``(root, tree, is_the_tree)`` expansion sitting at or below the audited path."""
        paths, _expansion_error = _expand_audited_roots(entry, audited_home)
        relations: list[tuple[Path, Path, bool]] = []
        for path in paths:
            path_info, path_error = _stat_or_none(path)
            if path_error is not None:
                continue  # the missing-root note above already reports the unreadable root
            if path_info is None:
                continue  # the missing-root note above already covers it
            try:
                resolved = path.resolve()
            except (OSError, RuntimeError):
                continue  # it cannot be placed; that is not evidence it is outside the tree
            for tree in trees:
                if resolved == tree:
                    relation = (path, tree, True)
                elif tree in resolved.parents:
                    relation = (path, tree, False)
                else:
                    continue
                if relation not in relations:
                    relations.append(relation)
        return relations

    for key, value, explicit in (
        ("units", args.units_dir, args.units_explicit),
        ("cron", args.cron_dir, args.cron_explicit),
        ("dotfiles", args.home, args.home_explicit),
        ("repos", args.repos_root, args.repos_explicit),
        ("processes", args.proc_root, True),
    ):
        if not explicit or not value:
            continue
        for entry in value if isinstance(value, list) else [value]:
            if entry is None or not str(entry).strip():
                continue  # the blank-root note above already covers it
            for path, tree, is_the_tree in _inside_trees(entry):
                if is_the_tree:
                    detail = (
                        f"this root IS the path that is about to be deleted ({path}): nothing "
                        "outside it was scanned, so no dependency outside that path could have "
                        "been found — this is not a clean audit"
                    )
                else:
                    detail = (
                        "this root lies inside the path that is about to be deleted "
                        f"({path} → {tree}): it disappears with that path, so a clean result there "
                        "proves nothing about what still depends on it — this is not a clean audit"
                    )
                report[key] = (report[key] or []) + [
                    {"file": str(path), "status": True, "line": 0, "text": detail}
                ]

    categories = {
        k: v
        for k, v in report.items()
        if k != "needle" and (isinstance(v, list) or v is None)
    }
    # Status notes ("<unaudited>", unreadable roots) describe what was NOT scanned. They must never
    # count as references: otherwise a summary line alone drives exit 1 and the documented exit 6
    # ("incomplete audit") becomes unreachable.
    notes = [h for v in categories.values() if v for h in v if h.get("status")]
    # Policy pruning (vendor/cache directories skipped by name) is reported but does not make the
    # audit incomplete; genuinely unscanned roots still land in `notes` above.
    pruned = [h for v in categories.values() if v for h in v if h.get("policy")]
    clean = {
        key: (
            [h for h in value if not h.get("status") and not h.get("policy")]
            if value
            else value
        )
        for key, value in categories.items()
    }
    total = sum(len(v) for v in clean.values() if v)
    report["needle"] = _output_safe(report["needle"])
    clean = _output_safe(clean)
    notes = _output_safe(notes)
    pruned = _output_safe(pruned)

    if args.json:
        print(
            json.dumps(
                {
                    "needle": report["needle"],
                    "total": total,
                    **clean,
                    "notes": notes,
                    "pruned": pruned,
                },
                indent=2,
            )
        )
        if total:
            return 1
        return 6 if notes or any(v is None for v in categories.values()) else 0

    print(f"looking for references to: {report['needle']}\n")
    labels = {
        "units": "systemd units",
        "cron": "cron",
        "processes": "running processes",
        "repos": "other git repositories",
        "dotfiles": "home config files",
    }
    for key, hits in clean.items():
        if hits is None:
            print(
                f"{labels.get(key, key):<24} NOT SCANNED (pass --repos-root / --home)"
            )
            continue
        print(f"{labels.get(key, key):<24} {len(hits) if hits else 'none'}")
        for hit in hits[:10]:
            print(f"    {hit['file']}:{hit['line']}  {hit['text']}")
    print()
    if pruned:
        for entry in pruned:
            print(f"pruned by policy: {entry['file']} — {entry['text']}")
        print()
    if total:
        print(f"{total} reference(s) found — do NOT delete the path yet.")
        return 1
    if notes:
        for note in notes:
            print(f"NOT SCANNED: {note['file']} — {note['text']}")
        print()
        print("this is not a clean audit (exit 6).")
        return 6
    partial = [key for key, hits in clean.items() if hits is None]
    if partial:
        print(
            "no references found in what was scanned, but "
            + ", ".join(partial)
            + " was/were NOT scanned — this is not a clean audit (exit 6)."
        )
        return 6
    print(
        "no references found — the path is safe to remove (from this host's perspective)."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
