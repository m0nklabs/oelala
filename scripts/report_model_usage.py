#!/usr/bin/env python3
"""Report which model weights any workflow still references.

Disk reclaim has one real lever in this repo: model weights. ``ComfyUI/models`` is tens of
gigabytes and nobody has ever checked which files a workflow still loads, so every proposal to
delete something is a guess. This script replaces the guess with a list.

It is deliberately read-only and path-agnostic: roots come from ``--models-root`` /
``--workflows-root`` or from ``project_paths``, never from a literal, so it runs against a
staging copy as happily as against production.

    scripts/report_model_usage.py                    # human-readable summary
    scripts/report_model_usage.py --json             # machine-readable
    scripts/report_model_usage.py --top 40           # longest unreferenced list

A file counts as *referenced* when its basename appears anywhere in a workflow JSON. That is a
deliberate over-approximation: a workflow may name a file it no longer uses, and a dynamic
filename (built from a variable at runtime) is invisible here. Treat "unreferenced" as
"candidate for review", never as "safe to delete".
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

WEIGHT_SUFFIXES = {
    ".safetensors",
    ".ckpt",
    ".pt",
    ".pth",
    ".bin",
    ".gguf",
    ".onnx",
    ".sft",
}


def _describe_weight(path: Path):
    """``(path, size, is_symlink, target, dev, ino, nlink)`` for one weight, or ``None``.

    is_symlink() runs first: is_file() follows the link, so a weight-suffixed symlink whose target
    is gone would be dropped entirely instead of being reported as a broken link. Regular files
    carry their filesystem identity and link count so hard-linked paths are not counted twice as
    reclaimable data.
    """
    try:
        is_link = path.is_symlink()
    except OSError:
        return None
    if is_link:
        try:
            target = path.resolve()
        except (OSError, RuntimeError) as exc:
            # Python <=3.12 raises RuntimeError for a symlink loop, newer versions ELOOP; one
            # malformed link must not abort the report, but silently dropping it would hide it.
            print(
                f"warning: cannot resolve symlink {path} ({exc.__class__.__name__}); "
                "entry omitted",
                file=sys.stderr,
            )
            return None
        try:
            size = target.stat().st_size if target.exists() else 0
        except OSError:
            return None
        return path, size, True, str(target), 0, 0, 0
    try:
        if not path.is_file():
            return None
        st = path.stat()
        return path, st.st_size, False, None, st.st_dev, st.st_ino, st.st_nlink
    except OSError:
        # Removed, renamed or unreadable between the walk and the stat: skip it rather than abort
        # the whole report on a live tree that is being pruned while we read it.
        return None


def _warn_walk_error(error: OSError) -> None:
    """An unreadable directory is an unaudited hole: warn, never skip it in silence.

    A missing reference makes a weight look unreferenced and an unsummed directory understates
    sizes — both point towards deleting the wrong thing.
    """
    print(
        f"warning: cannot traverse {getattr(error, 'filename', '?')} "
        f"({error.__class__.__name__}); files there are NOT counted, so more weights may look "
        "unreferenced and size reports may be understated",
        file=sys.stderr,
    )


def _tree_size(root: Path) -> int:
    """Total size of the files under ``root``, summing through symlinked directories once."""
    total = 0
    seen: set[str] = set()
    for dirpath, _dirnames, filenames in os.walk(
        root, followlinks=True, onerror=_warn_walk_error
    ):
        real = str(Path(dirpath).resolve())
        if real in seen:
            # A symlink cycle comes back to a directory already summed: stop descending here
            # rather than relying on the `seen` check at the next level.
            _dirnames[:] = []
            continue
        seen.add(real)
        for name in filenames:
            try:
                path = Path(dirpath) / name
                if path.is_symlink() and not path.exists():
                    continue
                total += path.stat().st_size
            except OSError:
                continue
    return total


def _iter_weight_files(root: Path):
    """Yield ``(path, size, is_symlink, target, dev, ino, nlink)`` for every weight under root.

    Symlinked weights are reported but **counted as zero bytes**: in this repo several model
    entries point at another mount, so following them would claim disk that deleting the link
    would never free. Getting that wrong turns a reclaim estimate into fiction.
    """
    # A linked directory root is a symlink entry, not a tree of regular files: os.walk follows
    # the top link and would count its target as reclaimable, although deleting the link frees
    # nothing. Report it through the symlink bucket before walking.
    # Symlink roots are handled before the existence checks: a dangling weight symlink as the
    # root used to disappear because both is_file() and is_dir() return False for it.
    if root.is_symlink():
        if root.is_dir():
            target = root.resolve()
            yield root, _tree_size(target), True, str(target), 0, 0, 0
            return
        described = _describe_weight(root)
        if described is not None:
            yield described
        return
    # A single weight file is a legitimate root: `--models-root some/model.safetensors` otherwise
    # produced "0 bytes total", which reads as "nothing to prune" rather than "I scanned nothing".
    if root.is_file():
        described = _describe_weight(root)
        if described is not None:
            yield described
        return
    if not root.is_dir():
        return
    # os.walk instead of rglob: rglob lists a symlinked *directory* but never enters it, so a model
    # tree assembled from links to other mounts (which is exactly how this deployment stores the
    # 36.9 GB) came out as zero files and read as "nothing here". Such a directory is yielded as a
    # symlink entry with size 0, so the report says what it did not traverse.
    for dirpath, dirnames, filenames in os.walk(
        root, followlinks=False, onerror=_warn_walk_error
    ):
        current = Path(dirpath)
        for name in list(dirnames):
            candidate = current / name
            if candidate.is_symlink():
                target = candidate.resolve()
                # Report what is behind the link so the disk math stays honest, without counting
                # it in the total: deleting the link frees none of it.
                size = _tree_size(target)
                yield candidate, size, True, str(target), 0, 0, 0
                dirnames.remove(name)
        for name in sorted(filenames):
            path = current / name
            if path.suffix.lower() not in WEIGHT_SUFFIXES:
                continue
            described = _describe_weight(path)
            if described is not None:
                yield described


def _decoded_json_strings(text: str) -> list[str]:
    """Every string key and value in a JSON document, decoded (``\\u6a21\\u578b`` -> ``模型``)."""
    try:
        loaded = json.loads(text)
    except (ValueError, RecursionError):
        return []
    strings: list[str] = []
    stack = [loaded]
    while stack:
        value = stack.pop()
        if isinstance(value, str):
            strings.append(value)
        elif isinstance(value, dict):
            stack.extend(value.keys())
            stack.extend(value.values())
        elif isinstance(value, list):
            stack.extend(value)
    return strings


def _read_text(path: Path) -> str:
    """The file's text plus decoded JSON strings, or "" when unreadable — with a warning.

    A JSON-escaped filename (``\\u6a21\\u578b.safetensors``) is the same reference as the literal
    one; searching only the raw bytes put the weight on the unreferenced list. Returning ""
    silently would under-count references and push weights towards the prune list, which is the
    dangerous direction.
    """
    try:
        text = path.read_text(errors="ignore")
    except OSError as exc:
        print(
            f"warning: cannot read {path} ({exc.__class__.__name__}); references in it are NOT "
            "counted, so more weights will look unreferenced than really are",
            file=sys.stderr,
        )
        return ""
    if path.suffix.lower() != ".json":
        return text
    strings = _decoded_json_strings(text)
    if not strings:
        return text
    return "\n".join([text, *strings])


def _warn_missing(root: Path, label: str) -> None:
    """A root that does not exist silently under-counts, which pushes weights onto the
    prune list. That is true for a default root as much as for an explicitly passed one."""
    if not Path(root).exists():
        print(
            f"warning: {label} {root} does not exist — references from it are not counted, "
            "so more weights will look unreferenced than really are",
            file=sys.stderr,
        )


def iter_texts(root: Path, patterns) -> list[Path]:
    """Every file of the given patterns under ``root``.

    A *file* is accepted as a root too, the same way ``--registry`` takes one: passing a single
    workflow JSON used to yield an empty reference set with no warning, which pushes every weight
    towards the prune list.
    """
    root = Path(root)
    if root.is_file():
        return [root]
    if not root.is_dir():
        return []
    found: set[Path] = set()
    seen: set[str] = set()
    for dirpath, dirnames, filenames in os.walk(
        root, followlinks=True, onerror=_warn_walk_error
    ):
        directory = Path(dirpath)
        try:
            resolved = str(directory.resolve())
        except (OSError, RuntimeError):
            dirnames[:] = []
            continue
        if resolved in seen:
            # A symlinked directory cycle comes back to a directory already visited: stop
            # descending here instead of relying on the next-level check.
            dirnames[:] = []
            continue
        seen.add(resolved)
        for name in filenames:
            path = directory / name
            if any(path.match(pattern) for pattern in patterns):
                found.add(path)
    return sorted(found)


def collect_references(root: Path, patterns=("*.json",), candidates=None) -> set[str]:
    """Which known weight filenames appear anywhere under ``root``.

    The match is a plain substring search of each *known filename* against the file text, not
    a regex over quote-delimited tokens. That inversion is deliberate: tokenising paired quotes
    breaks on a stray apostrophe (``"a person's hat"`` before a filename on a minified JSON
    line), and the broken result puts a live weight on the prune list. Substring matching has no
    such failure mode for names with spaces, apostrophes or unicode.

    ``candidates`` defaults to None, meaning "tokenise instead" — used only when the caller has
    no file inventory yet.
    """
    referenced: set[str] = set()
    for path in iter_texts(root, patterns):
        text = _read_text(path)
        if candidates is None:
            referenced |= _tokens_in(text)
        elif text:
            referenced |= {name for name in candidates if name in text}
    return referenced


def _tokens_in(text: str) -> set[str]:
    """Fallback tokenisation when no candidate list is available.

    Only used by the tests and by a caller without an inventory; the real code path uses the
    substring match above, which cannot mis-pair quotes.
    """
    found: set[str] = set()
    for token in (
        text.replace('"', " ")
        .replace("'", " ")
        .replace("/", " ")
        .replace("\\", " ")
        .split()
    ):
        name = token.strip(",;:[]{}()")
        if Path(name).suffix.lower() in WEIGHT_SUFFIXES:
            found.add(Path(name).name)
    return found


def _weight_inventory(model_roots) -> list[tuple[Path, int, bool, str | None, int, int, int]]:
    """One consistent snapshot of the weight files under the roots, deduplicated by path.

    `--models-root` is repeatable and the roots may overlap (a parent and one of its children), so
    the same file would be counted twice and the total would be fiction. The snapshot is used for
    BOTH the reference searches and the classification: collecting candidates from one walk and
    classifying with a second walk left a weight added in between unreferenced although a workflow
    already named it.
    """
    seen: set[str] = set()
    inventory: list[tuple[Path, int, bool, str | None]] = []
    for root in model_roots:
        for path, size, is_link, target, dev, ino, nlink in _iter_weight_files(Path(root)):
            key = str(path.resolve()) if not is_link else str(path)
            if key in seen:
                continue
            seen.add(key)
            inventory.append((path, size, is_link, target, dev, ino, nlink))
    return inventory


def classify(model_roots, by_workflow: set[str], by_code: set[str], inventory=None) -> dict:
    """Split every weight into by-workflow / by-code / neither, plus a symlink bucket.

    ``bytes`` counts physical data once per filesystem inode (device + inode number):
    hard-linked paths are all listed and reference-checked by basename, but deleting one link
    frees no data while another remains. ``bytes["none"]`` is therefore the reclaimable part
    (an all-unreferenced inode whose every link is inside the scanned inventory), and each
    unreferenced entry carries ``reclaimable`` accordingly. Symlinked weights are listed with
    their target and count as zero, because deleting a link frees nothing. ``total_bytes`` is
    the unique physical size of regular weights under the scanned roots.

    ``inventory``, when supplied, is the already-captured snapshot from ``_weight_inventory``
    so classification cannot see a different tree than the searches did.
    """
    buckets = {"workflow": [], "code": [], "none": [], "symlink": []}
    entries = inventory if inventory is not None else _weight_inventory(model_roots)
    # A referenced symlink alias names the weight its target provides. Propagate the reference
    # to the resolved target's basename before classifying regular weights, otherwise the target
    # is reported unreferenced and "reclaimable" while deleting it breaks the referenced alias.
    workflow_refs = set(by_workflow)
    code_refs = set(by_code)
    for path, _size, is_link, target, _dev, _ino, _nlink in entries:
        if not is_link or not target:
            continue
        target_name = Path(target).name
        if path.name in workflow_refs:
            workflow_refs.add(target_name)
        elif path.name in code_refs:
            code_refs.add(target_name)
    buckets_for: list[str | None] = []
    placed: list[dict | None] = []
    inode_groups: dict[tuple[int, int], list[int]] = {}
    inode_sizes: dict[tuple[int, int], int] = {}
    inode_links: dict[tuple[int, int], int] = {}
    for index, entry_fields in enumerate(entries):
        path, size, is_link, target, dev, ino, nlink = entry_fields
        if is_link:
            buckets["symlink"].append(
                {"path": str(path), "size": size, "target": target}
            )
            buckets_for.append(None)
            placed.append(None)
            continue
        entry = {"path": str(path), "size": size, "reclaimable": 0}
        if path.name in workflow_refs:
            bucket = "workflow"
        elif path.name in code_refs:
            bucket = "code"
        else:
            bucket = "none"
        buckets[bucket].append(entry)
        buckets_for.append(bucket)
        placed.append(entry)
        key = (dev, ino)
        inode_groups.setdefault(key, []).append(index)
        inode_sizes[key] = size
        inode_links[key] = nlink

    sizes = {"workflow": 0, "code": 0, "none": 0, "symlink": 0}
    total_bytes = 0
    for key, indices in inode_groups.items():
        names = {buckets_for[i] for i in indices}
        size = inode_sizes[key]
        total_bytes += size
        if "workflow" in names:
            sizes["workflow"] += size
        elif "code" in names:
            sizes["code"] += size
        elif inode_links[key] <= len(indices):
            # Every link to this inode is an unreferenced entry inside the scanned inventory:
            # deleting all of them frees the inode's data once. More links than seen entries
            # means a copy outside the scanned roots survives, so removing the scanned paths
            # reclaims nothing.
            sizes["none"] += size
            first = placed[indices[0]]
            first["reclaimable"] = size
    return {
        "by_workflow": buckets["workflow"],
        "by_code": buckets["code"],
        "unreferenced": buckets["none"],
        "symlinked": buckets["symlink"],
        "bytes": sizes,
        "total_bytes": total_bytes,
    }


def _paths_module():
    """The path seam, or a readable failure explaining how to avoid needing it.

    The default roots resolve through `src/backend/project_paths.py`; a machine that runs this
    script with a bare interpreter may not have it importable, and a bare ImportError from a deep
    traceback is a poor way to learn that `--models-root` exists.
    """
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src" / "backend"))
    try:
        import project_paths  # noqa: PLC0415
    except ImportError as exc:  # pragma: no cover - depends on the interpreter
        raise SystemExit(
            "the default roots need src/backend/project_paths.py on sys.path; "
            f"pass --models-root/--workflows-root explicitly ({exc})"
        ) from exc
    return project_paths


def _gb(num: int) -> str:
    return f"{num / 1024**3:.1f} GB"


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--models-root",
        action="append",
        default=None,
        help="model root to scan; repeatable (default: the ComfyUI models directory)",
    )
    parser.add_argument(
        "--workflows-root",
        default=None,
        help="workflow JSON root (default: the checkout's workflows directory)",
    )
    parser.add_argument(
        "--code-root",
        default=None,
        help="source root also scanned for model names (default: src/backend)",
    )
    parser.add_argument(
        "--registry",
        action="append",
        default=None,
        help="extra file or directory that names models (repeatable; "
        "defaults to docs/, which holds the catalog and LoRA registry)",
    )
    parser.add_argument(
        "--top", type=int, default=15, help="how many unreferenced files to list"
    )
    parser.add_argument("--json", action="store_true", help="machine-readable output")
    args = parser.parse_args(argv)

    if args.models_root:
        model_roots = [Path(p) for p in args.models_root]
    else:
        model_roots = [_paths_module().comfyui_dir() / "models"]
    workflows_root = Path(args.workflows_root) if args.workflows_root else None
    if workflows_root is None:
        workflows_root = _paths_module().workflows_dir()

    checkout = Path(__file__).resolve().parent.parent
    code_root = Path(args.code_root) if args.code_root else checkout / "src" / "backend"
    registry_roots = [Path(r) for r in (args.registry or [checkout / "docs"])]

    # Applies to defaults too: a missing root empties the reference set and pushes every
    # weight towards "referenced nowhere", which is the dangerous direction either way.
    _warn_missing(
        workflows_root,
        "--workflows-root" if args.workflows_root else "default workflows root",
    )
    _warn_missing(code_root, "--code-root" if args.code_root else "default code root")
    for registry in registry_roots:
        _warn_missing(
            registry, "--registry" if args.registry else "default registry root"
        )
    for root in model_roots:
        _warn_missing(
            root, "--models-root" if args.models_root else "default models root"
        )

    # One inventory snapshot serves both the candidate names and the final classification, so a
    # weight appearing mid-run can never be classified without having been searched.
    inventory = _weight_inventory(model_roots)
    candidates = {path.name for path, _size, _link, _target, _dev, _ino, _nlink in inventory}
    by_workflow = collect_references(workflows_root, ("*.json",), candidates)
    by_code = collect_references(code_root, ("*.py",), candidates)
    for registry in registry_roots:
        if registry.is_dir():
            by_code |= collect_references(
                registry, ("*.yaml", "*.yml", "*.md", "*.json"), candidates
            )
        elif registry.is_file():
            text = _read_text(registry)
            by_code |= {name for name in candidates if name in text}
    report = classify(model_roots, by_workflow, by_code, inventory=inventory)

    if args.json:
        print(json.dumps(report, indent=2))
        return 0

    print(f"workflows scanned : {workflows_root}")
    print(f"code scanned      : {code_root}")
    print(f"registries        : {', '.join(str(r) for r in registry_roots)}")
    print(f"model roots       : {', '.join(str(r) for r in model_roots)}")
    print(f"total weight size : {_gb(report['total_bytes'])}")
    print(
        f"  referenced by a workflow : {_gb(report['bytes']['workflow'])} "
        f"({len(report['by_workflow'])} files)"
    )
    print(
        f"  referenced only by code  : {_gb(report['bytes']['code'])} "
        f"({len(report['by_code'])} files)"
    )
    print(
        f"  referenced nowhere       : {_gb(report['bytes']['none'])} "
        f"({len(report['unreferenced'])} files)"
    )
    if report["symlinked"]:
        outside = sum(e["size"] for e in report["symlinked"])
        print(
            f"  symlinked entries        : {len(report['symlinked'])} entries, "
            f"{_gb(outside)} behind the links (counted as 0 bytes; deleting a link frees nothing)"
        )
    if report["unreferenced"]:
        print(
            f"\nlargest unreferenced (review, do not delete blindly) — top {args.top}:"
        )
        for entry in sorted(
            report["unreferenced"], key=lambda e: (-e.get("reclaimable", e["size"]), -e["size"])
        )[: args.top]:
            reclaimable = entry.get("reclaimable", entry["size"])
            note = (
                f"  (file {_gb(entry['size'])}, reclaimable {_gb(reclaimable)})"
                if reclaimable != entry["size"]
                else ""
            )
            print(f"  {_gb(reclaimable):>10}  {entry['path']}{note}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
