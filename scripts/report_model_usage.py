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
import re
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


def _iter_weight_files(root: Path):
    """Yield ``(path, size, is_symlink, target)`` for every weight file under ``root``.

    Symlinked weights are reported but **counted as zero bytes**: in this repo several model
    entries point at another mount, so following them would claim disk that deleting the link
    would never free. Getting that wrong turns a reclaim estimate into fiction.
    """
    if not root.is_dir():
        return
    for path in sorted(root.rglob("*")):
        if not path.is_file() or path.suffix.lower() not in WEIGHT_SUFFIXES:
            continue
        if path.is_symlink():
            target = path.resolve()
            size = target.stat().st_size if target.exists() else 0
            yield path, size, True, str(target)
        else:
            yield path, path.stat().st_size, False, None


#: A quoted string, which is how a workflow or adapter normally names a file. Quoting is what
#: makes a filename with a space ("wan 2.2.safetensors") recoverable at all.
_QUOTED = re.compile(r"""[\"']([^\"'\n]{1,200})[\"']""")


def _tokens_in(path: Path) -> set[str]:
    """Weight filenames named in one file (textual scan, any file type).

    Two passes, because one is not enough: quoted strings first (they preserve spaces in a
    filename), then bare whitespace tokens (unquoted names). Splitting on whitespace alone
    turned ``"wan 2.2.safetensors"`` into ``2.2.safetensors`` — the real file then matched
    nothing and landed in "referenced nowhere", which is the dangerous direction: it inflates
    the prune list.
    """
    found: set[str] = set()
    try:
        text = path.read_text(errors="ignore")
    except OSError:
        return found

    for match in _QUOTED.finditer(text):
        candidate = match.group(1).strip()
        if Path(candidate).suffix.lower() in WEIGHT_SUFFIXES:
            found.add(Path(candidate).name)

    for token in text.replace('"', " ").replace("'", " ").replace("/", " ").replace("\\", " ").split():
        name = token.strip(",;:[]{}()")
        if Path(name).suffix.lower() in WEIGHT_SUFFIXES:
            found.add(Path(name).name)
    return found


def _warn_missing(root: Path, label: str) -> None:
    """An explicitly requested root that does not exist would silently under-count."""
    if not Path(root).exists():
        print(
            f"warning: {label} {root} does not exist — references from it are not counted, "
            "so more weights will look unreferenced than really are",
            file=sys.stderr,
        )


def collect_references(root: Path, patterns=("*.json",)) -> set[str]:
    """Weight filenames mentioned anywhere under ``root``.

    Scanning workflows alone is not enough and the difference is not academic: a 12 GB
    diffusion model referenced only by an adapter's Python code looked unreferenced until
    the code root was scanned too. Callers therefore pass every root that can name a model
    — workflows, backend source, and the registry documents.
    """
    referenced: set[str] = set()
    if not root.is_dir():
        return referenced
    for pattern in patterns:
        for path in sorted(root.rglob(pattern)):
            referenced |= _tokens_in(path)
    return referenced


def classify(model_roots, by_workflow: set[str], by_code: set[str]) -> dict:
    """Split every weight into by-workflow / by-code / neither, plus a symlink bucket.

    ``bytes`` counts only files that physically live under the scanned roots; symlinked
    weights are listed with their target and count as zero, because deleting a link frees
    nothing.
    """
    buckets = {"workflow": [], "code": [], "none": [], "symlink": []}
    for root in model_roots:
        for path, size, is_link, target in _iter_weight_files(Path(root)):
            entry = {"path": str(path), "size": size}
            if is_link:
                buckets["symlink"].append({**entry, "target": target})
                continue
            if path.name in by_workflow:
                buckets["workflow"].append(entry)
            elif path.name in by_code:
                buckets["code"].append(entry)
            else:
                buckets["none"].append(entry)
    sizes = {k: sum(e["size"] for e in v) for k, v in buckets.items()}
    sizes["symlink"] = 0
    return {
        "by_workflow": buckets["workflow"],
        "by_code": buckets["code"],
        "unreferenced": buckets["none"],
        "symlinked": buckets["symlink"],
        "bytes": sizes,
        "total_bytes": sizes["workflow"] + sizes["code"] + sizes["none"],
    }


def _gb(num: int) -> str:
    return f"{num / 1024 ** 3:.1f} GB"


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--models-root", action="append", default=None,
                        help="model root to scan; repeatable (default: the ComfyUI models directory)")
    parser.add_argument("--workflows-root", default=None,
                        help="workflow JSON root (default: the checkout's workflows directory)")
    parser.add_argument("--code-root", default=None,
                        help="source root also scanned for model names (default: src/backend)")
    parser.add_argument("--registry", action="append", default=None,
                        help="extra file or directory that names models (repeatable; "
                             "defaults to docs/, which holds the catalog and LoRA registry)")
    parser.add_argument("--top", type=int, default=15, help="how many unreferenced files to list")
    parser.add_argument("--json", action="store_true", help="machine-readable output")
    args = parser.parse_args(argv)

    if args.models_root:
        model_roots = [Path(p) for p in args.models_root]
    else:
        sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src" / "backend"))
        import project_paths as paths  # noqa: PLC0415 - only needed for the default roots

        model_roots = [paths.comfyui_dir() / "models"]
    workflows_root = Path(args.workflows_root) if args.workflows_root else None
    if workflows_root is None:
        sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src" / "backend"))
        import project_paths as paths  # noqa: PLC0415

        workflows_root = paths.workflows_dir()

    checkout = Path(__file__).resolve().parent.parent
    code_root = Path(args.code_root) if args.code_root else checkout / "src" / "backend"
    registry_roots = [Path(r) for r in (args.registry or [checkout / "docs"])]

    if args.workflows_root:
        _warn_missing(workflows_root, "--workflows-root")
    if args.code_root:
        _warn_missing(code_root, "--code-root")
    for registry in registry_roots if args.registry else []:
        _warn_missing(registry, "--registry")
    if args.models_root:
        for root in model_roots:
            _warn_missing(root, "--models-root")

    by_workflow = collect_references(workflows_root, ("*.json",))
    by_code = collect_references(code_root, ("*.py",))
    for registry in registry_roots:
        if registry.is_dir():
            by_code |= collect_references(registry, ("*.yaml", "*.yml", "*.md"))
        elif registry.is_file():
            by_code |= _tokens_in(registry)
    report = classify(model_roots, by_workflow, by_code)

    if args.json:
        print(json.dumps(report, indent=2))
        return 0

    print(f"workflows scanned : {workflows_root}")
    print(f"code scanned      : {code_root}")
    print(f"registries        : {', '.join(str(r) for r in registry_roots)}")
    print(f"model roots       : {', '.join(str(r) for r in model_roots)}")
    print(f"total weight size : {_gb(report['total_bytes'])}")
    print(f"  referenced by a workflow : {_gb(report['bytes']['workflow'])} "
          f"({len(report['by_workflow'])} files)")
    print(f"  referenced only by code  : {_gb(report['bytes']['code'])} "
          f"({len(report['by_code'])} files)")
    print(f"  referenced nowhere       : {_gb(report['bytes']['none'])} "
          f"({len(report['unreferenced'])} files)")
    if report["symlinked"]:
        outside = sum(e["size"] for e in report["symlinked"])
        print(f"  symlinked elsewhere      : {len(report['symlinked'])} entries, "
              f"{_gb(outside)} that lives on another mount (deleting the link frees nothing)")
    if report["unreferenced"]:
        print(f"\nlargest unreferenced (review, do not delete blindly) — top {args.top}:")
        for entry in sorted(report["unreferenced"], key=lambda e: -e["size"])[: args.top]:
            print(f"  {_gb(entry['size']):>10}  {entry['path']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
