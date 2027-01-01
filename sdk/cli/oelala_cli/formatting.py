"""Human-readable table and summary formatting for Oelala CLI results."""

from __future__ import annotations

import json
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence


def dumps_json(payload: Any) -> str:
    """Render a payload as readable JSON (used for every ``--json`` output)."""
    return json.dumps(payload, indent=2, ensure_ascii=False)


def _cell(value: Any) -> str:
    text = "-" if value is None or value == "" else str(value)
    return " ".join(text.split())


def render_table(headers: Sequence[str], rows: Iterable[Sequence[Any]]) -> str:
    """Render a plain-text table with two-space column gaps."""
    prepared = [[_cell(value) for value in row] for row in rows]
    widths = [len(header) for header in headers]
    for row in prepared:
        for index, value in enumerate(row):
            widths[index] = max(widths[index], len(value))

    def line(values: Sequence[str]) -> str:
        return "  ".join(
            value.ljust(widths[index]) for index, value in enumerate(values)
        ).rstrip()

    lines = [
        line([str(header) for header in headers]),
        line(["-" * width for width in widths]),
    ]
    lines.extend(line(row) for row in prepared)
    return "\n".join(lines)


def _adapters_list(payload: Mapping[str, Any]) -> Optional[List[Mapping[str, Any]]]:
    adapters = payload.get("adapters")
    if not isinstance(adapters, list):
        return None
    return [item for item in adapters if isinstance(item, Mapping)]


def _joined(value: Any) -> str:
    if isinstance(value, (list, tuple)):
        return ",".join(str(item) for item in value) or "-"
    if value is None or value == "":
        return "-"
    return str(value)


def _adapter_rows(adapters: Sequence[Mapping[str, Any]]) -> List[List[Any]]:
    return [
        [
            adapter.get("name", "-"),
            _joined(adapter.get("supported_ops")),
            adapter.get("output_type", "-"),
            adapter.get("compute", "-"),
            adapter.get("model_family", "-"),
        ]
        for adapter in adapters
    ]


def render_adapters(payload: Mapping[str, Any]) -> str:
    """Render the ``/v2/adapters`` shape (also used for the catalog fallback)."""
    adapters = _adapters_list(payload)
    if adapters is None:
        return dumps_json(payload)
    count = payload.get("count", len(adapters))
    title = f"{count} adapter" + ("" if count == 1 else "s")
    if not adapters:
        return f"{title}\n\nNo adapters returned."
    table = render_table(
        ["NAME", "OPS", "OUTPUT", "COMPUTE", "FAMILY"],
        _adapter_rows(adapters),
    )
    return f"{title}\n\n{table}"


def render_estimate(payload: Mapping[str, Any]) -> str:
    """Render the ``/v2/estimate`` shape as a field/value table."""
    if "credits_required" not in payload:
        return dumps_json(payload)
    constraints = payload.get("constraints")
    if isinstance(constraints, (dict, list)):
        constraints_text = json.dumps(
            constraints,
            ensure_ascii=False,
            sort_keys=True,
        )
    else:
        constraints_text = _cell(constraints)
    rows = [
        ["adapter", payload.get("adapter", "-")],
        ["credits_required", payload.get("credits_required", "-")],
        ["constraints", constraints_text],
    ]
    return render_table(["FIELD", "VALUE"], rows)


def _counts_text(counts: Mapping[str, Any]) -> str:
    preferred = ("adapters", "loras", "inventory")
    keys = [key for key in preferred if key in counts]
    keys.extend(sorted(key for key in counts if key not in preferred))
    return ", ".join(f"{key}={counts[key]}" for key in keys) or "-"


def _lora_rows(loras: Sequence[Mapping[str, Any]]) -> List[List[Any]]:
    rows: List[List[Any]] = []
    for lora in loras:
        name = lora.get("display_name") or lora.get("filename") or lora.get("path")
        strength = lora.get("recommended_strength")
        strength_text = (
            "-"
            if strength is None
            else (f"{strength:g}" if isinstance(strength, (int, float)) else str(strength))
        )
        triggers = lora.get("trigger_words")
        if isinstance(triggers, list):
            shown = ", ".join(str(item) for item in triggers[:3])
            if len(triggers) > 3:
                shown += f" (+{len(triggers) - 3})"
            trigger_text = shown or "-"
        else:
            trigger_text = _cell(triggers)
        nsfw = lora.get("nsfw")
        nsfw_text = "yes" if nsfw is True else ("no" if nsfw is False else "unknown")
        rows.append(
            [
                name,
                lora.get("base_model", "-"),
                _joined(lora.get("modes")),
                strength_text,
                nsfw_text,
                trigger_text,
            ]
        )
    return rows


def _inventory_rows(entries: Sequence[Mapping[str, Any]]) -> List[List[Any]]:
    return [
        [
            entry.get("filename", "-"),
            entry.get("family", "-"),
            entry.get("role", "-"),
            entry.get("quantization", "-"),
            entry.get("size_gb", "-"),
        ]
        for entry in entries
    ]


def _render_catalog_section(
    payload: Mapping[str, Any],
    role: str,
) -> str:
    if role == "loras":
        loras = payload.get("loras")
        lora_items = (
            [item for item in loras if isinstance(item, Mapping)]
            if isinstance(loras, list)
            else []
        )
        if not lora_items:
            return "No LoRAs returned."
        return render_table(
            ["NAME", "FAMILY", "MODES", "STRENGTH", "NSFW", "TRIGGERS"],
            _lora_rows(lora_items),
        )
    if role == "inventory":
        inventory = payload.get("inventory")
        entries = inventory.get("entries") if isinstance(inventory, Mapping) else None
        entry_items = (
            [item for item in entries if isinstance(item, Mapping)]
            if isinstance(entries, list)
            else []
        )
        if not entry_items:
            return "No inventory entries returned."
        return render_table(
            ["FILENAME", "FAMILY", "ROLE", "QUANTIZATION", "SIZE_GB"],
            _inventory_rows(entry_items),
        )
    adapters = _adapters_list(payload) or []
    if not adapters:
        return "No adapters returned."
    return render_table(
        ["NAME", "OPS", "OUTPUT", "COMPUTE", "FAMILY"],
        _adapter_rows(adapters),
    )


def render_catalog(payload: Mapping[str, Any]) -> str:
    """Render the ``/v2/catalog`` shape, or delegate to the adapters fallback."""
    adapters = _adapters_list(payload)
    counts = payload.get("counts")
    if adapters is None or not isinstance(counts, Mapping):
        if adapters is not None:
            return render_adapters(payload)
        return dumps_json(payload)

    lines: List[str] = []
    schema = payload.get("schema_version")
    if schema is not None:
        lines.append(f"schema_version: {schema}")
    lines.append(f"counts: {_counts_text(counts)}")
    filters = payload.get("filters")
    role = "all"
    if isinstance(filters, Mapping):
        active = [
            f"{key}={value}"
            for key, value in filters.items()
            if value not in (None, "")
        ]
        if active:
            lines.append("filters: " + ", ".join(active))
        role_value = filters.get("role")
        if isinstance(role_value, str) and role_value:
            role = role_value
    lines.append("")
    lines.append(_render_catalog_section(payload, role))
    return "\n".join(lines)


_HTTP_METHODS = {
    "get",
    "put",
    "post",
    "delete",
    "options",
    "head",
    "patch",
    "trace",
}


def _path_group(path: str) -> str:
    segments = [segment for segment in path.split("/") if segment]
    if not segments:
        return "/"
    if segments[0] == "api" and len(segments) > 1 and segments[1].startswith("v"):
        return "/" + "/".join(segments[:2])
    return "/" + segments[0]


def summarize_openapi(payload: Mapping[str, Any]) -> Dict[str, Any]:
    """Build a compact summary of an OpenAPI document (never the full spec)."""
    info = payload.get("info")
    info_mapping = info if isinstance(info, Mapping) else {}
    paths = payload.get("paths")
    path_mapping = paths if isinstance(paths, Mapping) else {}
    operation_count = 0
    prefixes: Dict[str, int] = {}
    for path, methods in path_mapping.items():
        if not isinstance(path, str):
            continue
        group = _path_group(path)
        prefixes[group] = prefixes.get(group, 0) + 1
        if isinstance(methods, Mapping):
            operation_count += sum(
                1 for method in methods if str(method).lower() in _HTTP_METHODS
            )
    return {
        "title": info_mapping.get("title"),
        "version": info_mapping.get("version"),
        "path_count": len(path_mapping),
        "operation_count": operation_count,
        "prefixes": dict(sorted(prefixes.items())),
    }


def render_openapi_summary(summary: Mapping[str, Any]) -> str:
    """Render the compact OpenAPI summary built by :func:`summarize_openapi`."""
    lines = [
        f"title: {_cell(summary.get('title'))}",
        f"version: {_cell(summary.get('version'))}",
        f"paths: {summary.get('path_count', 0)}",
        f"operations: {summary.get('operation_count', 0)}",
        "",
    ]
    prefixes = summary.get("prefixes")
    if isinstance(prefixes, Mapping) and prefixes:
        lines.append(
            render_table(
                ["PREFIX", "PATHS"],
                [[prefix, count] for prefix, count in prefixes.items()],
            )
        )
    return "\n".join(lines)
