"""Prompt-model catalogue helpers for Guardian model lists."""

from __future__ import annotations

import os
import re
from typing import Iterable


LOCAL_PREFIX_ENV = "GUARDIAN_LOCAL_MODEL_PREFIX"
_EXCLUDED_MARKERS = (
    "embed",
    "-loop",
    "viescore",
    "guard",
    "speech",
    "whisper",
    "transcribe",
    "tts",
)
_PROMPT_MARKERS = ("qwen4", "qwen3", "gemma", "mistral", "nemotron", "llama")


def _local_prefixes(default_model: str) -> tuple[str, ...]:
    """Host prefixes accepted for local routes: configured and/or the default's."""
    prefixes = []
    configured = os.getenv(LOCAL_PREFIX_ENV, "").strip()
    if configured:
        if not configured.endswith("/"):
            configured += "/"
        prefixes.append(configured)
    if isinstance(default_model, str) and "/" in default_model:
        prefixes.append(default_model.split("/", 1)[0] + "/")
    return tuple(dict.fromkeys(prefixes))


def model_label(model_id: str) -> str:
    """Turn a Guardian route id into a short human label."""
    tail = model_id.rsplit("/", 1)[-1]
    engine = ""
    if "@" in tail:
        tail, engine = tail.split("@", 1)
    pretty = re.sub(r"[-_]+", " ", tail).strip()
    pretty = re.sub(
        r"\b(\d+)b\b", lambda m: f"{m.group(1)}B", pretty, flags=re.IGNORECASE
    )
    pretty = re.sub(r"\ba3b\b", "A3B", pretty, flags=re.IGNORECASE)
    words = []
    for word in pretty.split():
        upper = word.upper()
        if upper in {"qwen4", "qwen3", "qwen3.5", "gguf", "vl", "vl2"}:
            words.append(
                {
                    "QWEN4": "Qwen4",
                    "QWEN3": "Qwen3",
                    "QWEN3.5": "Qwen3.5",
                    "VL2": "VL2",
                }.get(upper, upper)
            )
        else:
            words.append(word[:1].upper() + word[1:])
    label = " ".join(words) or model_id
    if engine:
        label += f" @ {engine[:1].upper() + engine[1:].lower()}"
    return label


def _is_prompt_candidate(model_id: str, local_prefixes: tuple[str, ...]) -> bool:
    low = model_id.lower()
    if any(marker in low for marker in _EXCLUDED_MARKERS):
        return False
    if local_prefixes and not model_id.startswith(local_prefixes):
        return False
    return any(marker in low for marker in _PROMPT_MARKERS)


def select_writer_models(
    available_ids: Iterable[str] | None, default_model: str
) -> list[dict[str, str]]:
    """Return the prompt-model choices: verified local routes plus the configured default."""
    models: list[dict[str, str]] = []
    seen: set[str] = set()
    local_prefixes = _local_prefixes(default_model)
    if default_model:
        models.append(
            {"id": default_model, "label": model_label(default_model) + " (default)"}
        )
        seen.add(default_model)
    for model_id in available_ids or ():
        if not isinstance(model_id, str) or model_id in seen:
            continue
        if not _is_prompt_candidate(model_id, local_prefixes):
            continue
        models.append({"id": model_id, "label": model_label(model_id)})
        seen.add(model_id)
    return models


def select_vision_models(
    available_ids: Iterable[str] | None, default_model: str
) -> list[dict[str, str]]:
    """Return vision-capable choices; local multimodal routes are preferred."""
    models: list[dict[str, str]] = []
    seen: set[str] = set()
    local_prefixes = _local_prefixes(default_model)
    if default_model:
        models.append(
            {"id": default_model, "label": model_label(default_model) + " (default)"}
        )
        seen.add(default_model)
    for model_id in available_ids or ():
        if not isinstance(model_id, str) or model_id in seen:
            continue
        low = model_id.lower()
        if local_prefixes and not model_id.startswith(local_prefixes):
            continue
        if any(marker in low for marker in _EXCLUDED_MARKERS):
            continue
        if not any(marker in low for marker in ("qwen4", "qwen3.5", "gemma", "vl")):
            continue
        if "llama-3.2" in low:
            continue
        models.append({"id": model_id, "label": model_label(model_id)})
        seen.add(model_id)
    return models


def select_llm_models(
    available_ids: Iterable[str] | None, default_model: str
) -> list[dict[str, str]]:
    """Return Guardian text-model choices, excluding non-chat routes by marker."""
    models: list[dict[str, str]] = []
    seen: set[str] = set()
    if default_model:
        models.append(
            {"id": default_model, "label": model_label(default_model) + " (default)"}
        )
        seen.add(default_model)
    for model_id in available_ids or ():
        if not isinstance(model_id, str) or model_id in seen:
            continue
        low = model_id.lower()
        if any(marker in low for marker in _EXCLUDED_MARKERS):
            continue
        models.append({"id": model_id, "label": model_label(model_id)})
        seen.add(model_id)
    return models
