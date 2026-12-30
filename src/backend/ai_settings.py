"""Shared AI model defaults and settings-file helpers.

Guardian is Oelala's single LLM gateway. Prompt writing (H3 Writer) and vision
analysis have their own configurable model ids; ``llm_model`` stays for the
non-H3 prompt enhancement tools. Environment variables remain supported:
``H3_PROMPT_MODEL`` and ``VISION_MODEL`` provide the defaults when no admin
override is saved.
"""

from __future__ import annotations

import json
import logging
import os
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

# Verified live on 2026-12-30: Qwen 4 35B A3B Abliterated via the Basalt engine
# accepts the H3 Writer guides and image_url content. The non-abliterated
# @basalt route is text-only in Guardian (vision_not_configured).
DEFAULT_H3_PROMPT_MODEL_ID = "ai-kvm2-local/qwen/qwen4-35b-a3b-abliterated@basalt"
DEFAULT_VISION_MODEL_ID = "ai-kvm2-local/qwen/qwen4-35b-a3b-abliterated@basalt"
DEFAULT_LLM_MODEL_ID = ""

MODEL_SETTING_KEYS = ("llm_model", "h3_prompt_model", "vision_model")


def env_llm_model() -> str:
    return os.getenv("GUARDIAN_MODEL") or DEFAULT_LLM_MODEL_ID


def env_h3_prompt_model() -> str:
    return os.getenv("H3_PROMPT_MODEL") or DEFAULT_H3_PROMPT_MODEL_ID


def env_vision_model() -> str:
    return os.getenv("VISION_MODEL") or DEFAULT_VISION_MODEL_ID


def model_defaults() -> dict[str, str]:
    return {
        "llm_model": env_llm_model(),
        "h3_prompt_model": env_h3_prompt_model(),
        "vision_model": env_vision_model(),
    }


def read_saved_settings(path: Path) -> dict[str, Any]:
    """Load the admin-editable JSON file, migrating the legacy ollama_model key."""
    if not path.exists():
        return {}
    try:
        with open(path, "r", encoding="utf-8") as handle:
            saved = json.load(handle)
    except Exception as error:  # noqa: BLE001 - corrupt settings fall back to defaults
        logger.warning(f"Failed to load AI settings: {error}")
        return {}
    if not isinstance(saved, dict):
        return {}
    saved = dict(saved)
    legacy = saved.pop("ollama_model", None)
    if legacy and not saved.get("llm_model"):
        saved["llm_model"] = legacy
    return saved


def merged_settings(path: Path, *, prompt_system_default: str) -> dict[str, Any]:
    """Defaults overlaid with saved admin overrides; model ids never stay empty."""
    settings: dict[str, Any] = {
        "prompt_system": prompt_system_default,
        **model_defaults(),
    }
    saved = read_saved_settings(path)
    for key, value in saved.items():
        if key in MODEL_SETTING_KEYS and (
            not isinstance(value, str) or not value.strip()
        ):
            continue
        settings[key] = value
    return settings


def write_settings(path: Path, settings: dict[str, Any]) -> bool:
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as handle:
            json.dump(settings, handle, indent=2)
        return True
    except Exception as error:  # noqa: BLE001 - settings save failures are logged
        logger.error(f"Failed to save AI settings: {error}")
        return False
