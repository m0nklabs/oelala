"""Context-budget helpers carried over from the H3 Prompt Writer.

Oelala reaches prompt models through Guardian, which owns GGUF loading and context
profiles. Only the provider-independent estimates remain: they are useful for
recording request sizes and deciding whether a multimodal reference block fits.
"""

from __future__ import annotations

import math
from typing import Any


CONTEXT_PROFILES = {
    "low": 8_192,
    "standard": 16_384,
    "extended": 24_576,
    "large": 32_768,
    "maximum": 49_152,
}
CONTEXT_PROFILE_ALIASES = {
    "8k": "low",
    "16k": "standard",
    "24k": "extended",
    "32k": "large",
    "48k": "maximum",
}
CONTEXT_SAFETY_TOKENS = 512
ESTIMATED_VISUAL_TOKENS = 280
CHAT_TEMPLATE_OVERHEAD_TOKENS = 384
MINIMUM_OUTPUT_TOKENS = 1_536
MUSIC_OUTPUT_TOKENS = 1_536
STANDARD_OUTPUT_TOKENS = 2_048
THINKING_OUTPUT_TOKENS = 6_144


def estimate_text_tokens(text: str) -> int:
    """Conservative fallback used when an exact tokenizer is unavailable."""
    encoded = text.encode("utf-8")
    return math.ceil(max(len(text) / 3.0, len(encoded) / 3.0))


def assembled_text(assembled: dict[str, Any]) -> str:
    return "\n\n".join(
        str(message.get("content") or "")
        for message in assembled.get("messages", [])
        if isinstance(message.get("content"), str)
    )


def estimate_visual_tokens(
    assembled: dict[str, Any],
) -> tuple[int, list[dict[str, Any]], bool]:
    visual_inputs = [
        item
        for item in assembled.get("media_inputs", [])
        if item.get("type") in {"image", "video"}
    ]
    details = [
        {
            "asset_id": item.get("asset_id"),
            "type": item.get("type"),
            "tokens": ESTIMATED_VISUAL_TOKENS,
        }
        for item in visual_inputs
    ]
    return len(visual_inputs) * ESTIMATED_VISUAL_TOKENS, details, bool(visual_inputs)


def non_thinking_output_tokens(assembled: dict[str, Any]) -> int:
    mode = assembled.get("input", {}).get("mode")
    return MUSIC_OUTPUT_TOKENS if mode == "Music3" else STANDARD_OUTPUT_TOKENS
