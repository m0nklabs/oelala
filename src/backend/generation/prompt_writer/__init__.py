"""Vendored MiniMax H3 Prompt Writer core for Oelala.

Source: ComfyUI-MiniMaxH3-Prompt-Writer v0.5.2 (Writer core), commit f0013f3,
MIT licensed. See LICENSE and docs/PROMPT_WRITER_PROVENANCE.md. No runtime
dependency on the upstream checkout or hosted app exists.
"""

from .errors import AssemblyError, ModelError, PromptWriterError
from .guides import GUIDES, MODE_GUIDES, guide_for_mode, load_guide
from .system_prompts import resolve_system_prompt, system_prompt_for_mode

__all__ = [
    "AssemblyError",
    "GUIDES",
    "MODE_GUIDES",
    "ModelError",
    "PromptWriterError",
    "guide_for_mode",
    "load_guide",
    "resolve_system_prompt",
    "system_prompt_for_mode",
]
