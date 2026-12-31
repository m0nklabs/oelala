"""Public contract for Oelala's H3 Prompt Writer modes.

The mode ids in this module are the v2 API contract. Internally each maps to the
vendored upstream Writer mode (T2VA, Reference, H3Image, ...).
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Any

from ..h3_config import get_h3_config
from .assembly import ASPECT_RATIOS
from .errors import AssemblyError
from .references import canonical_reference_tags
from .text_normalization import normalize_unicode_text


DEFAULT_DURATION_S = 5
MAX_DURATION_S = 15
DEFAULT_ASPECT_RATIO = "16:9"
ASPECT_RATIO_ORDER = ("16:9", "9:16", "1:1", "4:3", "3:4", "21:9", "3:2", "2:3")
KIND_FOLDER = {"image": "images", "video": "videos", "audio": "audio"}
FOLDER_KIND = {value: key for key, value in KIND_FOLDER.items()}
FIRST_FRAME_ROLES = {
    "first",
    "first frame",
    "first_frame",
    "opening frame",
    "opening_frame",
}
MAX_CHUNK_INSTRUCTION_CHARS = 8_000
MAX_CHUNK_PROMPT_CHARS = 32_000
MAX_REFERENCE_ROLE_CHARS = 200
MAX_REFERENCE_NAME_CHARS = 255
_MISSING_MEDIA_TAG = re.compile(r"<Missing (?:Picture|Video|Audio) [1-9]\d*>")
LAST_FRAME_ROLES = {
    "last",
    "last frame",
    "last_frame",
    "closing frame",
    "closing_frame",
}


@dataclass(frozen=True)
class ModeSpec:
    id: str
    label: str
    family: str
    upstream_mode: str | None
    requires_images: int
    max_images: int
    max_videos: int
    max_audios: int
    max_total: int
    supports_duration: bool
    supports_aspect: bool
    image_task: str | None = None


MODE_SPECS: tuple[ModeSpec, ...] = (
    ModeSpec(
        "h3_video_t2va",
        "H3 Video · Text to Video + Audio",
        "h3_video",
        "T2VA",
        0,
        0,
        0,
        0,
        0,
        True,
        True,
    ),
    ModeSpec(
        "h3_video_i2va",
        "H3 Video · Opening image (I2VA)",
        "h3_video",
        "I2VA",
        1,
        1,
        0,
        0,
        1,
        True,
        True,
    ),
    ModeSpec(
        "h3_video_fl2va",
        "H3 Video · First and last frame (FL2VA)",
        "h3_video",
        "FL2VA",
        2,
        2,
        0,
        0,
        2,
        True,
        True,
    ),
    ModeSpec(
        "h3_video_l2va",
        "H3 Video · Closing image (L2VA)",
        "h3_video",
        "L2VA",
        1,
        1,
        0,
        0,
        1,
        True,
        True,
    ),
    ModeSpec(
        "h3_video_reference",
        "H3 Video · Reference (images, video, audio)",
        "h3_video",
        "Reference",
        0,
        9,
        3,
        3,
        12,
        True,
        True,
    ),
    ModeSpec(
        "h3_image",
        "H3 Image · Text to image",
        "h3_image",
        "H3Image",
        0,
        4,
        0,
        0,
        4,
        False,
        False,
        image_task="describe",
    ),
    ModeSpec(
        "h3_image_edit",
        "H3 Image · Edit a photo",
        "h3_image",
        "H3Image",
        1,
        4,
        0,
        0,
        4,
        False,
        False,
        image_task="edit",
    ),
    ModeSpec(
        "sequence",
        "Sequence · Timed clip prompts",
        "sequence",
        None,
        0,
        9,
        3,
        3,
        12,
        True,
        True,
    ),
    ModeSpec(
        "music3",
        "Music 3 · Structured Caption",
        "music3",
        "Music3",
        0,
        0,
        0,
        0,
        0,
        False,
        False,
    ),
    ModeSpec(
        "music3_lyrics",
        "Music 3 · Lyrics",
        "music3",
        None,
        0,
        0,
        0,
        0,
        0,
        False,
        False,
    ),
)

MODES: dict[str, ModeSpec] = {spec.id: spec for spec in MODE_SPECS}


def mode_descriptor(spec: ModeSpec) -> dict[str, Any]:
    return {
        "id": spec.id,
        "label": spec.label,
        "family": spec.family,
        "requires_images": spec.requires_images,
        "max_images": spec.max_images,
        "max_videos": spec.max_videos,
        "max_audios": spec.max_audios,
        "max_total": spec.max_total,
        "supports_duration": spec.supports_duration,
        "supports_aspect": spec.supports_aspect,
    }


def modes_payload(models: list[dict[str, str]], default_model: str) -> dict[str, Any]:
    ratios = [ratio for ratio in ASPECT_RATIO_ORDER if ratio in ASPECT_RATIOS]
    ratios.extend(sorted(ASPECT_RATIOS - set(ratios)))
    return {
        "modes": [mode_descriptor(spec) for spec in MODE_SPECS],
        "aspect_ratios": ratios,
        "default_duration_s": DEFAULT_DURATION_S,
        "max_duration_s": MAX_DURATION_S,
        "models": models,
        "default_model": default_model,
    }


def _invalid(message: str, field: str | None = None) -> AssemblyError:
    return AssemblyError(
        "INVALID_REQUEST", message, {"field": field} if field else None
    )


def parse_user_media_url(url: Any, kind: str) -> tuple[str, str]:
    """Split a stable ``/user/media/<plural>/<filename>`` URL for one kind."""
    if not isinstance(url, str) or not url.strip():
        raise _invalid(
            "A valid /user/media reference URL is required.", "references.url"
        )
    expected_folder = KIND_FOLDER.get(kind)
    if expected_folder is None:
        raise _invalid(
            "Reference kind must be image, video, or audio.", "references.kind"
        )
    prefix = "/user/media/"
    if not url.startswith(prefix):
        raise _invalid("Reference URL must start with /user/media/.", "references.url")
    remainder = url[len(prefix) :]
    parts = remainder.split("/", 1)
    if len(parts) != 2:
        raise _invalid(
            "Reference URL is missing its media type or filename.", "references.url"
        )
    folder, filename = parts
    if folder != expected_folder:
        raise _invalid(
            f"A {kind} reference must use /user/media/{expected_folder}/.",
            "references.url",
        )
    filename = filename.split("?", 1)[0].split("#", 1)[0]
    if (
        not filename
        or filename in {".", ".."}
        or "/" in filename
        or "\\" in filename
        or any(ord(character) < 32 for character in filename)
    ):
        raise _invalid("Reference filename is invalid.", "references.url")
    return expected_folder, filename


def _validate_sequence_chunk(item: Any) -> int:
    if isinstance(item, (int, float)) and not isinstance(item, bool):
        duration: Any = item
        instruction = ""
        prompt = ""
    elif isinstance(item, dict):
        duration = item.get("duration")
        if duration is None:
            duration = item.get("duration_s")
        instruction = item.get("instruction", item.get("direction"))
        if instruction is None:
            instruction = ""
        prompt = item.get("prompt")
        if prompt is None:
            prompt = ""
    else:
        raise _invalid("Chunks must be durations or chunk objects.", "chunks")
    if not _valid_chunk_duration(duration):
        raise _invalid(
            "Chunk duration must be a whole number between 1 and 15 seconds.",
            "chunks",
        )
    if not isinstance(instruction, str) or not isinstance(prompt, str):
        raise _invalid("Chunk instructions and prompts must be text.", "chunks")
    if len(instruction) > MAX_CHUNK_INSTRUCTION_CHARS:
        raise _invalid("Chunk instructions cannot exceed 8,000 characters.", "chunks")
    if len(prompt) > MAX_CHUNK_PROMPT_CHARS:
        raise _invalid("Chunk prompts cannot exceed 32,000 characters.", "chunks")
    return int(duration)


def _valid_chunk_duration(duration: Any) -> bool:
    """Validate a 1-15 whole-second duration without widening huge ints to float."""
    if isinstance(duration, bool):
        return False
    if isinstance(duration, int):
        return 1 <= duration <= 15
    if isinstance(duration, float):
        return math.isfinite(duration) and duration.is_integer() and 1 <= duration <= 15
    return False


def _reject_missing_media_tag(text: str, label: str) -> None:
    if not isinstance(text, str) or not text:
        return
    missing_media = _MISSING_MEDIA_TAG.search(text)
    if missing_media:
        raise _invalid(
            f"{missing_media.group(0)} refers to removed or unavailable media. "
            f"Replace or remove this tag in the {label}.",
            "references",
        )


def _validate_reference_tags_in_request(
    mode: str,
    normalized_references: list[dict[str, Any]],
    texts: list[tuple[str, str]],
) -> None:
    if mode not in {"h3_video_reference", "h3_image", "h3_image_edit"}:
        return
    counts = {"image": 0, "video": 0, "audio": 0}
    for item in normalized_references:
        counts[item["kind"]] += 1
    available = {
        f"<{tag} {number}>"
        for kind, tag in (("image", "Picture"), ("video", "Video"), ("audio", "Audio"))
        for number in range(1, counts[kind] + 1)
    }
    for text, label in texts:
        if not isinstance(text, str) or not text:
            continue
        _reject_missing_media_tag(text, label)
        if mode == "h3_video_reference" and label == "Current prompt":
            continue
        missing = sorted(canonical_reference_tags(text) - available)
        if missing:
            raise _invalid(
                f"{missing[0]} doesn't exist. Add the reference or remove the tag "
                f"from the {label}.",
                "references",
            )


def _validate_duration(value: Any, spec: ModeSpec) -> float | None:
    if value is None:
        return float(DEFAULT_DURATION_S) if spec.supports_duration else None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise _invalid("duration_s must be a number between 1 and 15.", "duration_s")
    if isinstance(value, int):
        if not 1 <= value <= MAX_DURATION_S:
            raise _invalid(
                f"duration_s must be between 1 and {MAX_DURATION_S} seconds.",
                "duration_s",
            )
    elif not math.isfinite(value) or not 1 <= value <= MAX_DURATION_S:
        raise _invalid(
            f"duration_s must be between 1 and {MAX_DURATION_S} seconds.", "duration_s"
        )
    return float(value)


def _validate_aspect(value: Any) -> str | None:
    if value is None or value == "":
        return None
    if not isinstance(value, str) or value not in ASPECT_RATIOS:
        raise _invalid("The selected aspect ratio is not supported.", "aspect_ratio")
    return value


def validate_writer_request(data: dict[str, Any]) -> dict[str, Any]:
    """Validate the v2 generate body and return a normalized request dict."""
    mode = data.get("mode")
    spec = MODES.get(mode) if isinstance(mode, str) else None
    if spec is None:
        raise _invalid("Unknown prompt-writer mode.", "mode")

    brief = data.get("brief")
    if not isinstance(brief, str):
        raise _invalid("brief is required.", "brief")
    brief = normalize_unicode_text(brief).strip()
    if mode != "music3" and len(brief) > 20_000:
        raise _invalid("brief cannot exceed 20,000 characters.", "brief")
    refine_instruction = data.get("refine_instruction")
    if refine_instruction is not None and not isinstance(refine_instruction, str):
        raise _invalid("refine_instruction must be text or null.", "refine_instruction")
    refine_instruction = (
        normalize_unicode_text(refine_instruction).strip()
        if isinstance(refine_instruction, str)
        else ""
    )
    base_prompt = data.get("base_prompt")
    if base_prompt is not None and not isinstance(base_prompt, str):
        raise _invalid("base_prompt must be text or null.", "base_prompt")
    base_prompt = (
        normalize_unicode_text(base_prompt).strip()
        if isinstance(base_prompt, str)
        else ""
    )

    if not brief:
        lyrics_mode = mode == "music3_lyrics"
        raw_references = data.get("references")
        has_image_reference = isinstance(raw_references, list) and any(
            isinstance(item, dict) and item.get("kind") == "image"
            for item in raw_references
        )
        image_refine = mode in {"h3_image", "h3_image_edit"} and bool(
            refine_instruction and base_prompt
        )
        image_describe = mode == "h3_image" and has_image_reference
        if not (
            (lyrics_mode and (base_prompt or refine_instruction or data.get("lyrics")))
            or image_refine
            or image_describe
        ):
            raise _invalid("brief is required.", "brief")
    if refine_instruction and not base_prompt and mode != "music3_lyrics":
        raise _invalid(
            "base_prompt is required when refine_instruction is given.", "base_prompt"
        )
    if base_prompt and not refine_instruction and mode != "music3_lyrics":
        raise _invalid(
            "base_prompt cannot be supplied without refine_instruction.",
            "base_prompt",
        )
    if len(refine_instruction) > 2_000:
        raise _invalid(
            "refine_instruction cannot exceed 2,000 characters.", "refine_instruction"
        )
    if len(base_prompt) > 20_000:
        raise _invalid("base_prompt cannot exceed 20,000 characters.", "base_prompt")

    duration = _validate_duration(data.get("duration_s"), spec)
    aspect = _validate_aspect(data.get("aspect_ratio"))
    if spec.supports_aspect and aspect is None:
        aspect = DEFAULT_ASPECT_RATIO

    references = data.get("references") or []
    if not isinstance(references, list):
        raise _invalid("references must be a list.", "references")
    normalized_references: list[dict[str, Any]] = []
    counts = {"image": 0, "video": 0, "audio": 0}
    for index, item in enumerate(references):
        if not isinstance(item, dict):
            raise _invalid("Every reference must be an object.", "references")
        kind = item.get("kind")
        if kind not in KIND_FOLDER:
            raise _invalid(
                f"references[{index}].kind must be image, video, or audio.",
                "references.kind",
            )
        raw_url = item.get("url")
        url = normalize_unicode_text(raw_url) if isinstance(raw_url, str) else raw_url
        folder, filename = parse_user_media_url(url, kind)
        role = item.get("role")
        name = item.get("name")
        if role is not None and not isinstance(role, str):
            raise _invalid(
                f"references[{index}].role must be text or null.", "references.role"
            )
        if name is not None and not isinstance(name, str):
            raise _invalid(
                f"references[{index}].name must be text or null.", "references.name"
            )
        role = normalize_unicode_text(role) if isinstance(role, str) else role
        name = normalize_unicode_text(name) if isinstance(name, str) else name
        if isinstance(role, str) and len(role.strip()) > MAX_REFERENCE_ROLE_CHARS:
            raise _invalid(
                f"references[{index}].role cannot exceed "
                f"{MAX_REFERENCE_ROLE_CHARS} characters.",
                "references.role",
            )
        if isinstance(name, str) and len(name.strip()) > MAX_REFERENCE_NAME_CHARS:
            raise _invalid(
                f"references[{index}].name cannot exceed "
                f"{MAX_REFERENCE_NAME_CHARS} characters.",
                "references.name",
            )
        counts[kind] += 1
        normalized_references.append(
            {
                "kind": kind,
                "url": url,
                "folder": folder,
                "filename": filename,
                "role": role.strip()
                if isinstance(role, str) and role.strip()
                else None,
                "name": name.strip()
                if isinstance(name, str) and name.strip()
                else None,
            }
        )

    if counts["image"] > spec.max_images:
        raise _invalid(
            f"{spec.label} accepts at most {spec.max_images} image reference(s).",
            "references",
        )
    if counts["video"] > spec.max_videos:
        raise _invalid(
            f"{spec.label} accepts at most {spec.max_videos} video reference(s).",
            "references",
        )
    if counts["audio"] > spec.max_audios:
        raise _invalid(
            f"{spec.label} accepts at most {spec.max_audios} audio reference(s).",
            "references",
        )
    if len(normalized_references) > spec.max_total:
        raise _invalid(
            f"{spec.label} accepts at most {spec.max_total} reference(s) in total.",
            "references",
        )
    if mode == "h3_video_reference" and not normalized_references:
        raise _invalid(
            f"{spec.label} requires at least one image, video or audio reference.",
            "references",
        )
    text_only_image_revision = (
        mode == "h3_image_edit"
        and bool(refine_instruction and base_prompt)
        and not normalized_references
    )
    if counts["image"] < spec.requires_images and not text_only_image_revision:
        raise _invalid(
            f"{spec.label} requires {spec.requires_images} image reference(s).",
            "references",
        )
    if text_only_image_revision:
        _reject_missing_media_tag(base_prompt, "Current prompt")
        _reject_missing_media_tag(refine_instruction, "Revision instruction")
    else:
        tag_texts = [
            (brief, "Creative brief"),
            (refine_instruction, "Revision instruction"),
        ]
        if mode == "h3_video_reference":
            tag_texts.append((base_prompt, "Current prompt"))
        elif mode in {"h3_image", "h3_image_edit"}:
            tag_texts.append((base_prompt, "Current prompt"))
        _validate_reference_tags_in_request(mode, normalized_references, tag_texts)

    extra: dict[str, Any] = {}
    lyrics = data.get("lyrics")
    if lyrics is not None and not isinstance(lyrics, str):
        raise _invalid("lyrics must be text or null.", "lyrics")
    if isinstance(lyrics, str):
        lyrics = normalize_unicode_text(lyrics)
    extra["lyrics"] = lyrics
    chunks = data.get("chunks")
    if chunks is not None:
        if not isinstance(chunks, list) or not chunks:
            raise _invalid("chunks must be a non-empty list.", "chunks")
        normalized_chunks: list[Any] = []
        for item in chunks:
            if not isinstance(item, dict):
                normalized_chunks.append(item)
                continue
            normalized_item = dict(item)
            for key in ("instruction", "prompt", "direction"):
                if isinstance(normalized_item.get(key), str):
                    normalized_item[key] = normalize_unicode_text(normalized_item[key])
            normalized_chunks.append(normalized_item)
        extra["chunks"] = normalized_chunks
    sequence_instructions = data.get("sequence_instructions")
    if sequence_instructions is not None and not isinstance(sequence_instructions, str):
        raise _invalid(
            "sequence_instructions must be text or null.", "sequence_instructions"
        )
    if isinstance(sequence_instructions, str):
        sequence_instructions = normalize_unicode_text(sequence_instructions)
        if not sequence_instructions.strip():
            sequence_instructions = None
    extra["sequence_instructions"] = sequence_instructions
    output_format = data.get("output_format")
    if output_format is not None and output_format not in {"official", "compact"}:
        raise _invalid("output_format must be official or compact.", "output_format")
    if output_format == "compact" and mode != "sequence":
        raise _invalid(
            "Compact output format is only available for Sequence requests.",
            "output_format",
        )
    extra["output_format"] = output_format
    use_music_brief = data.get("use_music_brief")
    if use_music_brief is not None and not isinstance(use_music_brief, bool):
        raise _invalid("use_music_brief must be a boolean.", "use_music_brief")
    extra["use_music_brief"] = use_music_brief
    if mode == "music3":
        if len(brief) > 2000:
            raise _invalid("Music brief cannot exceed 2,000 characters.", "brief")
        if isinstance(lyrics, str) and len(lyrics.strip()) > 4000:
            raise _invalid("Lyrics cannot exceed 4,000 characters.", "lyrics")
    if mode == "sequence":
        cfg = get_h3_config()
        if sequence_instructions is not None and len(sequence_instructions) > 32_000:
            raise _invalid(
                "Sequence instructions cannot exceed 32,000 characters.",
                "sequence_instructions",
            )
        if refine_instruction and chunks and len(chunks) > 1:
            raise _invalid(
                "Refine is available only for a single-chunk sequence.",
                "chunks",
            )
        first_frames = 0
        last_frames = 0
        for item in normalized_references:
            role = (item.get("role") or "").strip().lower()
            if role in FIRST_FRAME_ROLES:
                if item["kind"] != "image":
                    raise _invalid(
                        "First and last frames must be image references.",
                        "references.role",
                    )
                first_frames += 1
            elif role in LAST_FRAME_ROLES:
                if item["kind"] != "image":
                    raise _invalid(
                        "First and last frames must be image references.",
                        "references.role",
                    )
                last_frames += 1
        if first_frames > 1:
            raise _invalid("Only one opening frame can be assigned.", "references.role")
        if last_frames > 1:
            raise _invalid("Only one closing frame can be assigned.", "references.role")
        if chunks and len(chunks) > cfg.max_scenes:
            raise _invalid(
                f"A sequence accepts at most {cfg.max_scenes} chunks.", "chunks"
            )
        total_duration = 0
        for item in chunks or []:
            total_duration += _validate_sequence_chunk(item)
        if not chunks:
            total_duration = _validate_sequence_chunk(duration)
        if not refine_instruction:
            for item in chunks or []:
                if not isinstance(item, dict):
                    continue
                prompt = item.get("prompt", "") or ""
                if isinstance(prompt, str) and prompt.strip():
                    raise _invalid(
                        "Chunk prompts cannot be supplied when generating a Sequence; "
                        "remove them or use refine_instruction with base_prompt.",
                        "chunks",
                    )
        max_total = cfg.max_scenes * cfg.max_scene_seconds
        if total_duration > max_total:
            raise _invalid(
                f"Sequence total duration cannot exceed {max_total:g} seconds.",
                "chunks",
            )
    if mode == "music3_lyrics":
        current_lyrics = (lyrics or "").strip() or base_prompt
        effective_brief = brief if use_music_brief is not False else ""
        if len(current_lyrics) > 4000:
            raise _invalid("Lyrics cannot exceed 4,000 characters.", "lyrics")
        if len(effective_brief) > 2000:
            raise _invalid("Music brief cannot exceed 2,000 characters.", "brief")
        if current_lyrics and not refine_instruction:
            raise _invalid(
                "Describe how the existing Lyrics should change.",
                "refine_instruction",
            )
        if not current_lyrics and not refine_instruction and not effective_brief:
            raise _invalid(
                "Add an instruction or include the Music Brief to create Lyrics.",
                "brief",
            )

    model = data.get("model")
    if model is not None and not isinstance(model, str):
        raise _invalid("model must be text or null.", "model")
    if isinstance(model, str):
        model = normalize_unicode_text(model)
    model = model.strip() if isinstance(model, str) and model.strip() else None

    return {
        "mode": mode,
        "brief": brief,
        "duration_s": duration,
        "aspect_ratio": aspect,
        "references": normalized_references,
        "model": model,
        "refine_instruction": refine_instruction,
        "base_prompt": base_prompt,
        **extra,
    }
