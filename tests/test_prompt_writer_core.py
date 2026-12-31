"""Core tests for the vendored H3 Prompt Writer (adapted from upstream tests)."""

from __future__ import annotations

import asyncio
import base64
import io
import json
import sys
from pathlib import Path

import pytest
from PIL import Image

BACKEND = Path(__file__).parent.parent / "src" / "backend"
if str(BACKEND) not in sys.path:
    sys.path.insert(0, str(BACKEND))

from generation.prompt_writer import pipeline  # noqa: E402
from generation.prompt_writer.assembly import (  # noqa: E402
    AssemblyError,
    _final_contract,
    _media_line,
    assemble_lyrics_request,
    assemble_refinement,
    assemble_request,
)
from generation.prompt_writer.catalog import (  # noqa: E402
    select_llm_models,
    select_vision_models,
    select_writer_models,
)
from generation.prompt_writer.errors import PromptWriterError  # noqa: E402
from generation.prompt_writer.context import (  # noqa: E402
    estimate_text_tokens,
    non_thinking_output_tokens,
)
from generation.prompt_writer.guides import (  # noqa: E402
    GUIDES,
    GUIDES_DIR,
    guide_catalog,
    load_guide,
    reference_base_excerpt,
)
from generation.prompt_writer.modes import (  # noqa: E402
    MODE_SPECS,
    modes_payload,
    validate_writer_request,
)
from generation.prompt_writer.pipeline import (  # noqa: E402
    WriterDependencies,
    generate_sequence,
    generate_single,
    guardian_messages,
    prepare_reference_assets,
)
from generation.prompt_writer.prompt_audit import audit_prompt  # noqa: E402
from generation.prompt_writer.sequence import (  # noqa: E402
    assemble_chunk,
    timeline,
    validate_sequence,
)
from generation.prompt_writer.sequence_repair import (  # noqa: E402
    media_contract,
    preserve_content,
)
from generation.prompt_writer.system_prompts import (  # noqa: E402
    IMAGE_SYSTEM_WRAPPER,
    MAX_SYSTEM_PROMPT_CHARS,
    MUSIC3_LYRICS_SYSTEM_WRAPPER,
    MUSIC3_SYSTEM_WRAPPER,
    REFERENCE_SYSTEM_WRAPPER,
    SYSTEM_WRAPPER,
    SystemPromptError,
    resolve_system_prompt,
    system_prompt_for_mode,
)


def _png_bytes(color=(255, 0, 0), size=(32, 32)) -> bytes:
    buffer = io.BytesIO()
    Image.new("RGB", size, color).save(buffer, format="PNG")
    return buffer.getvalue()


def _jpeg_bytes(color=(0, 128, 255), size=(64, 36)) -> bytes:
    buffer = io.BytesIO()
    Image.new("RGB", size, color).save(buffer, format="JPEG")
    return buffer.getvalue()


def _manifest(*assets):
    return {"assets": list(assets), "valid": True}


def _picture(asset_id="p", reference="<Picture 1>"):
    return {
        "id": asset_id,
        "type": "image",
        "filename": f"{asset_id}.png",
        "reference": reference,
        "content_url": f"/user/media/images/{asset_id}.png",
        "frames": [],
        "prepared_width": 640,
        "prepared_height": 480,
    }


def _video(asset_id="v", reference="<Video 1>"):
    return {
        "id": asset_id,
        "type": "video",
        "filename": f"{asset_id}.mp4",
        "reference": reference,
        "content_url": f"/user/media/videos/{asset_id}.mp4",
        "frames": [{"timestamp": 0.0, "url": "/x"}, {"timestamp": 1.5, "url": "/x"}],
        "contact_sheet_width": 1152,
        "contact_sheet_height": 488,
    }


def _audio(asset_id="a", reference="<Audio 1>"):
    return {
        "id": asset_id,
        "type": "audio",
        "filename": f"{asset_id}.wav",
        "reference": reference,
        "content_url": f"/user/media/audio/{asset_id}.wav",
        "frames": [],
    }


# ── Guides and system prompts ────────────────────────────────────────────────


def test_guides_match_the_pinned_source_hashes():
    catalog = {entry["id"]: entry for entry in guide_catalog()}
    assert set(catalog) == {"base", "reference"}
    assert catalog["base"]["content_sha256"] == GUIDES["base"].source_sha256
    assert catalog["reference"]["content_sha256"] == GUIDES["reference"].source_sha256
    assert (
        catalog["base"]["source_revision"] == "bfc8ed0353f5a9733be73e6b2c98ec0948195b86"
    )
    assert "integrated_multimodal_description" in load_guide("base")["content"]
    assert "subject_definitions" in load_guide("reference")["content"]


def test_vendored_guide_files_end_with_a_single_newline():
    # The normalized hash tolerates trailing blank lines, but pre-commit's
    # end-of-file-fixer rejects them; keep the vendored files hook-clean.
    for spec in GUIDES.values():
        data = (GUIDES_DIR / spec.filename).read_bytes()
        assert data.endswith(b"\n")
        assert not data.endswith(b"\n\n")


def test_reference_base_excerpt_has_the_six_shared_sections():
    excerpt = reference_base_excerpt()
    for heading in (
        "4.2 Shots and Cuts",
        "4.3 Camera Motion",
        "4.4 Speakers, Dialogue, and Singing",
        "4.5 On-Screen Text",
        "4.6 overall_soundscape",
        "4.7 non_diegetic_music",
    ):
        assert heading in excerpt


def test_system_prompt_contracts():
    assert system_prompt_for_mode("T2VA") == SYSTEM_WRAPPER
    assert system_prompt_for_mode("FL2VA") == SYSTEM_WRAPPER
    assert system_prompt_for_mode("Reference") == REFERENCE_SYSTEM_WRAPPER
    assert system_prompt_for_mode("Music3") == MUSIC3_SYSTEM_WRAPPER
    assert system_prompt_for_mode("Music3Lyrics") == MUSIC3_LYRICS_SYSTEM_WRAPPER
    assert system_prompt_for_mode("H3Image") == IMAGE_SYSTEM_WRAPPER
    assert "stable ID such as (S1)" in SYSTEM_WRAPPER
    assert "transfer only that role" in REFERENCE_SYSTEM_WRAPPER
    assert "must not contribute its performer identity" in REFERENCE_SYSTEM_WRAPPER
    assert "never invent or pad details solely" in REFERENCE_SYSTEM_WRAPPER
    assert (
        "### Global Metadata, ### Vocal Details, ### Arrangement"
        in MUSIC3_SYSTEM_WRAPPER
    )
    assert "Never quote, paraphrase, summarize, rewrite" in MUSIC3_SYSTEM_WRAPPER
    assert "Do not automatically translate, add rhyme" in MUSIC3_LYRICS_SYSTEM_WRAPPER


def test_custom_system_prompt_replaces_default_and_oversize_is_rejected():
    prompt, custom = resolve_system_prompt("Reference", "  Custom instruction.  ")
    assert (prompt, custom) == ("Custom instruction.", True)
    with pytest.raises(SystemPromptError) as raised:
        resolve_system_prompt("T2VA", "x" * (MAX_SYSTEM_PROMPT_CHARS + 1))
    assert raised.value.code == "SYSTEM_PROMPT_TOO_LONG"


def test_invalid_unicode_is_normalized_without_touching_valid_text():
    assembled = assemble_request(
        {
            "mode": "T2VA",
            "duration_seconds": 6,
            "aspect_ratio": "16:9",
            "creative_brief": "Русский 中文 العربية हिन्दी 😀 broken:\udc90",
            "system_prompt_override": "日本語 😀 invalid:\ud800",
        }
    )
    text = "\n".join(m["content"] for m in assembled["messages"])
    assert "Русский 中文 العربية हिन्दी 😀 broken:\ufffd" in text
    assert "日本語 😀 invalid:\ufffd" in text
    text.encode("utf-8")


def test_final_contracts_bound_reference_and_music_behavior():
    reference = _final_contract(
        "Reference", "Use Video 1 only for motion. Add some music."
    )
    assert "every explicitly assigned reference role as exclusive" in reference
    assert "must not create audio-reference or audio-reuse semantics" in reference
    assert "non_diegetic_music must be N/A" in reference
    base = _final_contract("I2VA", "Continue from the first frame.")
    assert "Separate facts visible in the first frame" in base
    assert "N/A for non_diegetic_music" in base


# ── Assembly ─────────────────────────────────────────────────────────────────


def test_video_request_contains_guide_and_final_contract():
    assembled = assemble_request(
        {
            "mode": "T2VA",
            "creative_brief": "A baker opens his shop before sunrise.",
            "duration_seconds": 5,
            "aspect_ratio": "16:9",
        }
    )
    assert assembled["input"]["duration_seconds"] == 5
    assert assembled["guide"]["id"] == "base"
    system_contents = [
        m["content"] for m in assembled["messages"] if m["role"] == "system"
    ]
    assert SYSTEM_WRAPPER in system_contents
    user = assembled["messages"][-1]["content"]
    assert "Final grounding check" in user
    assert "A baker opens his shop" in user
    assert "Mode: T2VA" in user


@pytest.mark.parametrize("seconds", [1, 15, 16, 20, 0, float("nan"), True])
def test_single_clip_duration_validation(seconds):
    body = {
        "mode": "T2VA",
        "aspect_ratio": "16:9",
        "creative_brief": "Wind over the grass",
        "current_prompt": "integrated_multimodal_description: [Shot 1] Grass.",
        "instruction": "At dawn.",
        "media_manifest": _manifest(),
    }
    payload = {**body, "duration_seconds": seconds}
    for operation in (assemble_request, lambda data: assemble_refinement(data, None)):
        if type(seconds) is int and seconds in (1, 15):
            assert operation(payload)["input"]["duration_seconds"] == seconds
        else:
            with pytest.raises(AssemblyError) as raised:
                operation(payload)
            assert raised.value.code == "INVALID_DURATION"


def test_reference_missing_tag_is_rejected_before_inference():
    body = {
        "mode": "Reference",
        "duration_seconds": 6,
        "aspect_ratio": "16:9",
        "creative_brief": "Use <Picture 9>.",
        "media_manifest": _manifest(_picture()),
    }
    with pytest.raises(AssemblyError) as raised:
        assemble_request(body)
    assert raised.value.code == "REFERENCE_NOT_FOUND"
    assert raised.value.details == {"reference": "<Picture 9>"}
    assert "Creative Brief" in raised.value.message


def test_audio_is_declared_context_but_never_attached():
    assets = [_picture(), _video(), _audio()]
    assembled = assemble_request(
        {
            "mode": "Reference",
            "duration_seconds": 6,
            "aspect_ratio": "16:9",
            "creative_brief": "Use <Picture 1> and <Video 1>. The sound of <Audio 1> sets the mood.",
            "media_manifest": _manifest(*assets),
        }
    )
    assert [item["asset_id"] for item in assembled["media_inputs"]] == ["p", "v"]
    user = assembled["messages"][-1]["content"]
    assert "<Audio 1>" in user
    assert "not analyzed by the local model" in user
    assert [
        asset["reference"] for asset in assembled["input"]["media_manifest"]["assets"]
    ] == [
        "<Picture 1>",
        "<Video 1>",
        "<Audio 1>",
    ]


def test_reference_analyses_and_roles_reach_the_writer_manifest():
    picture = _picture()
    picture["analysis"] = "A red cube on a wooden table."
    picture["role"] = "appearance only"
    line = _media_line(picture)
    assert "assigned role: appearance only" in line
    assert "Observed content of <Picture 1>" in line
    assert "A red cube on a wooden table." in line
    assembled = assemble_request(
        {
            "mode": "I2VA",
            "duration_seconds": 5,
            "aspect_ratio": "16:9",
            "creative_brief": "Continue from <Picture 1>.",
            "media_manifest": _manifest(picture),
        }
    )
    assert "A red cube on a wooden table." in assembled["messages"][-1]["content"]


def test_refinement_uses_cached_context_without_cached_prompt():
    assembled = assemble_refinement(
        {
            "mode": "Reference",
            "creative_brief": "Current brief",
            "current_prompt": "Manually edited prompt B",
            "instruction": "Make it slower.",
            "duration_seconds": 6,
            "aspect_ratio": "16:9",
            "media_manifest": _manifest(_picture()),
        },
        {
            "mode": "Reference",
            "duration_seconds": 12,
            "aspect_ratio": "9:16",
            "creative_brief": "Original brief",
            "prompt": "Generated prompt A",
        },
    )
    assert (
        assembled["input"]["duration_seconds"],
        assembled["input"]["aspect_ratio"],
        assembled["input"]["creative_brief"],
    ) == (12, "9:16", "Original brief")
    assert assembled["input"]["current_prompt"] == "Manually edited prompt B"
    assert assembled["media_inputs"] == []
    assert "Generated prompt A" not in str(assembled)
    content = assembled["messages"][-1]["content"]
    assert content.count("Manually edited prompt B") == 1
    assert "preserve each existing <Audio N>" in content


def test_image_generate_and_edit_rules():
    brief = 'A green sign reading "КАФЕ".'
    generated = assemble_request({"mode": "H3Image", "creative_brief": brief})
    assert brief in generated["messages"][-1]["content"]
    assert generated["media_inputs"] == []
    assert generated["system_prompt"]["content"] == IMAGE_SYSTEM_WRAPPER
    revised = assemble_refinement(
        {
            "mode": "H3Image",
            "creative_brief": brief,
            "current_prompt": "A green enamel sign.",
            "instruction": "Make it blue.",
        },
        None,
    )
    for fragment in ('"КАФЕ"', "green enamel", "Make it blue"):
        assert fragment in revised["messages"][-1]["content"]
    with pytest.raises(AssemblyError) as raised:
        assemble_request(
            {
                "mode": "H3Image",
                "image_task": "edit",
                "creative_brief": "Change the glaze.",
            }
        )
    assert raised.value.code == "IMAGE_REQUIRED"
    edited = assemble_request(
        {
            "mode": "H3Image",
            "image_task": "edit",
            "image_asset_ids": ["p"],
            "creative_brief": "Change the glaze.",
            "media_manifest": _manifest(_picture()),
        }
    )
    assert "reference-image edit" in edited["messages"][0]["content"].lower()
    assert edited["media_inputs"][0]["asset_id"] == "p"


def test_music3_caption_refine_and_lyrics_requests():
    session = {}
    caption = assemble_request(
        {
            "mode": "Music3",
            "creative_brief": "Instrumental desert blues at precisely 103 BPM; omit handclaps.",
            "lyrics": "[Verse]\nCopper light across the road",
        }
    )
    content = caption["messages"][-1]["content"]
    assert "Instrumental desert blues at precisely 103 BPM" in content
    assert "Copper light across the road" in content
    assert caption["system_prompt"]["content"] == MUSIC3_SYSTEM_WRAPPER

    custom = assemble_request(
        {
            "mode": "Music3",
            "creative_brief": "A compact acoustic quartet with dry room sound.",
            "system_prompt_override": "Return a concise custom music response.",
        }
    )
    assert [m["content"] for m in custom["messages"] if m["role"] == "system"] == [
        "Return a concise custom music response."
    ]

    refined = assemble_refinement(
        {
            "mode": "Music3",
            "creative_brief": "Airy synth soul with a low lead voice.",
            "lyrics": "[Verse]\nA silver train leaves town",
            "current_prompt": "### Global Metadata\n...",
            "instruction": "Let the bridge narrow to voice and electric piano.",
        },
        {
            "mode": "Music3",
            "creative_brief": "Old cached brief.",
            "prompt": "Old cached caption",
        },
    )
    content = refined["messages"][-1]["content"]
    assert "Airy synth soul with a low lead voice." in content
    assert (
        "Revise the current caption according to the revision instruction." in content
    )
    assert "Old cached" not in content

    created = assemble_lyrics_request(
        {
            "mode": "Music3",
            "creative_brief": "Gentle folk with a restrained final chorus.",
            "current_lyrics": "",
            "instruction": "",
            "use_music_brief": True,
        }
    )
    assert "Task: Create complete new Lyrics." in created["messages"][-1]["content"]
    rewritten = assemble_lyrics_request(
        {
            "mode": "Music3",
            "creative_brief": "This must not be sent.",
            "current_lyrics": "[Verse]\nKeep this line",
            "instruction": "Shorten the second section only.",
            "use_music_brief": False,
        }
    )
    content = rewritten["messages"][-1]["content"]
    assert "Task: Rewrite the Current Lyrics" in content
    assert "Music Brief:\nNot included." in content
    assert "This must not be sent." not in content
    with pytest.raises(AssemblyError) as raised:
        assemble_lyrics_request(
            {
                "mode": "Music3",
                "creative_brief": "Available brief.",
                "current_lyrics": "[Verse]\nExisting",
                "instruction": "",
                "use_music_brief": True,
            }
        )
    assert raised.value.code == "INSTRUCTION_REQUIRED"
    with pytest.raises(AssemblyError) as raised:
        assemble_lyrics_request(
            {
                "mode": "Music3",
                "creative_brief": "",
                "current_lyrics": "",
                "instruction": "",
                "use_music_brief": False,
            }
        )
    assert raised.value.code == "LYRICS_REQUEST_EMPTY"
    assert session == {}


# ── Prompt audit ─────────────────────────────────────────────────────────────


def _reference_prompt(word_count: int, *, include_soundscape: bool = True) -> str:
    detailed = " ".join(["visible"] * word_count)
    soundscape = "overall_soundscape:\nN/A\n\n" if include_soundscape else ""
    return (
        "subject_definitions:\n<Subject 1> comes from <Picture 1>.\n\n"
        "summary:\n[reference generation] A restrained shot.\n\n"
        "retention_analysis:\n<Subject 1>: fully_preserved.\n\n"
        f"detailed_description:\n[Shot 1] {detailed}\n\n"
        f"{soundscape}"
        "non_diegetic_music:\nN/A"
    )


def test_audit_accepts_target_length_and_warns_without_repair_below_target():
    result = audit_prompt(_reference_prompt(340))
    assert result["official_format_pass"] is True
    assert result["generation_word_target_met"] is False
    assert result["detailed_description_length_status"] == "acceptable_below_target"
    assert result["repair_required"] is False
    short = audit_prompt(_reference_prompt(270))
    assert short["detailed_description_length_status"] == "short_internal_warning"
    assert short["repair_required"] is False
    tiny = audit_prompt(_reference_prompt(249))
    assert (
        tiny["detailed_description_length_status"] == "severely_short_internal_warning"
    )
    assert "severely short detailed_description" in tiny["quality_warnings"]
    assert tiny["repair_required"] is False


def test_audit_requires_repair_for_structural_problems():
    missing = audit_prompt(_reference_prompt(360, include_soundscape=False))
    assert "overall_soundscape" in missing["missing_sections"]
    assert missing["repair_required"] is True

    bad_time = audit_prompt(
        _reference_prompt(340).replace(
            "A restrained shot.", "At 00:153, a restrained shot."
        ),
        duration_seconds=10,
    )
    assert bad_time["invalid_timestamps"] == ["00:153"]
    assert bad_time["repair_required"] is True

    out_of_range = audit_prompt(
        _reference_prompt(340).replace(
            "A restrained shot.", "At 00:12.000, a restrained shot."
        ),
        duration_seconds=10,
    )
    assert "00:12.000" in out_of_range["invalid_timestamps"]
    assert out_of_range["repair_required"] is True

    no_speaker = audit_prompt(
        _reference_prompt(340).replace("A restrained shot.", "She says <d>Hello.</d>")
    )
    assert no_speaker["missing_dialogue_source"] is True
    assert no_speaker["repair_required"] is True

    sheet = audit_prompt(
        _reference_prompt(340).replace(
            "A restrained shot.",
            "Follow the sampled frames and the gesture at the 5.507s mark.",
        )
    )
    assert sheet["internal_video_representation_terms"] == [
        "sampled frames",
        "5.507s mark",
    ]
    assert sheet["repair_required"] is True


def test_audit_ignores_timestamps_inside_dialogue_and_quoted_text():
    prompt = _reference_prompt(340).replace(
        "A restrained shot.",
        "<Subject 1> (S1) says: <d>[English] Meet me at 10:30.</d> "
        'The sign reads "10:30".',
    )
    result = audit_prompt(prompt, duration_seconds=10)
    assert result["invalid_timestamps"] == []
    assert result["repair_required"] is False
    assert result["official_format_pass"] is True


def test_audit_distinguishes_camera_direction_from_requested_structure():
    prompt = _reference_prompt(340).replace(
        "A restrained shot.", "The shot cuts to a close-up and slowly zooms in."
    )
    blocked = audit_prompt(prompt, camera_structure_allowed=False)
    assert blocked["unsupported_camera_directions"] == ["cuts to", "zooms in"]
    assert blocked["repair_required"] is False
    allowed = audit_prompt(prompt, camera_structure_allowed=True)
    assert allowed["unsupported_camera_directions"] == []


def test_refine_audit_scans_constraints_from_the_revision_instruction():
    current = _reference_prompt(120)
    revised = (
        "subject_definitions:\n<Subject 1> comes from <Picture 1>.\n\n"
        "summary:\n[reference generation] A restrained shot.\n\n"
        "retention_analysis:\n<Subject 1>: fully_preserved.\n\n"
        "detailed_description:\n"
        "[Shot 1] A subject from <Picture 1> rests in a quiet room while the camera holds steady.\n\n"
        "[Shot 2] At 00:03.000 the shot cuts to a close-up of the subject's face.\n\n"
        "overall_soundscape:\nQuiet room tone.\n\n"
        "non_diegetic_music:\nN/A"
    )
    assets = [
        {
            "id": "asset-1",
            "type": "image",
            "filename": "a.png",
            "reference": "<Picture 1>",
            "content_url": "/user/media/images/a.png",
            "frames": [],
        }
    ]
    refine_input = {
        "mode": "Reference",
        "duration_seconds": 10,
        "creative_brief": "one continuous shot of a quiet room",
        "current_prompt": current,
        "instruction": "add a cut to a close-up at 00:03.000",
        "media_manifest": {"mode": "Reference", "assets": assets, "valid": True},
    }
    audit, _policy = pipeline._audit_generated(
        revised, {"input": refine_input, "messages": []}
    )
    assert audit["explicit_constraint_violations"] == []
    assert audit["repair_required"] is False

    generation_input = dict(refine_input)
    generation_input.pop("current_prompt")
    generation_input.pop("instruction")
    generation_audit, _policy = pipeline._audit_generated(
        revised, {"input": generation_input, "messages": []}
    )
    assert generation_audit["explicit_constraint_violations"] == [
        "the user explicitly requested one continuous shot without cuts"
    ]
    assert generation_audit["repair_required"] is True


# ── Modes, limits and catalogue ──────────────────────────────────────────────


def test_mode_ids_are_exactly_the_contract_ids():
    ids = [spec.id for spec in MODE_SPECS]
    assert ids == [
        "h3_video_t2va",
        "h3_video_i2va",
        "h3_video_fl2va",
        "h3_video_l2va",
        "h3_video_reference",
        "h3_image",
        "h3_image_edit",
        "sequence",
        "music3",
        "music3_lyrics",
    ]
    payload = modes_payload([{"id": "m", "label": "M"}], "m")
    assert payload["default_duration_s"] == 5
    assert payload["max_duration_s"] == 15
    assert "16:9" in payload["aspect_ratios"]
    assert payload["default_model"] == "m"
    by_id = {mode["id"]: mode for mode in payload["modes"]}
    assert by_id["h3_video_reference"]["max_total"] == 12
    assert by_id["h3_video_i2va"]["requires_images"] == 1
    assert by_id["h3_video_fl2va"]["requires_images"] == 2
    assert by_id["h3_image_edit"]["requires_images"] == 1


def test_writer_request_validation_rejects_bad_mode_brief_and_limits():
    with pytest.raises(AssemblyError) as raised:
        validate_writer_request({"mode": "nope", "brief": "x"})
    assert raised.value.code == "INVALID_REQUEST"
    with pytest.raises(AssemblyError):
        validate_writer_request({"mode": "h3_video_t2va", "brief": "  "})
    with pytest.raises(AssemblyError):
        validate_writer_request({"mode": "h3_video_i2va", "brief": "x"})
    with pytest.raises(AssemblyError):
        validate_writer_request(
            {
                "mode": "h3_video_fl2va",
                "brief": "x",
                "references": [{"kind": "image", "url": "/user/media/images/a.png"}],
            }
        )
    with pytest.raises(AssemblyError):
        validate_writer_request(
            {
                "mode": "h3_video_t2va",
                "brief": "x",
                "references": [{"kind": "image", "url": "/user/media/images/a.png"}],
            }
        )
    with pytest.raises(AssemblyError):
        validate_writer_request(
            {
                "mode": "h3_video_reference",
                "brief": "x",
                "references": [
                    {"kind": "image", "url": "/user/media/videos/wrong.mp4"}
                ],
            }
        )
    with pytest.raises(AssemblyError):
        validate_writer_request(
            {
                "mode": "h3_video_reference",
                "brief": "x",
                "references": [
                    {"kind": "image", "url": "/user/media/images/../secret.png"}
                ],
            }
        )
    with pytest.raises(AssemblyError):
        validate_writer_request(
            {"mode": "h3_video_t2va", "brief": "x", "duration_s": 16}
        )
    with pytest.raises(AssemblyError):
        validate_writer_request(
            {"mode": "h3_video_t2va", "brief": "x", "aspect_ratio": "5:4"}
        )
    with pytest.raises(AssemblyError):
        validate_writer_request(
            {"mode": "h3_video_t2va", "brief": "x", "refine_instruction": "change it"}
        )
    with pytest.raises(AssemblyError):
        validate_writer_request(
            {
                "mode": "h3_video_reference",
                "brief": "x",
                "references": [
                    {"kind": "image", "url": f"/user/media/images/{i}.png"}
                    for i in range(10)
                ],
            }
        )
    normalized = validate_writer_request(
        {
            "mode": "h3_video_reference",
            "brief": "  A shot  ",
            "duration_s": 7,
            "aspect_ratio": "9:16",
            "references": [
                {
                    "kind": "video",
                    "url": "/user/media/videos/v.mp4",
                    "role": "motion only",
                }
            ],
        }
    )
    assert normalized["brief"] == "A shot"
    assert normalized["duration_s"] == 7.0
    assert normalized["references"][0]["folder"] == "videos"
    assert normalized["references"][0]["role"] == "motion only"


@pytest.mark.parametrize(
    ("body", "fragment"),
    [
        (
            {"mode": "music3_lyrics", "brief": "", "lyrics": "[Verse] Hold the line."},
            "existing lyrics",
        ),
        (
            {
                "mode": "music3_lyrics",
                "brief": "",
                "base_prompt": "[Verse] Old lyrics.",
            },
            "existing lyrics",
        ),
        (
            {
                "mode": "music3_lyrics",
                "brief": "Make a ballad.",
                "use_music_brief": False,
            },
            "instruction or include the music brief",
        ),
    ],
)
def test_music3_lyrics_validation_matches_assembly(body, fragment):
    with pytest.raises(AssemblyError) as raised:
        validate_writer_request(body)
    assert fragment in raised.value.message.lower()


def test_music3_lyrics_validation_accepts_a_valid_rewrite_and_brief():
    rewrite = validate_writer_request(
        {
            "mode": "music3_lyrics",
            "brief": "",
            "lyrics": "[Verse] Hold the line.",
            "refine_instruction": "Make the chorus brighter.",
        }
    )
    assert rewrite["mode"] == "music3_lyrics"
    fresh = validate_writer_request(
        {"mode": "music3_lyrics", "brief": "Write a folk ballad."}
    )
    assert fresh["mode"] == "music3_lyrics"


def test_music3_lyrics_instruction_only_creation_is_accepted():
    normalized = validate_writer_request(
        {
            "mode": "music3_lyrics",
            "brief": "A folk ballad about rain",
            "refine_instruction": "Write a short chorus",
        }
    )
    assert normalized["refine_instruction"] == "Write a short chorus"
    deps, fake = _deps(["New chorus."])
    result = asyncio.run(
        generate_single("music3_lyrics", normalized, "model-x", deps, "user-1")
    )
    assert result["prompt"] == "New chorus."
    user = fake.calls[0]["messages"][-1]["content"]
    assert "Create complete new Lyrics." in user
    assert "Current Lyrics:\nNone provided." in user
    assert "Revision instruction:\nWrite a short chorus" in user


def test_music3_request_limits_are_validated_before_queueing():
    with pytest.raises(AssemblyError) as raised:
        validate_writer_request({"mode": "music3", "brief": "x" * 2001})
    assert "2,000" in raised.value.message
    with pytest.raises(AssemblyError) as raised:
        validate_writer_request(
            {"mode": "music3", "brief": "A song.", "lyrics": "x" * 4001}
        )
    assert "4,000" in raised.value.message


def test_brief_length_is_bounded_before_queueing():
    for mode in ("h3_video_t2va", "h3_video_reference", "h3_image", "sequence"):
        with pytest.raises(AssemblyError) as raised:
            validate_writer_request({"mode": mode, "brief": "x" * 20_001})
        assert "20,000" in raised.value.message
    accepted = validate_writer_request({"mode": "h3_video_t2va", "brief": "x" * 20_000})
    assert len(accepted["brief"]) == 20_000


def test_sequence_generate_rejects_supplied_chunk_prompts():
    with pytest.raises(AssemblyError) as raised:
        validate_writer_request(
            {
                "mode": "sequence",
                "brief": "A baker opens his shop.",
                "chunks": [
                    {"duration": 5, "prompt": "<existing prompt>"},
                    {"duration": 5},
                ],
            }
        )
    assert "chunk prompts" in raised.value.message.lower()


def test_sequence_null_chunk_prompt_is_accepted():
    normalized = validate_writer_request(
        {
            "mode": "sequence",
            "brief": "x",
            "chunks": [{"duration": 5, "prompt": None}],
        }
    )
    assert normalized["mode"] == "sequence"


def test_reference_role_and_name_are_length_bounded():
    base = {
        "mode": "h3_video_reference",
        "brief": "x",
        "duration_s": 5,
        "aspect_ratio": "16:9",
    }
    with pytest.raises(AssemblyError) as raised:
        validate_writer_request(
            {
                **base,
                "references": [
                    {
                        "kind": "image",
                        "url": "/user/media/images/a.png",
                        "role": "x" * 201,
                    }
                ],
            }
        )
    assert "200" in raised.value.message
    with pytest.raises(AssemblyError) as raised:
        validate_writer_request(
            {
                **base,
                "references": [
                    {
                        "kind": "image",
                        "url": "/user/media/images/a.png",
                        "name": "x" * 256,
                    }
                ],
            }
        )
    assert "255" in raised.value.message
    accepted = validate_writer_request(
        {
            **base,
            "references": [
                {
                    "kind": "image",
                    "url": "/user/media/images/a.png",
                    "role": "x" * 200,
                    "name": "x" * 255,
                }
            ],
        }
    )
    assert accepted["references"][0]["role"] == "x" * 200
    assert accepted["references"][0]["name"] == "x" * 255


def test_h3_video_reference_requires_at_least_one_reference():
    with pytest.raises(AssemblyError) as raised:
        validate_writer_request(
            {
                "mode": "h3_video_reference",
                "brief": "A baker opens his shop.",
                "duration_s": 5,
                "aspect_ratio": "16:9",
                "references": [],
            }
        )
    assert "at least one" in raised.value.message.lower()


def test_base_prompt_requires_refine_instruction():
    with pytest.raises(AssemblyError) as raised:
        validate_writer_request(
            {
                "mode": "h3_video_t2va",
                "brief": "A baker opens his shop.",
                "base_prompt": "An existing prompt.",
            }
        )
    assert "base_prompt" in raised.value.message
    accepted = validate_writer_request(
        {
            "mode": "h3_video_t2va",
            "brief": "A baker opens his shop.",
            "base_prompt": "An existing prompt.",
            "refine_instruction": "Make it slower.",
        }
    )
    assert accepted["base_prompt"] == "An existing prompt."


@pytest.mark.parametrize(
    ("body", "fragment"),
    [
        (
            {"mode": "sequence", "brief": "x", "chunks": [20]},
            "whole number between 1 and 15",
        ),
        ({"mode": "sequence", "brief": "x", "chunks": [1.5]}, "whole number"),
        (
            {
                "mode": "sequence",
                "brief": "x",
                "chunks": [{"duration": 5, "instruction": 3}],
            },
            "must be text",
        ),
        (
            {"mode": "sequence", "brief": "x", "sequence_instructions": "x" * 32001},
            "32,000",
        ),
        (
            {
                "mode": "sequence",
                "brief": "x",
                "references": [
                    {
                        "kind": "video",
                        "url": "/user/media/videos/v.mp4",
                        "role": "first frame",
                    }
                ],
            },
            "image references",
        ),
        (
            {
                "mode": "sequence",
                "brief": "x",
                "references": [
                    {
                        "kind": "image",
                        "url": "/user/media/images/a.png",
                        "role": "first frame",
                    },
                    {
                        "kind": "image",
                        "url": "/user/media/images/b.png",
                        "role": "opening_frame",
                    },
                ],
            },
            "one opening frame",
        ),
    ],
)
def test_sequence_request_validation_rejects_worker_failures(body, fragment):
    with pytest.raises(AssemblyError) as raised:
        validate_writer_request(body)
    assert fragment in raised.value.message.lower()


def test_sequence_request_validation_accepts_valid_chunks_and_roles():
    normalized = validate_writer_request(
        {
            "mode": "sequence",
            "brief": "A baker opens his shop.",
            "chunks": [5, {"duration": 5, "instruction": "Loaf"}],
            "references": [
                {
                    "kind": "image",
                    "url": "/user/media/images/first.png",
                    "role": "first frame",
                },
                {
                    "kind": "image",
                    "url": "/user/media/images/last.png",
                    "role": "last frame",
                },
            ],
        }
    )
    assert normalized["mode"] == "sequence"
    blank_instructions = validate_writer_request(
        {
            "mode": "sequence",
            "brief": "A baker opens his shop.",
            "sequence_instructions": "   ",
        }
    )
    assert blank_instructions["sequence_instructions"] is None


@pytest.mark.parametrize(
    "chunk",
    [
        {"duration": 5, "instruction": 0},
        {"duration": 5, "instruction": False},
        {"duration": 5, "prompt": 0},
        {"duration": 5, "prompt": False},
        {"duration": 5, "direction": 0},
        {"duration_s": 5, "instruction": 0},
    ],
)
def test_sequence_chunk_falsy_non_string_fields_are_rejected(chunk):
    with pytest.raises(AssemblyError) as raised:
        validate_writer_request({"mode": "sequence", "brief": "x", "chunks": [chunk]})
    assert "must be text" in raised.value.message


@pytest.mark.parametrize("duration", [10**400, -(10**400)])
def test_sequence_chunk_huge_integer_duration_is_rejected(duration):
    with pytest.raises(AssemblyError) as raised:
        validate_writer_request(
            {"mode": "sequence", "brief": "x", "chunks": [duration]}
        )
    assert "duration" in raised.value.message.lower()


def test_single_duration_huge_integer_is_rejected():
    with pytest.raises(AssemblyError) as raised:
        validate_writer_request(
            {"mode": "h3_video_t2va", "brief": "x", "duration_s": 10**400}
        )
    assert "duration" in raised.value.message.lower()


def test_writer_request_normalizes_lone_surrogates_for_all_user_strings():
    normalized = validate_writer_request(
        {
            "mode": "sequence",
            "brief": "A \ud800 scene",
            "sequence_instructions": "Keep \ud800 steady",
            "chunks": [{"duration": 5, "instruction": "Pan \ud800 left"}],
            "references": [
                {
                    "kind": "image",
                    "url": "/user/media/images/a.png",
                    "name": "Bad \ud800 name",
                    "role": "Bad \ud800 role",
                }
            ],
        }
    )
    assert normalized["brief"] == "A \ufffd scene"
    assert normalized["sequence_instructions"] == "Keep \ufffd steady"
    assert normalized["chunks"][0]["instruction"] == "Pan \ufffd left"
    assert normalized["references"][0]["name"] == "Bad \ufffd name"
    assert normalized["references"][0]["role"] == "Bad \ufffd role"
    refined = validate_writer_request(
        {
            "mode": "h3_video_t2va",
            "brief": "Use \ud800",
            "base_prompt": "[Shot 1] Existing \ud800",
            "refine_instruction": "Change \ud800",
            "duration_s": 5,
            "aspect_ratio": "16:9",
        }
    )
    assert refined["brief"] == "Use \ufffd"
    assert refined["base_prompt"] == "[Shot 1] Existing \ufffd"
    assert refined["refine_instruction"] == "Change \ufffd"
    for payload in (normalized, refined):
        json.dumps(payload, ensure_ascii=False).encode("utf-8")


def test_sequence_chunk_null_duration_falls_back_to_duration_s():
    normalized = validate_writer_request(
        {
            "mode": "sequence",
            "brief": "x",
            "chunks": [{"duration": None, "duration_s": 5, "instruction": "Loaf"}],
        }
    )
    chunks = pipeline._sequence_chunks(normalized)
    assert chunks[0]["duration"] == 5
    assert chunks[0]["instruction"] == "Loaf"


def test_sequence_pipeline_chunk_parsing_rejects_falsy_non_strings():
    base = {"duration_s": 5, "chunks": None}
    normalized = {
        **base,
        "chunks": [{"duration": 5, "instruction": 0}],
    }
    with pytest.raises(pipeline.AssemblyError) as raised:
        pipeline._sequence_chunks(normalized)
    assert "must be text" in raised.value.message
    assert (
        pipeline._sequence_chunks(
            {**base, "chunks": [{"duration": None, "duration_s": 5}]}
        )[0]["duration"]
        == 5
    )
    with pytest.raises(AssemblyError):
        pipeline._sequence_chunks({**base, "chunks": [10**400]})


def test_reference_brief_tags_are_validated_before_queueing():
    with pytest.raises(AssemblyError) as raised:
        validate_writer_request(
            {
                "mode": "h3_video_reference",
                "brief": "Use <Picture 2> as the subject.",
                "duration_s": 5,
                "aspect_ratio": "16:9",
                "references": [{"kind": "image", "url": "/user/media/images/a.png"}],
            }
        )
    assert "<Picture 2>" in raised.value.message
    with pytest.raises(AssemblyError):
        validate_writer_request(
            {
                "mode": "h3_video_reference",
                "brief": "<Missing Picture 1> is gone.",
                "duration_s": 5,
                "aspect_ratio": "16:9",
                "references": [{"kind": "image", "url": "/user/media/images/a.png"}],
            }
        )
    accepted = validate_writer_request(
        {
            "mode": "h3_video_reference",
            "brief": "Use <Picture 1> as the subject.",
            "duration_s": 5,
            "aspect_ratio": "16:9",
            "references": [{"kind": "image", "url": "/user/media/images/a.png"}],
        }
    )
    assert accepted["mode"] == "h3_video_reference"


def test_sequence_default_duration_must_be_a_whole_second():
    with pytest.raises(AssemblyError) as raised:
        validate_writer_request({"mode": "sequence", "brief": "x", "duration_s": 7.5})
    assert "whole number" in raised.value.message
    accepted = validate_writer_request(
        {"mode": "sequence", "brief": "x", "duration_s": 5}
    )
    assert accepted["duration_s"] == 5.0


def test_compact_output_format_is_sequence_only():
    accepted = validate_writer_request(
        {"mode": "sequence", "brief": "x", "duration_s": 5, "output_format": "compact"}
    )
    assert accepted["output_format"] == "compact"
    with pytest.raises(AssemblyError) as raised:
        validate_writer_request(
            {"mode": "h3_video_t2va", "brief": "x", "output_format": "compact"}
        )
    assert "sequence" in raised.value.message.lower()


def test_sequence_chunk_text_is_bounded():
    with pytest.raises(AssemblyError) as raised:
        validate_writer_request(
            {
                "mode": "sequence",
                "brief": "x",
                "chunks": [{"duration": 5, "instruction": "x" * 8001}],
            }
        )
    assert "8,000" in raised.value.message
    with pytest.raises(AssemblyError) as raised:
        validate_writer_request(
            {
                "mode": "sequence",
                "brief": "x",
                "chunks": [{"duration": 5, "prompt": "x" * 32001}],
            }
        )
    assert "32,000" in raised.value.message


def test_sequence_refine_rejects_multiple_chunks_but_allows_one():
    with pytest.raises(AssemblyError) as raised:
        validate_writer_request(
            {
                "mode": "sequence",
                "brief": "x",
                "chunks": [5, 5, 5],
                "base_prompt": "[Shot 1] The baker opens the shop.",
                "refine_instruction": "Make it slower.",
            }
        )
    assert "single-chunk sequence" in raised.value.message.lower()
    single = validate_writer_request(
        {
            "mode": "sequence",
            "brief": "x",
            "chunks": [5],
            "base_prompt": "[Shot 1] The baker opens the shop.",
            "refine_instruction": "Make it slower.",
        }
    )
    assert single["mode"] == "sequence"


def test_sequence_chunk_count_and_total_duration_are_bounded(monkeypatch):
    with pytest.raises(AssemblyError) as raised:
        validate_writer_request(
            {"mode": "sequence", "brief": "x", "chunks": [5, 5, 5, 5, 5, 5, 5, 5, 5]}
        )
    assert "at most 8 chunks" in raised.value.message.lower()
    monkeypatch.setenv("H3_SEQUENCE_MAX_SCENES", "2")
    monkeypatch.setenv("H3_SCENE_MAX_SECONDS", "10")
    with pytest.raises(AssemblyError) as raised:
        validate_writer_request({"mode": "sequence", "brief": "x", "chunks": [15, 15]})
    assert "total duration" in raised.value.message.lower()


def test_sequence_validate_rejects_too_many_chunks():
    chunks = [
        {
            "id": f"chunk-{index}",
            "duration": 5,
            "instruction": "",
            "prompt": "",
            "additions": [],
            "exclusions": [],
        }
        for index in range(9)
    ]
    with pytest.raises(AssemblyError):
        validate_sequence(
            {
                "sequence": {
                    "version": 1,
                    "outputFormat": "official",
                    "brief": "A baker opens his shop.",
                    "instructions": "Keep it simple.",
                    "aspectRatio": "16:9",
                    "chunks": chunks,
                    "references": [],
                    "first": None,
                    "last": None,
                },
                "action": "all",
                "operation_id": "op-1",
            }
        )
    oversized = [
        {
            "id": "chunk-1",
            "duration": 5,
            "instruction": "x" * 8001,
            "prompt": "",
            "additions": [],
            "exclusions": [],
        }
    ]
    with pytest.raises(AssemblyError):
        validate_sequence(
            {
                "sequence": {
                    "version": 1,
                    "outputFormat": "official",
                    "brief": "A baker opens his shop.",
                    "instructions": "Keep it simple.",
                    "aspectRatio": "16:9",
                    "chunks": oversized,
                    "references": [],
                    "first": None,
                    "last": None,
                },
                "action": "all",
                "operation_id": "op-1",
            }
        )


def test_model_catalogue_helpers_keep_the_default_first():
    default = "gpu2-local/qwen/qwen4-35b-a3b-abliterated@basalt"
    models = select_writer_models(
        [
            "gpu2-local/qwen/qwen4-35b-a3b",
            "gpu2-local/qwen/qwen4-35b-a3b@basalt",
            "gpu2-local/nomic/nomic-embed-text",
            "openrouter/paid/model",
            default,
        ],
        default,
    )
    assert models[0]["id"] == default
    assert "gpu2-local/qwen/qwen4-35b-a3b@basalt" in [m["id"] for m in models]
    assert "gpu2-local/nomic/nomic-embed-text" not in [m["id"] for m in models]
    assert "openrouter/paid/model" not in [m["id"] for m in models]
    vision = select_vision_models(
        [
            "gpu2-local/qwen/qwen4-35b-a3b-abliterated@basalt",
            "gpu2-local/llama/llama-3.2-3b",
            "gpu2-local/qwen/qwen3.5-9b-abliterated",
        ],
        default,
    )
    assert [m["id"] for m in vision] == [
        default,
        "gpu2-local/qwen/qwen3.5-9b-abliterated",
    ]


def test_model_catalogue_prefix_is_configurable_and_derived(monkeypatch):
    monkeypatch.delenv("GUARDIAN_LOCAL_MODEL_PREFIX", raising=False)
    derived = select_writer_models(
        ["gpu3-local/qwen/qwen4-35b-a3b", "openrouter/paid/model"],
        "gpu3-local/qwen/qwen4-35b-a3b-abliterated@basalt",
    )
    ids = [m["id"] for m in derived]
    assert "gpu3-local/qwen/qwen4-35b-a3b" in ids
    assert "openrouter/paid/model" not in ids
    monkeypatch.setenv("GUARDIAN_LOCAL_MODEL_PREFIX", "gpu2-local")
    configured = select_writer_models(
        ["gpu2-local/qwen/qwen4-35b-a3b", "openrouter/paid/model"],
        "gpu2-local/qwen/qwen4-35b-a3b-abliterated@basalt",
    )
    assert "gpu2-local/qwen/qwen4-35b-a3b" in [m["id"] for m in configured]
    assert "openrouter/paid/model" not in [m["id"] for m in configured]
    vision = select_vision_models(
        ["gpu2-local/qwen/qwen4-35b-a3b", "openrouter/paid/model"],
        "gpu2-local/qwen/qwen4-35b-a3b-abliterated@basalt",
    )
    assert "gpu2-local/qwen/qwen4-35b-a3b" in [m["id"] for m in vision]
    assert "openrouter/paid/model" not in [m["id"] for m in vision]


def test_model_catalogue_without_prefix_or_default_filters_by_markers(monkeypatch):
    monkeypatch.delenv("GUARDIAN_LOCAL_MODEL_PREFIX", raising=False)
    models = select_writer_models(
        [
            "gpu3-local/qwen/qwen4-35b-a3b",
            "gpu3-local/nomic/nomic-embed-text",
            "openrouter/paid/model",
        ],
        "",
    )
    ids = [m["id"] for m in models]
    assert "gpu3-local/qwen/qwen4-35b-a3b" in ids
    assert "gpu3-local/nomic/nomic-embed-text" not in ids
    assert "openrouter/paid/model" not in ids


def test_llm_model_catalogue_lists_chat_routes_and_filters_non_chat():
    models = select_llm_models(
        [
            "gpu2-local/qwen/qwen4-35b-a3b",
            "gpu2-local/nomic/nomic-embed-text",
            "gpu2-local/tts/voice",
            "gpu2-local/whisper/large",
            "openrouter/paid/model",
        ],
        "gpu2-local/qwen/qwen4-35b-a3b-abliterated@basalt",
    )
    ids = [m["id"] for m in models]
    assert ids[0] == "gpu2-local/qwen/qwen4-35b-a3b-abliterated@basalt"
    assert "gpu2-local/qwen/qwen4-35b-a3b" in ids
    assert "openrouter/paid/model" in ids
    assert "gpu2-local/nomic/nomic-embed-text" not in ids
    assert "gpu2-local/tts/voice" not in ids
    assert "gpu2-local/whisper/large" not in ids


def test_context_helpers_are_provider_independent():
    assert estimate_text_tokens("hello") >= 1
    assert non_thinking_output_tokens({"input": {"mode": "Music3"}}) == 1536
    assert non_thinking_output_tokens({"input": {"mode": "T2VA"}}) == 2048


# ── Pipeline ─────────────────────────────────────────────────────────────────


class _Deps:
    def __init__(self, responses=None, analyses=None, media=None):
        self.responses = list(responses or [])
        self.analyses = list(analyses or ["A factual description."])
        self.media = media or {}
        self.calls = []
        self.analysis_calls = []
        self.media_calls = []

    async def complete(
        self, messages, model, *, temperature=1.0, max_tokens=None, purpose="generation"
    ):
        self.calls.append(
            {
                "messages": messages,
                "model": model,
                "temperature": temperature,
                "max_tokens": max_tokens,
                "purpose": purpose,
            }
        )
        if not self.responses:
            raise AssertionError("no scripted response")
        response = self.responses.pop(0)
        if isinstance(response, Exception):
            raise response
        if isinstance(response, str):
            return {"content": response, "finish_reason": "stop", "usage": {}}
        return response

    async def analyze_image(
        self, image_base64, prompt, *, system_message=None, **kwargs
    ):
        self.analysis_calls.append(
            {
                "image_base64": image_base64,
                "prompt": prompt,
                "system_message": system_message,
            }
        )
        if not self.analyses:
            raise AssertionError("no scripted analysis")
        return self.analyses.pop(0)

    def load_media(self, user_id, media_type, filename):
        self.media_calls.append((user_id, media_type, filename))
        bucket = self.media.get(media_type, {})
        if filename in bucket:
            return bucket[filename]
        return self.media[filename]


def _deps(responses=None, analyses=None, media=None) -> WriterDependencies:
    fake = _Deps(responses=responses, analyses=analyses, media=media)
    return WriterDependencies(
        complete=fake.complete,
        analyze_image=fake.analyze_image,
        load_media=fake.load_media,
    ), fake


VALID_T2VA = (
    "integrated_multimodal_description:\n"
    "[Shot 1] A baker opens the shop at sunrise.\n\n"
    "overall_soundscape:\nWooden shutters scrape open.\n\n"
    "non_diegetic_music:\nN/A"
)
I2VA_ALIGNMENT = (
    "For the target video, at 0.00 seconds into the target video, "
    "<Picture 1> (from [Shot 1]) is fully referenced."
)
VALID_I2VA = (
    f"{I2VA_ALIGNMENT}\n"
    "integrated_multimodal_description:\n"
    "[Shot 1] A baker opens the shop at sunrise while the camera holds steady.\n\n"
    "overall_soundscape:\nWooden shutters scrape open.\n\n"
    "non_diegetic_music:\nN/A"
)


def _valid_reference_answer(required_tag: str = "<Picture 1>") -> str:
    return (
        "subject_definitions:\n"
        f"<Subject 1> comes from {required_tag}.\n\n"
        "summary:\n"
        "[reference generation] A restrained shot.\n\n"
        "retention_analysis:\n"
        "<Subject 1>: fully_preserved.\n\n"
        "detailed_description:\n"
        f"[Shot 1] A subject from {required_tag} rests in a quiet room while the camera holds steady.\n\n"
        "overall_soundscape:\n"
        "Quiet room tone.\n\n"
        "non_diegetic_music:\n"
        "N/A"
    )


def test_generate_single_t2va_uses_the_vendored_guide():
    deps, fake = _deps([VALID_T2VA])
    normalized = validate_writer_request(
        {
            "mode": "h3_video_t2va",
            "brief": "A baker opens his shop.",
            "duration_s": 5,
            "aspect_ratio": "16:9",
        }
    )
    result = asyncio.run(
        generate_single("h3_video_t2va", normalized, "model-x", deps, "user-1")
    )
    assert result["prompt"] == VALID_T2VA
    assert result["mode"] == "h3_video_t2va"
    assert result["model"] == "model-x"
    assert result["llm_used"] is True
    assert result["references_analyzed"] == 0
    system = fake.calls[0]["messages"][0]["content"]
    assert (
        "official MiniMax H3 guide" in system.lower()
        or "integrated_multimodal_description" in system
    )
    assert "[Shot 1]" in system
    assert fake.calls[0]["model"] == "model-x"


def test_generate_t2va_repairs_a_missing_shot_marker_once():
    broken = VALID_T2VA.replace("[Shot 1] ", "")
    deps, fake = _deps([broken, VALID_T2VA])
    normalized = validate_writer_request(
        {
            "mode": "h3_video_t2va",
            "brief": "A baker opens his shop.",
            "duration_s": 5,
            "aspect_ratio": "16:9",
        }
    )
    result = asyncio.run(
        generate_single("h3_video_t2va", normalized, "model-x", deps, "user-1")
    )
    assert result["prompt"] == VALID_T2VA
    assert result["repair_attempted"] is True
    assert result["repair_applied"] is True
    assert [call["purpose"] for call in fake.calls] == ["generation", "repair"]
    repair_user = fake.calls[1]["messages"][-1]["content"]
    assert "shot markers" in repair_user
    assert "only format syntax" in repair_user


def test_generate_t2va_repairs_an_out_of_range_timestamp_once():
    broken = VALID_T2VA.replace(
        "[Shot 1] A baker opens the shop at sunrise.",
        "[Shot 1] A baker opens the shop at sunrise. "
        "[Shot 2] At 00:07.000 the camera pans across the shelves.",
    )
    repaired = broken.replace("00:07.000", "00:03.000")
    deps, fake = _deps([broken, repaired])
    normalized = validate_writer_request(
        {
            "mode": "h3_video_t2va",
            "brief": "A baker opens his shop.",
            "duration_s": 5,
            "aspect_ratio": "16:9",
        }
    )
    result = asyncio.run(
        generate_single("h3_video_t2va", normalized, "model-x", deps, "user-1")
    )
    assert result["prompt"] == repaired
    assert result["repair_attempted"] is True
    assert result["repair_applied"] is True
    assert [call["purpose"] for call in fake.calls] == ["generation", "repair"]


def test_preserve_content_allows_format_syntax_but_rejects_scene_changes():
    original = (
        "integrated_multimodal_description:\n"
        "A baker opens the shop. At 00:09.000 the camera pans across the shelves.\n\n"
        "overall_soundscape:\nWooden shutters scrape open.\n\n"
        "non_diegetic_music:\nN/A"
    )
    formatted = (
        "integrated_multimodal_description:\n"
        "[Shot 1] A baker opens the shop. [Shot 2] At 00:03.000 the camera pans across the shelves.\n\n"
        "overall_soundscape:\nWooden shutters scrape open.\n\n"
        "non_diegetic_music:\nN/A"
    )
    preserve_content(original, formatted, "T2VA")
    changed_scene = formatted.replace("the shop", "an empty street")
    with pytest.raises(PromptWriterError) as raised:
        preserve_content(original, changed_scene, "T2VA")
    assert raised.value.code == "INVALID_SEQUENCE_PROMPT"
    changed_dialogue = formatted.replace(
        "A baker opens the shop.", "A baker opens the shop. <d>[English] Hello!</d>"
    )
    with pytest.raises(PromptWriterError):
        preserve_content(original, changed_dialogue, "T2VA")


def test_preserve_content_allows_a_heading_less_draft_repaired_into_sections():
    draft = (
        "[Shot 1] A baker opens the shop at sunrise. Wooden shutters scrape open. N/A"
    )
    preserve_content(draft, VALID_T2VA, "T2VA")
    changed = VALID_T2VA.replace("Wooden shutters", "A loud engine")
    with pytest.raises(PromptWriterError):
        preserve_content(draft, changed, "T2VA")


def test_generate_t2va_repairs_a_heading_less_draft_once():
    headingless = (
        "[Shot 1] A baker opens the shop at sunrise. "
        "Wooden shutters scrape open. N/A"
    )
    deps, fake = _deps([headingless, VALID_T2VA])
    normalized = validate_writer_request(
        {
            "mode": "h3_video_t2va",
            "brief": "A baker opens his shop.",
            "duration_s": 5,
            "aspect_ratio": "16:9",
        }
    )
    result = asyncio.run(
        generate_single("h3_video_t2va", normalized, "model-x", deps, "user-1")
    )
    assert result["prompt"] == VALID_T2VA
    assert result["repair_attempted"] is True
    assert result["repair_applied"] is True
    assert [call["purpose"] for call in fake.calls] == ["generation", "repair"]


def test_generate_i2va_validates_and_repairs_frame_alignment_once():
    broken = VALID_I2VA.replace(I2VA_ALIGNMENT, "A bakery at sunrise.")
    deps, fake = _deps(
        [broken, VALID_I2VA],
        analyses=["A baker standing in a doorway."],
        media={"images": {"first.png": _png_bytes()}},
    )
    normalized = validate_writer_request(
        {
            "mode": "h3_video_i2va",
            "brief": "A baker opens his shop at sunrise.",
            "duration_s": 5,
            "aspect_ratio": "16:9",
            "references": [{"kind": "image", "url": "/user/media/images/first.png"}],
        }
    )
    result = asyncio.run(
        generate_single("h3_video_i2va", normalized, "model-x", deps, "user-1")
    )
    assert result["prompt"] == VALID_I2VA
    assert result["repair_attempted"] is True
    assert result["repair_applied"] is True
    assert [call["purpose"] for call in fake.calls] == ["generation", "repair"]
    assert fake.calls[1]["temperature"] == 0.2
    repair_user = fake.calls[1]["messages"][-1]["content"]
    assert "frame-alignment instruction" in repair_user
    assert "Base profile" in repair_user


def test_h3_image_writer_receives_reference_analyses():
    deps, fake = _deps(
        ["A crisp poster of a red square."],
        analyses=["A red square on a white table."],
        media={"images": {"i.png": _png_bytes()}},
    )
    normalized = validate_writer_request(
        {
            "mode": "h3_image",
            "brief": "Make a minimalist poster.",
            "references": [{"kind": "image", "url": "/user/media/images/i.png"}],
        }
    )
    result = asyncio.run(
        generate_single("h3_image", normalized, "model-x", deps, "user-1")
    )
    assert result["prompt"] == "A crisp poster of a red square."
    assert result["references_analyzed"] == 1
    writer_user = fake.calls[0]["messages"][-1]["content"]
    assert "<Picture 1>" in writer_user
    assert "A red square on a white table." in writer_user


def test_h3_image_briefless_describe_accepts_an_image_reference():
    normalized = validate_writer_request(
        {
            "mode": "h3_image",
            "brief": "",
            "references": [{"kind": "image", "url": "/user/media/images/i.png"}],
        }
    )
    assert normalized["brief"] == ""
    deps, fake = _deps(
        ["A red square on a white table."],
        analyses=["A red square on a white table."],
        media={"images": {"i.png": _png_bytes()}},
    )
    result = asyncio.run(
        generate_single("h3_image", normalized, "model-x", deps, "user-1")
    )
    assert result["prompt"] == "A red square on a white table."
    writer_user = fake.calls[0]["messages"][-1]["content"]
    assert "Describe the visible subject, composition and light." in writer_user
    assert "<Picture 1>" in writer_user


def test_h3_image_brief_rules_match_assembly():
    refine = validate_writer_request(
        {
            "mode": "h3_image",
            "brief": "",
            "base_prompt": "A red square on a white table.",
            "refine_instruction": "Make the square blue.",
        }
    )
    assert refine["mode"] == "h3_image"
    with pytest.raises(AssemblyError) as raised:
        validate_writer_request({"mode": "h3_image", "brief": ""})
    assert "brief is required" in raised.value.message.lower()
    with pytest.raises(AssemblyError) as raised:
        validate_writer_request(
            {
                "mode": "h3_image_edit",
                "brief": "",
                "references": [{"kind": "image", "url": "/user/media/images/i.png"}],
            }
        )
    assert "brief is required" in raised.value.message.lower()


def test_h3_image_edit_text_only_refine_does_not_require_images():
    normalized = validate_writer_request(
        {
            "mode": "h3_image_edit",
            "brief": "",
            "base_prompt": "Edit <Picture 1> to add a blue scarf.",
            "refine_instruction": "Make the scarf green.",
        }
    )
    assert normalized["references"] == []
    deps, fake = _deps(["Edit <Picture 1> to add a green scarf."])
    result = asyncio.run(
        generate_single("h3_image_edit", normalized, "model-x", deps, "user-1")
    )
    assert result["prompt"] == "Edit <Picture 1> to add a green scarf."
    user = fake.calls[0]["messages"][-1]["content"]
    assert "Revise the existing image edit prompt using only the current prompt" in user
    assert "Current image prompt:\nEdit <Picture 1> to add a blue scarf." in user
    assert "Requested change:\nMake the scarf green." in user
    system = fake.calls[0]["messages"][0]["content"]
    assert "No photos are attached" in system


def test_h3_image_edit_still_requires_images_for_creation_and_rejects_missing_tags():
    with pytest.raises(AssemblyError) as raised:
        validate_writer_request({"mode": "h3_image_edit", "brief": "Make it blue."})
    assert "image reference" in raised.value.message.lower()
    with pytest.raises(AssemblyError) as raised:
        validate_writer_request(
            {
                "mode": "h3_image_edit",
                "brief": "",
                "base_prompt": "Edit <Missing Picture 1> to add a scarf.",
                "refine_instruction": "Make the scarf green.",
            }
        )
    assert "<Missing Picture 1>" in raised.value.message


def test_whitespace_lyrics_fall_back_to_base_prompt():
    deps, fake = _deps(["New lyrics."])
    normalized = validate_writer_request(
        {
            "mode": "music3_lyrics",
            "brief": "Brighten the chorus.",
            "lyrics": "   ",
            "base_prompt": "[Verse] Hold the line.",
            "refine_instruction": "Make the chorus brighter.",
        }
    )
    asyncio.run(generate_single("music3_lyrics", normalized, "model-x", deps, "user-1"))
    user = fake.calls[0]["messages"][-1]["content"]
    assert "Current Lyrics:\n[Verse] Hold the line." in user
    assert "Rewrite the Current Lyrics" in user


def test_frame_modes_normalize_caller_supplied_roles():
    result = pipeline._conditional_assets(
        "h3_video_fl2va",
        [
            {"type": "image", "filename": "a.png", "role": "last frame"},
            {"type": "image", "filename": "b.png", "role": "first frame"},
        ],
    )
    assert result[0]["conditioning"] == "First frame"
    assert result[0]["role"] == "First frame"
    assert result[1]["conditioning"] == "Last frame"
    assert result[1]["role"] == "Last frame"
    last = pipeline._conditional_assets(
        "h3_video_l2va",
        [{"type": "image", "filename": "a.png", "role": "first frame"}],
    )
    assert last[0]["role"] == "Last frame"


def test_generate_reference_repairs_a_failed_audit_once():
    repaired = _valid_reference_answer("<Picture 1>")
    deps, fake = _deps(
        ["detailed_description:\n[Shot 1] A red cube rests on a table.", repaired],
        analyses=["A red cube."],
        media={"images": {"i.png": _png_bytes()}},
    )
    # The first broken answer lacks the required six Reference sections; the repair
    # response supplies them while keeping the generated facts.
    normalized = validate_writer_request(
        {
            "mode": "h3_video_reference",
            "brief": "A red cube on a table.",
            "duration_s": 5,
            "aspect_ratio": "16:9",
            "references": [{"kind": "image", "url": "/user/media/images/i.png"}],
        }
    )
    result = asyncio.run(
        generate_single("h3_video_reference", normalized, "model-x", deps, "user-1")
    )
    assert result["prompt"] == repaired
    assert result["repair_attempted"] is True
    assert result["repair_applied"] is True
    assert result["references_analyzed"] == 1
    assert result["reference_analyses"][0]["reference"] == "<Picture 1>"
    assert result["reference_analyses"][0]["analysis"] == "A red cube."
    assert len(fake.calls) == 2
    assert fake.calls[1]["purpose"] == "repair"
    assert "narrow correction pass" in fake.calls[1]["messages"][0]["content"]
    assert "A red cube." in fake.calls[0]["messages"][1]["content"]
    assert fake.analysis_calls[0]["prompt"].count("<Picture 1>") == 1


def test_audio_reference_is_never_analysed():
    answer = _valid_reference_answer("<Audio 1>")
    answer = answer.replace(
        "A subject from <Audio 1> rests in a quiet room",
        "<Audio 1> sets a wind texture while the room stays quiet",
    )
    deps, fake = _deps(
        [answer],
        media={"audio": {"wind.wav": b"not really audio"}},
    )
    normalized = validate_writer_request(
        {
            "mode": "h3_video_reference",
            "brief": "A quiet room with <Audio 1> as wind.",
            "duration_s": 5,
            "aspect_ratio": "16:9",
            "references": [
                {
                    "kind": "audio",
                    "url": "/user/media/audio/wind.wav",
                    "role": "wind sound",
                }
            ],
        }
    )
    result = asyncio.run(
        generate_single("h3_video_reference", normalized, "model-x", deps, "user-1")
    )
    assert fake.analysis_calls == []
    assert result["references_analyzed"] == 0
    assert result["reference_analyses"][0]["analyzed"] is False
    assert result["reference_analyses"][0]["declared_only"] is True
    user = fake.calls[0]["messages"][1]["content"]
    assert "not analyzed by the local model" in user
    assert "assigned role: wind sound" in user


def test_audio_reference_uses_existence_check_instead_of_downloading_bytes():
    answer = _valid_reference_answer("<Audio 1>")
    answer = answer.replace(
        "A subject from <Audio 1> rests in a quiet room",
        "<Audio 1> sets a wind texture while the room stays quiet",
    )
    normalized = validate_writer_request(
        {
            "mode": "h3_video_reference",
            "brief": "A quiet room with <Audio 1> as wind.",
            "duration_s": 5,
            "aspect_ratio": "16:9",
            "references": [
                {
                    "kind": "audio",
                    "url": "/user/media/audio/wind.wav",
                    "role": "wind sound",
                }
            ],
        }
    )
    deps, fake = _deps([answer])
    exists_calls = []

    def media_exists(user_id, media_type, filename):
        exists_calls.append((user_id, media_type, filename))
        return True

    deps.media_exists = media_exists
    result = asyncio.run(
        generate_single("h3_video_reference", normalized, "model-x", deps, "user-1")
    )
    assert fake.media_calls == []
    assert exists_calls == [("user-1", "audio", "wind.wav")]
    assert result["reference_analyses"][0]["analyzed"] is False
    assert result["reference_analyses"][0]["declared_only"] is True

    missing_deps, _missing_fake = _deps([])
    missing_deps.media_exists = lambda *args: False
    with pytest.raises(PromptWriterError) as raised:
        asyncio.run(
            generate_single(
                "h3_video_reference", normalized, "model-x", missing_deps, "user-1"
            )
        )
    assert raised.value.code == "MEDIA_NOT_FOUND"


def test_video_reference_uses_a_labelled_contact_sheet(monkeypatch):
    sheet = _jpeg_bytes()
    frames = [{"timestamp": 0.0}, {"timestamp": 1.5}, {"timestamp": 2.9}]

    def fake_extract(data, **kwargs):
        return {
            "duration": 3.0,
            "frames": frames,
            "contact_sheet_bytes": sheet,
            "contact_sheet_width": 384,
            "contact_sheet_height": 512,
        }

    monkeypatch.setattr(pipeline, "extract_video_frames", fake_extract)
    deps, fake = _deps(
        [_valid_reference_answer("<Video 1>")],
        analyses=["The dancer turns from left to right."],
        media={"videos": {"dance.mp4": b"video-bytes"}},
    )
    normalized = validate_writer_request(
        {
            "mode": "h3_video_reference",
            "brief": "The dancer spins.",
            "duration_s": 5,
            "aspect_ratio": "16:9",
            "references": [
                {
                    "kind": "video",
                    "url": "/user/media/videos/dance.mp4",
                    "role": "motion only",
                }
            ],
        }
    )
    import asyncio as _asyncio

    result = _asyncio.run(
        generate_single("h3_video_reference", normalized, "model-x", deps, "user-1")
    )
    assert result["references_analyzed"] == 1
    record = result["reference_analyses"][0]
    assert record["reference"] == "<Video 1>"
    assert record["frames"] == [0.0, 1.5, 2.9]
    assert record["analysis"] == "The dancer turns from left to right."
    prompt = fake.analysis_calls[0]["prompt"]
    assert "cell 1 = 0.00s" in prompt
    assert "cell 2 = 1.50s" in prompt
    assert "motion only" in prompt
    assert "contact sheet" in prompt.lower()
    decoded = base64.b64decode(fake.analysis_calls[0]["image_base64"])
    assert decoded == sheet
    user = fake.calls[0]["messages"][1]["content"]
    assert "sampled frames at 0s, 1.5s, 2.9s" in user
    assert "The dancer turns from left to right." in user


def test_image_analysis_and_reference_byte_resolution():
    deps, fake = _deps(
        [_valid_reference_answer("<Picture 1>")],
        analyses=["A red square with a thin white border."],
        media={"images": {"square.png": _png_bytes()}},
    )
    normalized = validate_writer_request(
        {
            "mode": "h3_video_reference",
            "brief": "A static shot of the square.",
            "duration_s": 5,
            "aspect_ratio": "16:9",
            "references": [
                {
                    "kind": "image",
                    "url": "/user/media/images/square.png",
                    "name": "Square",
                }
            ],
        }
    )
    result = asyncio.run(
        generate_single("h3_video_reference", normalized, "model-x", deps, "user-1")
    )
    assert fake.media_calls == [("user-1", "images", "square.png")]
    decoded = base64.b64decode(fake.analysis_calls[0]["image_base64"])
    with Image.open(io.BytesIO(decoded)) as prepared:
        assert prepared.format == "JPEG"
    assert result["reference_analyses"][0]["name"] == "Square"
    assert result["reference_analyses"][0]["analyzed"] is True


def test_reference_analyses_use_bounded_concurrency():
    active = 0
    peak = 0

    async def analyze(image_base64, prompt, *, system_message=None):
        nonlocal active, peak
        active += 1
        peak = max(peak, active)
        await asyncio.sleep(0.01)
        active -= 1
        return "An analysis."

    deps, _fake = _deps(
        media={"images": {f"i{index}.png": _png_bytes() for index in range(5)}}
    )
    deps.analyze_image = analyze
    normalized = validate_writer_request(
        {
            "mode": "h3_video_reference",
            "brief": "Five pictures.",
            "duration_s": 5,
            "aspect_ratio": "16:9",
            "references": [
                {"kind": "image", "url": f"/user/media/images/i{index}.png"}
                for index in range(5)
            ],
        }
    )
    assets, analyses = asyncio.run(
        prepare_reference_assets(normalized["references"], "user-1", deps)
    )
    assert len(assets) == 5
    assert len(analyses) == 5
    assert 2 <= peak <= pipeline.REFERENCE_ANALYSIS_CONCURRENCY
    assert [record["reference"] for record in analyses] == [
        f"<Picture {index}>" for index in range(1, 6)
    ]
    assert all(record["analyzed"] for record in analyses)


def test_missing_reference_media_is_a_job_error():
    def failing_load(user_id, media_type, filename):
        raise RuntimeError("NoSuchKey")

    deps = WriterDependencies(
        complete=lambda *a, **k: None,
        analyze_image=lambda *a, **k: None,
        load_media=failing_load,
    )
    with pytest.raises(pipeline.PromptWriterError) as raised:
        asyncio.run(
            prepare_reference_assets(
                [
                    {
                        "kind": "image",
                        "url": "/user/media/images/missing.png",
                        "folder": "images",
                        "filename": "missing.png",
                        "role": None,
                        "name": None,
                    }
                ],
                "user-1",
                deps,
            )
        )
    assert raised.value.code == "MEDIA_NOT_FOUND"


def test_sequence_generates_plan_and_validated_chunk_prompts():
    plan = json.dumps(
        {
            "steps": [
                {
                    "progression": "The baker opens the shutters.",
                    "ending": "The shop is open.",
                },
                {
                    "progression": "The baker places a loaf on the counter.",
                    "ending": "The loaf rests on the counter.",
                },
            ]
        }
    )
    deps, fake = _deps([plan, VALID_T2VA, VALID_T2VA])
    normalized = validate_writer_request(
        {
            "mode": "sequence",
            "brief": "A baker opens his shop at sunrise.",
            "duration_s": 5,
            "aspect_ratio": "16:9",
            "chunks": [
                {"duration": 5, "instruction": "Opening"},
                {"duration": 5, "instruction": "Loaf"},
            ],
        }
    )
    result = asyncio.run(generate_sequence(normalized, "model-x", deps, "user-1"))
    assert result["mode"] == "sequence"
    assert len(result["chunks"]) == 2
    assert [chunk["duration"] for chunk in result["chunks"]] == [5, 5]
    assert [chunk["start"] for chunk in result["chunks"]] == [0, 5]
    assert result["prompt"] == VALID_T2VA + "\n\n" + VALID_T2VA
    assert [call["purpose"] for call in fake.calls] == [
        "sequence_plan",
        "generation",
        "generation",
    ]
    # The planner is a single call whose user message carries both intervals.
    plan_user = fake.calls[0]["messages"][1]["content"]
    assert "Opening" in plan_user and "Loaf" in plan_user
    second_user = fake.calls[2]["messages"][-1]["content"]
    assert "PRECEDING CLIP CONTEXT" in second_user
    assert VALID_T2VA in second_user
    assert "None — establish the opening." not in second_user


def test_t2va_sequence_chunk_never_requests_frame_alignment():
    body = {
        "sequence": {
            "version": 1,
            "outputFormat": "official",
            "brief": "A baker opens his shop.",
            "instructions": "Keep it simple.",
            "aspectRatio": "16:9",
            "chunks": [
                {
                    "id": "chunk-1",
                    "duration": 5,
                    "instruction": "",
                    "prompt": "",
                    "additions": [],
                    "exclusions": [],
                }
            ],
            "references": [],
            "first": None,
            "last": None,
        },
        "action": "all",
        "operation_id": "op-1",
    }
    state = validate_sequence(body)
    assert len(timeline(state)) == 1
    assembled = assemble_chunk(state, 0, body, {}, None, None)
    user = assembled["messages"][-1]["content"]
    assert "T2VA has no input images" in user
    assert "alignment instruction" not in user
    assert "exact frame alignment" not in user
    assert "exact frame alignment" not in media_contract("T2VA", [])


def test_sequence_marks_sustained_planner_runs():
    step = {
        "progression": "The baker holds the tray steadily.",
        "ending": "The tray stays level in the baker's hands.",
    }
    plan = json.dumps({"steps": [step, step, step]})
    deps, fake = _deps([plan, VALID_T2VA, VALID_T2VA, VALID_T2VA])
    normalized = validate_writer_request(
        {
            "mode": "sequence",
            "brief": "A baker waits with a tray.",
            "duration_s": 5,
            "aspect_ratio": "16:9",
            "chunks": [5, 5, 5],
        }
    )
    result = asyncio.run(generate_sequence(normalized, "model-x", deps, "user-1"))
    assert len(result["chunks"]) == 3
    assert [call["purpose"] for call in fake.calls] == [
        "sequence_plan",
        "generation",
        "generation",
        "generation",
    ]
    first_user = fake.calls[1]["messages"][-1]["content"]
    assert "<continuity>" in first_user


def test_guardian_messages_collapse_systems_and_merge_users():
    messages = [
        {"role": "system", "name": "a", "content": "System A"},
        {"role": "system", "name": "b", "content": "System B"},
        {"role": "user", "content": "User text"},
    ]
    collapsed = guardian_messages(messages)
    assert collapsed == [
        {"role": "system", "content": "System A\n\nSystem B"},
        {"role": "user", "content": "User text"},
    ]
