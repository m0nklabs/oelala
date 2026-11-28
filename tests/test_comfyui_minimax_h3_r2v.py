"""
Tests for MiniMax-H3 R2V (Reference-to-Video) workflow builders.

Offline: the builders only assemble the workflow dict — no network. They
verify the MiniMaxH3ReferenceToVideo conditioning node, the LoadVideo /
GetVideoComponents source-video path, reference-image wiring, the ref2va
checkpoint default, the ref2v turbo preset, and that the shared sampler
tail (guider/scheduler → last model link) stays intact.
"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src", "backend"))

from comfyui_client import ComfyUIClient

REF2VA_CHECKPOINT = "minimax_h3_ref2va_pruned_int8_convrot.safetensors"
REF2V_TURBO_LORA = "minimax_h3_ref2v_turbo_4step_v0.1_comfyui_bf16.safetensors"


def _client(server_loras=None) -> ComfyUIClient:
    c = ComfyUIClient(host="comfyui.test.internal", port=8188)
    if server_loras is not None:
        c.get_lora_names = lambda: list(server_loras)
    return c


def test_cloud_r2v_basic_structure():
    wf = _client().build_cloud_minimax_h3_r2v_workflow(
        prompt="swap subject 1 with picture 1",
        video_name="src.mp4",
        ref_image_names=["ref0.png"],
        num_frames=124,
        seed=42,
        steps=20,
    )
    # Conditioning node 5 is the R2V node on the ref2va checkpoint
    assert wf["5"]["class_type"] == "MiniMaxH3ReferenceToVideo"
    r2v = wf["5"]["inputs"]
    assert r2v["prompt"] == "swap subject 1 with picture 1"
    assert r2v["ref_image_size"] == "match"
    assert r2v["clip"] == ["2", 0]
    assert r2v["vae"] == ["3", 0]
    assert r2v["audio_vae"] == ["4", 0]
    # Source video enters via LoadVideo -> GetVideoComponents (frames + audio)
    assert wf["40"] == {"class_type": "LoadVideo", "inputs": {"file": "src.mp4"}}
    assert wf["41"]["class_type"] == "GetVideoComponents"
    assert wf["41"]["inputs"]["video"] == ["40", 0]
    assert r2v["ref_videos.ref_video_0"] == ["41", 0]
    assert r2v["ref_video_audios.ref_video_audio_0"] == ["41", 1]
    # Reference image wiring
    assert wf["42"]["inputs"]["image"] == "ref0.png"
    assert r2v["ref_images.ref_image_0"] == ["42", 0]
    # ref2va checkpoint + default encoder
    assert wf["1"]["inputs"]["unet_name"] == REF2VA_CHECKPOINT
    # Shared sampler tail consumes the R2V node outputs
    assert wf["6"]["inputs"]["conditioning"] == ["5", 0]
    assert wf["10"]["inputs"]["latent_image"] == ["5", 1]


def test_cloud_r2v_multiple_ref_images():
    wf = _client().build_cloud_minimax_h3_r2v_workflow(
        prompt="test",
        video_name="src.mp4",
        ref_image_names=["a.png", "b.png", "c.png"],
        seed=1,
    )
    r2v = wf["5"]["inputs"]
    assert r2v["ref_images.ref_image_0"] == ["42", 0]
    assert r2v["ref_images.ref_image_1"] == ["43", 0]
    assert r2v["ref_images.ref_image_2"] == ["44", 0]
    assert "ref_images.ref_image_3" not in r2v


def test_r2v_draft_uses_ref2v_turbo_preset():
    wf = _client().build_cloud_minimax_h3_r2v_workflow(
        prompt="test", video_name="src.mp4", seed=1, quality_mode="draft"
    )
    # Turbo chain: ref2v 4-step distill + sigma shift 6/3, euler sampler
    assert wf["16"]["class_type"] == "LoraLoaderModelOnly"
    assert wf["16"]["inputs"]["lora_name"] == REF2V_TURBO_LORA
    assert wf["17"]["class_type"] == "MiniMaxH3SigmaShift"
    assert wf["17"]["inputs"]["shift_video"] == 6.0
    assert wf["17"]["inputs"]["shift_audio"] == 3.0
    assert wf["6"]["inputs"]["model"] == ["17", 0]
    assert wf["8"]["inputs"]["steps"] == 4
    assert wf["7"]["inputs"]["sampler_name"] == "euler"


def test_r2v_standard_falls_back_to_full_steps():
    wf = _client().build_cloud_minimax_h3_r2v_workflow(
        prompt="test", video_name="src.mp4", seed=1, steps=20, quality_mode="standard"
    )
    # No 8-step ref2v distill exists — "standard" runs the full base sampler
    assert "16" not in wf  # no turbo LoRA
    assert "17" not in wf  # no sigma shift
    assert wf["8"]["inputs"]["steps"] == 20  # caller's step count is kept
    assert wf["7"]["inputs"]["sampler_name"] == "res_multistep"


def test_local_r2v_savevideo_output_and_encoder():
    wf = _client(["mylora.safetensors"]).build_local_minimax_h3_r2v_workflow(
        prompt="test",
        video_name="src.mp4",
        ref_image_names=["ref0.png"],
        seed=1,
        lora_configs=[{"name": "mylora.safetensors", "strength": 0.8}],
    )
    # Local output: core CreateVideo + SaveVideo (no VHS on the Windows PC)
    assert wf["13"]["class_type"] == "CreateVideo"
    assert wf["15"]["class_type"] == "SaveVideo"
    # Local int8_convrot text encoder
    assert wf["2"]["inputs"]["clip_name"] == "qwen3vl_32b_minimax_h3_int8_convrot.safetensors"
    # User LoRA chains in front of the base model; guider follows the chain
    assert wf["16"]["inputs"]["lora_name"] == "mylora.safetensors"
    assert wf["6"]["inputs"]["model"] == ["16", 0]


def test_local_r2v_drops_unknown_server_loras():
    wf = _client(["other.safetensors"]).build_local_minimax_h3_r2v_workflow(
        prompt="test",
        video_name="src.mp4",
        seed=1,
        lora_configs=[{"name": "missing.safetensors", "strength": 0.8}],
    )
    assert "16" not in wf
    assert wf["6"]["inputs"]["model"] == ["1", 0]
