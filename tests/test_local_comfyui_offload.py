"""Regression: local adapters must not block the event loop on ComfyUI I/O.

When the caretaker wake proxy stalled, ComfyUIClient.queue_prompt() (which also
had no HTTP timeout) blocked the only uvicorn worker for minutes. Local adapters
must run those synchronous client calls through asyncio.to_thread and the queue
request must carry a bounded timeout.
"""

import ast
import sys
from pathlib import Path

backend_dir = Path(__file__).parent.parent / "src" / "backend"
sys.path.insert(0, str(backend_dir))

import comfyui_client  # noqa: E402

ADAPTER_DIR = backend_dir / "generation" / "adapters" / "local"
BLOCKING_METHODS = {
    "queue_prompt",
    "upload_image",
    "upload_image_from_bytes",
    "upload_video",
    "upload_video_from_bytes",
    "is_available",
    "get_lora_names",
    "get_model_names",
    "wait_for_completion",
    "wait_and_download_image",
    "get_output_video",
    "get_output_image",
    "_get_history",
}


def test_queue_prompt_sets_a_timeout(monkeypatch):
    class _Guardian:
        def unload_sync(self):
            return None

    class _Response:
        status_code = 200

        def json(self):
            return {"prompt_id": "prompt-abc"}

    captured = {}

    def fake_post(url, **kwargs):
        captured["url"] = url
        captured.update(kwargs)
        return _Response()

    monkeypatch.setattr(comfyui_client, "get_guardian", lambda: _Guardian())
    monkeypatch.setattr(comfyui_client.requests, "post", fake_post)
    monkeypatch.setattr(comfyui_client, "COMFYUI_QUEUE_TIMEOUT_SECONDS", 12.0)

    client = comfyui_client.ComfyUIClient(host="127.0.0.1", port=8188)
    prompt_id = client.queue_prompt({"1": {"class_type": "Test", "inputs": {}}})

    assert prompt_id == "prompt-abc"
    assert captured["url"].endswith("/prompt")
    assert captured["timeout"] == 12.0


def test_upload_helpers_use_the_separate_upload_timeout(monkeypatch, tmp_path):
    calls = []

    class _Response:
        status_code = 200

        def json(self):
            return {"name": "uploaded.mp4"}

    def fake_post(url, **kwargs):
        calls.append((url, kwargs))
        return _Response()

    monkeypatch.setattr(comfyui_client.requests, "post", fake_post)
    monkeypatch.setattr(comfyui_client, "COMFYUI_UPLOAD_TIMEOUT_SECONDS", 123.0)
    client = comfyui_client.ComfyUIClient(host="127.0.0.1", port=8188)

    image_path = tmp_path / "input.png"
    image_path.write_bytes(b"image")
    video_path = tmp_path / "input.mp4"
    video_path.write_bytes(b"video")

    assert client.upload_image(str(image_path)) == "uploaded.mp4"
    assert (
        client.upload_image_from_bytes(b"image", filename="input.png") == "uploaded.mp4"
    )
    assert client.upload_video(str(video_path)) == "uploaded.mp4"
    assert (
        client.upload_video_from_bytes(b"video", filename="clip.mp4") == "uploaded.mp4"
    )

    assert len(calls) == 4
    for url, kwargs in calls:
        assert url.endswith("/upload/image")
        assert kwargs["timeout"] == 123.0


def test_queue_timeout_env_never_crashes(monkeypatch):
    for raw in ("not-a-number", "", "0", "-5", "inf", "-inf", "nan", "1e999"):
        monkeypatch.setenv("COMFYUI_QUEUE_TIMEOUT_SECONDS", raw)
        assert (
            comfyui_client._positive_float_env("COMFYUI_QUEUE_TIMEOUT_SECONDS", 300.0)
            == 300.0
        ), raw
    monkeypatch.setenv("COMFYUI_QUEUE_TIMEOUT_SECONDS", "12.5")
    assert (
        comfyui_client._positive_float_env("COMFYUI_QUEUE_TIMEOUT_SECONDS", 300.0)
        == 12.5
    )
    monkeypatch.setenv("COMFYUI_UPLOAD_TIMEOUT_SECONDS", "inf")
    assert (
        comfyui_client._positive_float_env("COMFYUI_UPLOAD_TIMEOUT_SECONDS", 300.0)
        == 300.0
    )
    monkeypatch.setenv("COMFYUI_METADATA_TIMEOUT_SECONDS", "nan")
    assert (
        comfyui_client._positive_float_env("COMFYUI_METADATA_TIMEOUT_SECONDS", 5.0)
        == 5.0
    )


def _blocking_calls(tree):
    threaded_args = set()
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "to_thread"
            and isinstance(node.func.value, ast.Name)
            and node.func.value.id == "asyncio"
            and node.args
            and isinstance(node.args[0], ast.Attribute)
        ):
            # Only the callable passed by reference is offloaded; passing
            # the result of a call (to_thread(client.queue_prompt(wf)))
            # executes it on the event loop and must stay flagged.
            threaded_args.add(id(node.args[0]))
    offenders = []
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr in BLOCKING_METHODS
            and id(node) not in threaded_args
        ):
            offenders.append(f"line {node.lineno}: {node.func.attr}")
    return offenders


def test_metadata_helpers_use_the_metadata_timeout(monkeypatch):
    calls = []

    class _Response:
        status_code = 200

        def json(self):
            return {
                "UnetLoaderGGUF": {"input": {"required": {"unet_name": [["m.gguf"]]}}},
                "LoraLoaderModelOnly": {
                    "input": {"required": {"lora_name": [["l.safetensors"]]}}
                },
            }

    def fake_get(url, **kwargs):
        calls.append((url, kwargs))
        return _Response()

    monkeypatch.setattr(comfyui_client.requests, "get", fake_get)
    monkeypatch.setattr(comfyui_client, "COMFYUI_METADATA_TIMEOUT_SECONDS", 7.5)
    client = comfyui_client.ComfyUIClient(host="127.0.0.1", port=8188)

    assert client.get_model_names() == ["m.gguf"]
    assert client.get_lora_names() == ["l.safetensors"]
    assert len(calls) == 2
    for url, kwargs in calls:
        assert "/object_info/" in url
        assert kwargs["timeout"] == 7.5


def test_local_adapters_offload_blocking_client_calls():
    offenders = []
    for path in sorted(ADAPTER_DIR.glob("*.py")):
        tree = ast.parse(path.read_text())
        offenders.extend(f"{path.name}: {where}" for where in _blocking_calls(tree))
    assert not offenders, "blocking ComfyUI call on event loop: " + ", ".join(offenders)


def test_router_preupload_wrapper_offloads_blocking_client_call():
    app_tree = ast.parse((backend_dir / "app.py").read_text())
    wrappers = [
        node
        for node in ast.walk(app_tree)
        if isinstance(node, ast.AsyncFunctionDef) and node.name == "_comfyui_upload_b64"
    ]
    assert wrappers, "_comfyui_upload_b64 wrapper not found in app.py"
    offenders = _blocking_calls(wrappers[0])
    assert not offenders, "router pre-upload blocks the event loop: " + ", ".join(
        offenders
    )
