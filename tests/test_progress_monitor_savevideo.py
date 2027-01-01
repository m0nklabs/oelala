"""Regression test for #486: SaveVideo history outputs upload as videos.

Core ``SaveVideo`` records its mp4 under the history ``images`` key, so the
progress monitor auto-upload must classify outputs by filename instead of
treating every ``images`` entry as an image.
"""

import sys
import time
from pathlib import Path
from types import SimpleNamespace

backend_dir = Path(__file__).parent.parent / "src" / "backend"
sys.path.insert(0, str(backend_dir))

import comfyui_progress_monitor as monitor  # noqa: E402


def test_auto_upload_classifies_savevideo_mp4_as_video(monkeypatch):
    progress_monitor = monitor.ComfyUIProgressMonitor(comfyui_host="comfy.test.invalid")
    fake_client = SimpleNamespace(
        get_job_metadata=lambda prompt_id: {"user_id": "user-1"}
    )
    monkeypatch.setattr(progress_monitor, "_get_comfyui_client", lambda: fake_client)
    monkeypatch.setattr(time, "sleep", lambda seconds: None)

    history = {
        "prompt-486": {
            "outputs": {
                "6": {
                    "images": [
                        {
                            "filename": "upscaled_ab12cd34_00001_.mp4",
                            "subfolder": "",
                            "type": "output",
                        }
                    ]
                },
                "7": {
                    "images": [
                        {
                            "filename": "oelala_t2i_1_.png",
                            "subfolder": "",
                            "type": "output",
                        }
                    ]
                },
            }
        }
    }
    monkeypatch.setattr(
        monitor.requests,
        "get",
        lambda *args, **kwargs: SimpleNamespace(status_code=200, json=lambda: history),
    )

    uploaded = []

    def _fake_download(prompt_id, file_info, output_type, comfyui):
        uploaded.append((file_info["filename"], output_type))
        return f"{output_type}/{file_info['filename']}"

    monkeypatch.setattr(progress_monitor, "_download_and_upload", _fake_download)

    progress_monitor._auto_upload_on_complete("prompt-486")

    assert uploaded == [
        ("upscaled_ab12cd34_00001_.mp4", "video"),
        ("oelala_t2i_1_.png", "image"),
    ]
