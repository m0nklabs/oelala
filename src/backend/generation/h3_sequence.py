"""MiniMax-H3 multi-scene sequence helpers.

The sequence manager dispatches each scene through the regular R2V adapter.
Scenes inherit the shared sequence reference media unless they override it
with their own images/videos/audio; model settings and credit handling are
shared. This module holds the pure parts: request/state validation, frame
snapping, persistent sequence state, and ffmpeg stitching.
"""

from __future__ import annotations

import base64
import copy
import json
import logging
import os
import shutil
import subprocess
import tempfile
import threading
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Optional, Tuple

from pydantic import BaseModel, Field, field_validator

from .h3_config import get_h3_config
from .reference_inputs import normalize_minimax_h3_references
from .types import GenerationRequest, LoraStackItem, MediaType, Operation

logger = logging.getLogger(__name__)

H3_SEQUENCE_ADAPTERS = {
    "minimax-h3-cloud-r2v",
    "minimax-h3-local-r2v",
}


class H3SequenceSceneInput(BaseModel):
    prompt: str = Field(min_length=1, max_length=8000)
    duration_seconds: float = Field(
        default_factory=lambda: get_h3_config().default_scene_seconds
    )
    loras: Optional[list[LoraStackItem]] = None
    # None inherits the sequence-level default.
    continue_from_previous_frame: Optional[bool] = None
    # None inherits the sequence-level reference media for that kind; a list
    # overrides it for this scene ([] explicitly uses none of that kind).
    input_images: Optional[list[str]] = None
    input_videos: Optional[list[str]] = None
    input_audios: Optional[list[str]] = None
    # Legacy singular aliases; normalize_minimax_h3_references merges them.
    input_video: Optional[str] = None
    input_audio: Optional[str] = None

    @field_validator("duration_seconds")
    @classmethod
    def _duration_within_config(cls, value: float) -> float:
        cfg = get_h3_config()
        if value < cfg.min_scene_seconds or value > cfg.max_scene_seconds:
            raise ValueError(
                "duration_seconds must be between "
                f"{cfg.min_scene_seconds} and {cfg.max_scene_seconds}"
            )
        return value


class H3SequenceRequest(BaseModel):
    scenes: list[H3SequenceSceneInput]
    input_images: list[str] = Field(default_factory=list)
    input_videos: list[str] = Field(default_factory=list)
    input_audios: list[str] = Field(default_factory=list)
    # Legacy singular aliases; normalize_minimax_h3_references merges them.
    input_video: Optional[str] = None
    input_audio: Optional[str] = None
    adapter_hint: str = "minimax-h3-cloud-r2v"
    aspect_ratio: str = "16:9"
    megapixels: Optional[float] = 0.4
    quality_mode: str = "draft"
    steps: Optional[int] = None
    seed: int = -1
    loras: list[LoraStackItem] = Field(default_factory=list)
    model_variant: Optional[str] = None
    continue_from_previous_frame: bool = False

    @field_validator("scenes")
    @classmethod
    def _minimum_scene_count(cls, value: list[H3SequenceSceneInput]):
        cfg = get_h3_config()
        if len(value) < cfg.min_scenes:
            raise ValueError(
                f"An H3 sequence needs at least {cfg.min_scenes} scenes "
                f"(got {len(value)})"
            )
        return value


class H3SequenceSceneRegenerateRequest(BaseModel):
    """Single-scene regeneration request.

    The persisted sequence state is media-free, so the client resends the
    reference media it wants the regenerated scene to use.
    """

    prompt: str = Field(min_length=1, max_length=8000)
    input_images: list[str] = Field(default_factory=list)
    input_videos: list[str] = Field(default_factory=list)
    input_audios: list[str] = Field(default_factory=list)
    input_video: Optional[str] = None
    input_audio: Optional[str] = None

    @field_validator("prompt")
    @classmethod
    def _prompt_not_blank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("prompt cannot be empty")
        return value


def max_sequence_scenes() -> int:
    """Runtime scene cap; read on every request so env changes apply live."""
    return get_h3_config().max_scenes


def snap_h3_frames(duration_seconds: float) -> int:
    """Snap a scene duration to the configured H3 frame grid."""
    cfg = get_h3_config()
    return cfg.snap_frames(float(duration_seconds) * cfg.fps)


def _normalize_sequence_references(
    *,
    input_images: list[str],
    input_videos: list[str],
    input_audios: list[str],
    input_video: Optional[str],
    input_audio: Optional[str],
    require_visual: bool = True,
) -> Tuple[list[str], list[str], list[str]]:
    reference_request = GenerationRequest(
        operation=Operation.GENERATE,
        target_type=MediaType.VIDEO,
        prompt="",
        input_images=input_images,
        input_videos=input_videos,
        input_audios=input_audios,
        input_video=input_video,
        input_audio=input_audio,
    )
    return normalize_minimax_h3_references(
        reference_request, require_visual=require_visual
    )


def _encoded_reference_bytes(
    images: list[str], videos: list[str], audios: list[str]
) -> int:
    return sum(len(value) for value in images + videos + audios)


def _scene_supplied_reference_bytes(scene: H3SequenceSceneInput) -> int:
    """Encoded bytes of the media supplied on the scene itself (not inherited)."""
    images = list(scene.input_images or [])
    videos = list(scene.input_videos or [])
    audios = list(scene.input_audios or [])
    if scene.input_video and scene.input_video not in videos:
        videos.insert(0, scene.input_video)
    if scene.input_audio and scene.input_audio not in audios:
        audios.insert(0, scene.input_audio)
    return _encoded_reference_bytes(images, videos, audios)


def normalize_h3_sequence_scene_references(
    req: H3SequenceSceneRegenerateRequest,
) -> Tuple[list[str], list[str], list[str]]:
    """Validate and normalize references for a single-scene regeneration."""
    return _normalize_sequence_references(
        input_images=req.input_images,
        input_videos=req.input_videos,
        input_audios=req.input_audios,
        input_video=req.input_video,
        input_audio=req.input_audio,
    )


def resolve_h3_sequence_scene_references(
    scene: Optional[H3SequenceSceneInput],
    images: list[str],
    videos: list[str],
    audios: list[str],
) -> Tuple[list[str], list[str], list[str]]:
    """Resolve and normalize the effective references for one scene.

    A field left at ``None`` inherits the sequence-level list; a list overrides
    that kind for the scene (``[]`` explicitly removes it). Raises
    ``ValueError`` when the effective set violates the H3 reference-to-video
    limits or has no visual reference, including when the scene inherits a
    shared set that has no visual reference.
    """
    if scene is None:
        return _normalize_sequence_references(
            input_images=images,
            input_videos=videos,
            input_audios=audios,
            input_video=None,
            input_audio=None,
        )
    # A legacy singular alias is a per-scene override for that kind too: the
    # sequence-level list is inherited only when neither the plural list nor the
    # singular alias was supplied. Otherwise a singular-only video/audio field
    # would inherit the shared list and append to it.
    inherit_videos = scene.input_videos is None and not scene.input_video
    inherit_audios = scene.input_audios is None and not scene.input_audio
    return _normalize_sequence_references(
        input_images=images if scene.input_images is None else scene.input_images,
        input_videos=videos if inherit_videos else (scene.input_videos or []),
        input_audios=audios if inherit_audios else (scene.input_audios or []),
        input_video=scene.input_video,
        input_audio=scene.input_audio,
    )


def validate_h3_sequence_request(
    req: H3SequenceRequest,
) -> Tuple[list[str], list[str], list[str], list[dict[str, Any]]]:
    """Validate shared references and scenes; return refs + normalized scenes."""
    cfg = get_h3_config()
    if len(req.scenes) < cfg.min_scenes:
        raise ValueError(
            f"An H3 sequence needs at least {cfg.min_scenes} scenes "
            f"(got {len(req.scenes)})"
        )
    if len(req.scenes) > cfg.max_scenes:
        raise ValueError(
            f"An H3 sequence accepts at most {cfg.max_scenes} scenes "
            f"(got {len(req.scenes)})"
        )
    if req.adapter_hint not in H3_SEQUENCE_ADAPTERS:
        raise ValueError(
            "adapter_hint must be one of: " + ", ".join(sorted(H3_SEQUENCE_ADAPTERS))
        )

    empty = [
        idx + 1 for idx, scene in enumerate(req.scenes) if not scene.prompt.strip()
    ]
    if empty:
        raise ValueError(
            "Every scene needs a prompt (empty scene(s): "
            + ", ".join(str(i) for i in empty)
            + ")"
        )

    images, videos, audios = _normalize_sequence_references(
        input_images=req.input_images,
        input_videos=req.input_videos,
        input_audios=req.input_audios,
        input_video=req.input_video,
        input_audio=req.input_audio,
        require_visual=False,
    )
    request_bytes = _encoded_reference_bytes(images, videos, audios)
    for idx, scene in enumerate(req.scenes):
        try:
            resolve_h3_sequence_scene_references(scene, images, videos, audios)
        except ValueError as exc:
            raise ValueError(f"Scene {idx + 1}: {exc}") from exc
        request_bytes += _scene_supplied_reference_bytes(scene)
        if request_bytes > cfg.max_reference_total_bytes:
            raise ValueError(
                "H3 sequence reference media is too large: "
                f"{request_bytes / (1024 * 1024):.1f} MB of encoded data exceeds "
                f"the {cfg.max_reference_total_bytes / (1024 * 1024):.0f} MB "
                "request limit across the shared and per-scene references"
            )

    scenes = [
        {
            "index": idx,
            "prompt": scene.prompt.strip(),
            "duration_seconds": float(scene.duration_seconds),
            "frames": snap_h3_frames(scene.duration_seconds),
            "loras": [lora.model_dump(exclude_none=True) for lora in scene.loras]
            if scene.loras is not None
            else None,
            "status": "pending",
            "prompt_id": None,
            "error": None,
            "result": None,
            "started_at": None,
            "completed_at": None,
            "generation_seconds": None,
            "continue_from_previous_frame": None
            if idx == 0
            else scene.continue_from_previous_frame,
            "guide_from_previous_scene": False,
        }
        for idx, scene in enumerate(req.scenes)
    ]
    return images, videos, audios, scenes


def new_sequence_state(
    *,
    sequence_id: str,
    user_id: str,
    req: H3SequenceRequest,
    scenes: list[dict[str, Any]],
) -> dict[str, Any]:
    """Build the persisted, media-free sequence record."""
    now = _utcnow_iso()
    total_frames = sum(scene["frames"] for scene in scenes)
    return {
        "sequence_id": sequence_id,
        "user_id": user_id,
        "status": "queued",
        "adapter_hint": req.adapter_hint,
        "aspect_ratio": req.aspect_ratio,
        "megapixels": req.megapixels,
        "quality_mode": req.quality_mode,
        "steps": req.steps,
        "seed": req.seed,
        "model_variant": req.model_variant,
        "compute_target": "cloud"
        if req.adapter_hint == "minimax-h3-cloud-r2v"
        else "local",
        "scene_count": len(scenes),
        "scenes": scenes,
        "loras": [lora.model_dump(exclude_none=True) for lora in req.loras],
        "current_scene": 0,
        "continue_from_previous_frame": req.continue_from_previous_frame,
        "progress": {
            "completed_scenes": 0,
            "total_scenes": len(scenes),
            "completed_duration_seconds": 0.0,
            "total_duration_seconds": round(
                sum(scene["duration_seconds"] for scene in scenes), 2
            ),
            "total_frames": total_frames,
        },
        "credits_used": 0,
        "result": None,
        "error": None,
        "created_at": now,
        "updated_at": now,
    }


def find_ffmpeg_binary() -> str:
    """Resolve an ffmpeg executable without hardcoding host paths."""
    env = os.getenv("FFMPEG_BINARY") or os.getenv("FFMPEG_PATH")
    if env:
        candidate = Path(env).expanduser()
        if candidate.is_file() and os.access(candidate, os.X_OK):
            return str(candidate)
        raise RuntimeError(f"FFMPEG_BINARY does not point to an executable file: {env}")

    which = shutil.which("ffmpeg")
    if which:
        return which

    try:
        import imageio_ffmpeg

        exe = imageio_ffmpeg.get_ffmpeg_exe()
        if exe and Path(exe).is_file() and os.access(exe, os.X_OK):
            return exe
    except Exception:
        # imageio-ffmpeg is optional here; the explicit error below names both
        # ways to provide ffmpeg when the dependency is missing or broken.
        pass
    raise RuntimeError(
        "ffmpeg is not available; install the imageio-ffmpeg dependency "
        "or set FFMPEG_BINARY"
    )


def stitch_videos(
    input_paths: list[str | Path],
    output_path: str | Path,
    *,
    ffmpeg_bin: Optional[str] = None,
    timeout_seconds: int = 1800,
) -> Path:
    """Concatenate clips with ffmpeg, re-encoding for reliable audio/video sync."""
    if len(input_paths) < 2:
        raise ValueError("Stitching requires at least two clips")
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    concat_list = output.with_suffix(".concat.txt")
    with open(concat_list, "w", encoding="utf-8") as handle:
        for path in input_paths:
            absolute = str(Path(path).resolve()).replace("'", "'\\''")
            handle.write(f"file '{absolute}'\n")

    executable = ffmpeg_bin or find_ffmpeg_binary()
    command = [
        executable,
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-f",
        "concat",
        "-safe",
        "0",
        "-i",
        str(concat_list),
        "-c:v",
        "libx264",
        "-preset",
        "veryfast",
        "-crf",
        "18",
        "-pix_fmt",
        "yuv420p",
        "-c:a",
        "aac",
        "-b:a",
        "192k",
        "-movflags",
        "+faststart",
        str(output),
    ]
    try:
        process = subprocess.run(
            command,
            capture_output=True,
            text=True,
            timeout=timeout_seconds,
            check=False,
        )
    except subprocess.TimeoutExpired as exc:
        raise RuntimeError(
            f"ffmpeg stitching timed out after {timeout_seconds}s"
        ) from exc
    if process.returncode != 0:
        detail = (process.stderr or "").strip()[-1200:]
        raise RuntimeError(f"ffmpeg stitching failed: {detail}")
    if not output.exists() or output.stat().st_size == 0:
        raise RuntimeError("ffmpeg produced no output file")
    return output


def _utcnow_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


_ACTIVE_STATUSES = {"queued", "running", "stitching"}


def _parse_iso_utc(value: Any) -> Optional[datetime]:
    """Parse an ISO timestamp into an aware UTC datetime, or return None."""
    if not isinstance(value, str) or not value.strip():
        return None
    text = value.strip()
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    try:
        parsed = datetime.fromisoformat(text)
    except (TypeError, ValueError):
        return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc)


def sequence_eta(
    state: dict[str, Any], *, now: Optional[datetime] = None
) -> dict[str, Any]:
    """Compute a dynamic ETA for a sequence from recorded scene timings.

    The estimate is derived from the seconds-per-frame rate of completed
    scenes and the remaining frames of pending/queued/running scenes. Elapsed
    time already spent on a started scene is subtracted (clamped at zero).
    Stitching time is not estimated. Old states without timing fields simply
    report an unavailable estimate.
    """
    current = now or datetime.now(timezone.utc)
    if current.tzinfo is None:
        current = current.replace(tzinfo=timezone.utc)
    else:
        current = current.astimezone(timezone.utc)

    status = str(state.get("status") or "")
    raw_scenes = state.get("scenes") or []
    scenes = (
        [scene for scene in raw_scenes if isinstance(scene, dict)]
        if isinstance(raw_scenes, list)
        else []
    )

    remaining_scenes = [
        scene
        for scene in scenes
        if scene.get("status") in {"pending", "queued", "running"}
    ]

    samples: list[tuple[float, float]] = []
    for scene in scenes:
        if scene.get("status") != "completed":
            continue
        seconds = scene.get("generation_seconds")
        frames = scene.get("frames")
        if isinstance(seconds, bool) or not isinstance(seconds, (int, float)):
            continue
        if isinstance(frames, bool) or not isinstance(frames, (int, float)):
            continue
        if seconds <= 0 or frames <= 0:
            continue
        samples.append((float(seconds), float(frames)))

    if status == "completed":
        phase = "completed"
    elif status in {"queued", "running"}:
        phase = "generating" if samples else "waiting"
    elif status == "stitching":
        phase = "stitching"
    else:
        phase = "failed"

    eta: dict[str, Any] = {
        "available": False,
        "phase": phase,
        "estimated_remaining_seconds": None,
        "estimated_completion_at": None,
        "completed_scene_samples": len(samples),
        "scenes_remaining": len(remaining_scenes),
    }

    if status not in {"queued", "running"} or not samples or not remaining_scenes:
        return eta

    total_sample_frames = sum(frames for _, frames in samples)
    if total_sample_frames <= 0:
        return eta
    seconds_per_frame = sum(seconds for seconds, _ in samples) / total_sample_frames

    total = 0.0
    for scene in remaining_scenes:
        frames = scene.get("frames")
        if (
            isinstance(frames, (int, float))
            and not isinstance(frames, bool)
            and frames > 0
        ):
            estimate = float(frames) * seconds_per_frame
        else:
            estimate = 0.0
        started = _parse_iso_utc(scene.get("started_at"))
        if started is not None:
            elapsed = max(0.0, (current - started).total_seconds())
            estimate = max(0.0, estimate - elapsed)
        total += estimate

    total = max(0.0, total)
    eta["available"] = True
    eta["estimated_remaining_seconds"] = round(total, 1)
    eta["estimated_completion_at"] = (current + timedelta(seconds=total)).isoformat()
    return eta


def extract_last_frame_data_url(
    video_bytes: bytes,
    *,
    ffmpeg_bin: Optional[str] = None,
    timeout_seconds: int = 120,
) -> str:
    """Extract a video's final frame as a PNG data URL.

    ``-sseof -1`` plus ``reverse`` + one frame is the verified way to reach
    the true last frame (a small ``-sseof`` window lands one frame early).
    """
    if not video_bytes:
        raise RuntimeError("Cannot extract the last frame of an empty video")
    executable = ffmpeg_bin or find_ffmpeg_binary()
    with tempfile.TemporaryDirectory(prefix="h3_last_frame_") as tempdir:
        video_path = Path(tempdir) / "scene.mp4"
        video_path.write_bytes(video_bytes)
        command = [
            executable,
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-sseof",
            "-1",
            "-i",
            str(video_path),
            "-vf",
            "reverse",
            "-frames:v",
            "1",
            "-f",
            "image2pipe",
            "-vcodec",
            "png",
            "-",
        ]
        try:
            process = subprocess.run(
                command,
                capture_output=True,
                timeout=timeout_seconds,
                check=False,
            )
        except subprocess.TimeoutExpired as exc:
            raise RuntimeError(
                f"ffmpeg last-frame extraction timed out after {timeout_seconds}s"
            ) from exc
    if process.returncode != 0:
        detail = (
            (process.stderr or b"").decode("utf-8", errors="replace").strip()[-1200:]
        )
        raise RuntimeError(f"ffmpeg last-frame extraction failed: {detail}")
    if not process.stdout:
        raise RuntimeError("ffmpeg last-frame extraction produced no frame")
    encoded = base64.b64encode(process.stdout).decode("ascii")
    return f"data:image/png;base64,{encoded}"


class H3SequenceStore:
    """In-memory sequence state persisted as a small JSON file.

    Base64 reference media is deliberately never written here. On startup a
    sequence that was still active is marked failed: its submitted scene jobs
    may still finish and appear in the user's media, but the orchestrator that
    would stitch them is gone.
    """

    def __init__(self, state_file: str | Path, max_jobs: int | None = None) -> None:
        self.state_file = Path(state_file)
        if max_jobs is None:
            max_jobs = get_h3_config().sequence_max_jobs
        self.max_jobs = max(1, max_jobs)
        self._jobs: dict[str, dict[str, Any]] = {}
        self._lock = threading.RLock()
        self.load()

    def load(self) -> None:
        with self._lock:
            if not self.state_file.exists():
                return
            try:
                payload = json.loads(self.state_file.read_text(encoding="utf-8"))
            except Exception as exc:
                logger.warning(f"⚠️ Could not read H3 sequence state: {exc}")
                return
            jobs = payload.get("jobs") if isinstance(payload, dict) else None
            if not isinstance(jobs, dict):
                return
            changed = False
            for sequence_id, job in jobs.items():
                if not isinstance(job, dict):
                    continue
                if job.get("status") in _ACTIVE_STATUSES:
                    job["status"] = "failed"
                    job["error"] = (
                        "Backend restarted before the sequence completed; "
                        "completed scene clips remain in your media."
                    )
                    for scene in job.get("scenes", []):
                        if scene.get("status") in {"queued", "running"}:
                            scene["status"] = "failed"
                            scene["error"] = "Sequence interrupted by a backend restart"
                        elif scene.get("status") == "pending":
                            scene["status"] = "cancelled"
                            scene["error"] = "Sequence interrupted by a backend restart"
                    job["updated_at"] = _utcnow_iso()
                    changed = True
                self._jobs[sequence_id] = job
            self._prune_locked()
            if changed:
                self._persist_locked()

    def _persist_locked(self) -> None:
        self.state_file.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.state_file.with_suffix(self.state_file.suffix + ".tmp")
        payload = {"version": 1, "jobs": self._jobs}
        tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        os.replace(tmp, self.state_file)

    def _prune_locked(self) -> None:
        if len(self._jobs) <= self.max_jobs:
            return
        active = [
            (sid, job)
            for sid, job in self._jobs.items()
            if job.get("status") in _ACTIVE_STATUSES
        ]
        finished = [
            (sid, job)
            for sid, job in self._jobs.items()
            if job.get("status") not in _ACTIVE_STATUSES
        ]
        finished.sort(key=lambda item: item[1].get("updated_at", ""), reverse=True)
        # Active records are never dropped, even when they already fill or
        # exceed the cap. Clamp the slice bound so a negative index cannot
        # keep extra finished jobs from the tail.
        keep = dict(active + finished[: max(0, self.max_jobs - len(active))])
        self._jobs = keep

    def create(self, state: dict[str, Any]) -> None:
        with self._lock:
            self._jobs[state["sequence_id"]] = copy.deepcopy(state)
            self._prune_locked()
            self._persist_locked()

    def create_if_no_active(self, state: dict[str, Any]) -> Optional[dict[str, Any]]:
        """Atomically add *state* unless its user already has an active sequence.

        Returns the existing active record when the guard fires, otherwise
        ``None`` after persisting the new state.
        """
        with self._lock:
            for job in self._jobs.values():
                if (
                    job.get("user_id") == state.get("user_id")
                    and job.get("status") in _ACTIVE_STATUSES
                ):
                    return copy.deepcopy(job)
            self._jobs[state["sequence_id"]] = copy.deepcopy(state)
            self._prune_locked()
            self._persist_locked()
            return None

    def get(
        self, sequence_id: str, user_id: Optional[str] = None
    ) -> Optional[dict[str, Any]]:
        with self._lock:
            job = self._jobs.get(sequence_id)
            if job is None:
                return None
            if user_id is not None and job.get("user_id") != user_id:
                return None
            return copy.deepcopy(job)

    def update(
        self,
        sequence_id: str,
        *,
        mutator: Optional[Any] = None,
        **fields: Any,
    ) -> Optional[dict[str, Any]]:
        with self._lock:
            job = self._jobs.get(sequence_id)
            if job is None:
                return None
            if mutator is not None:
                mutator(job)
            job.update(fields)
            job["updated_at"] = _utcnow_iso()
            self._persist_locked()
            return copy.deepcopy(job)

    def active_for_user(self, user_id: str) -> Optional[dict[str, Any]]:
        with self._lock:
            for job in self._jobs.values():
                if (
                    job.get("user_id") == user_id
                    and job.get("status") in _ACTIVE_STATUSES
                ):
                    return copy.deepcopy(job)
        return None

    def list_for_user(self, user_id: str, limit: int = 20) -> list[dict[str, Any]]:
        with self._lock:
            jobs = [
                copy.deepcopy(job)
                for job in self._jobs.values()
                if job.get("user_id") == user_id
            ]
        jobs.sort(key=lambda job: job.get("created_at", ""), reverse=True)
        return jobs[:limit]
