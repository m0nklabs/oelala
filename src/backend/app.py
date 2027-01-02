#!/usr/bin/env python3
"""
Oelala Web Interface Backend
FastAPI application for AI Video Generation Pipeline
"""

import io
import html as html_lib
import math
import ipaddress
import os
import posixpath
import socket
import sys
import time

# Load environment variables from .env file BEFORE any other imports
# This must happen early so other modules get the env vars
from pathlib import Path
from types import SimpleNamespace

from dotenv import load_dotenv


def resolve_env_file() -> Path:
    """Return the ``.env`` file this checkout should load.

    ``OELALA_ENV_FILE`` wins when set. Otherwise the file sits at the root of the checkout
    this module belongs to (``<repo>/.env``), derived from ``__file__`` — so a worktree or a
    second clone reads *its own* configuration instead of inheriting another deployment's.
    No absolute host path is baked in (AGENTS.md rule 6).

    This duplicates the root derivation in ``project_paths.checkout_root()`` on purpose: the
    env file has to be loaded before the ``sys.path`` setup below, and importing
    ``project_paths`` here would also break the ``src.backend.app`` package-import mode.
    ``tests/test_env_file_resolution.py`` asserts the two stay identical, so the duplication
    cannot drift silently.
    """
    override = os.getenv("OELALA_ENV_FILE")
    if override:
        return Path(override).expanduser()
    return Path(__file__).resolve().parents[2] / ".env"


_ENV_FILE = resolve_env_file()
if _ENV_FILE.is_file():
    load_dotenv(dotenv_path=str(_ENV_FILE))
elif os.getenv("OELALA_ENV_FILE"):
    # An explicit override that does not exist is a configuration mistake worth saying out
    # loud; the implicit default is allowed to be absent.
    print(
        f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] ⚠️  "
        f"OELALA_ENV_FILE points to a missing file: {_ENV_FILE}"
    )

# ── Sentry SDK (must init before FastAPI) ────────────────────────────
import sentry_sdk
from sentry_sdk.integrations.fastapi import FastApiIntegration
from sentry_sdk.integrations.starlette import StarletteIntegration
from sentry_sdk.integrations.logging import LoggingIntegration

_sentry_dsn = os.getenv("SENTRY_DSN", "")
if _sentry_dsn:
    sentry_sdk.init(
        dsn=_sentry_dsn,
        environment=os.getenv("SENTRY_ENVIRONMENT", "production"),
        traces_sample_rate=float(os.getenv("SENTRY_TRACES_SAMPLE_RATE", "0.2")),
        profiles_sample_rate=float(os.getenv("SENTRY_PROFILES_SAMPLE_RATE", "0.1")),
        send_default_pii=False,
        integrations=[
            FastApiIntegration(transaction_style="endpoint"),
            StarletteIntegration(transaction_style="endpoint"),
            LoggingIntegration(level=None, event_level="ERROR"),
        ],
        # Filter out health check noise
        before_send_transaction=lambda event, hint: (
            None if event.get("transaction") in ("/health", "/health/") else event
        ),
    )
    print(
        f"✅ Sentry initialized (env={os.getenv('SENTRY_ENVIRONMENT', 'production')})"
    )
else:
    print("ℹ️  Sentry disabled (SENTRY_DSN not set)")

import uvicorn
import threading
import asyncio
from fastapi import (
    FastAPI,
    File,
    UploadFile,
    Form,
    HTTPException,
    WebSocket,
    WebSocketDisconnect,
    Depends,
    Request,
    Query,
)
from fastapi.responses import (
    FileResponse,
    JSONResponse,
    StreamingResponse,
    HTMLResponse,
    Response,
)
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware
from typing import Any, List, Optional
import httpx
import shutil
from pathlib import Path
import logging
from datetime import datetime, timezone
import json
import re
from urllib.parse import quote, unquote, urlparse
from collections import deque
import uuid
from PIL import Image
from PIL.PngImagePlugin import PngInfo

# Add current directory to Python path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

import project_paths as paths  # noqa: E402  (needs the path setup above)

sys.path.append(str(paths.checkout_root()))  # Add oelala root directory

import ai_settings  # noqa: E402  (shared Guardian model defaults)

# Request IDs + /v2 structured error envelopes (issue #480)
from request_ids import install_request_id_support  # noqa: E402

# Authentication
from auth import (
    get_current_user,
    get_optional_user,
    User,
    decode_jwt_with_secret,
    decode_jwt_with_jwks,
)

# Storage client for user media (MinIO-backed)
from storage_client import get_client as get_storage_client
from storage_utils import parse_range_header, format_last_modified, ALLOWED_ORIGINS
from minio.error import S3Error

# MediaService for MinIO + Supabase integration (async client)
from media_service import MediaService, MediaRecord

# Generation artifact storage (workflow, settings, logs per generation)
from gen_artifacts import (
    save_gen_start_artifacts,
    save_gen_logs,
    format_comfyui_history_log,
)

# Credits system
from credits_api import (
    router as credits_router,
    stripe_router,
    check_credits,
    deduct_credits,
)
from credits import get_credit_manager

# Gallery system
from gallery_api import router as gallery_router

# Profile system
from profile_api import router as profile_router

# Admin system
from admin_api import router as admin_router, check_admin

# LoRA browser
from lora_api import router as lora_router

# Webhooks system
from webhooks_api import router as webhooks_router

# Content moderation
from moderation_api import (
    public_router as moderation_public_router,
    admin_router as moderation_admin_router,
)
from webhook_service import webhook_service

# Face swap / face profile service (insightface-based, no ComfyUI)
try:
    import face_service

    print("✅ face_service imported successfully")
except ImportError as e:
    print(f"⚠️ face_service import failed (insightface not available?): {e}")
    face_service = None

try:
    import face_train_service

    print("✅ face_train_service imported successfully")
except ImportError as e:
    print(f"⚠️ face_train_service import failed: {e}")
    face_train_service = None

# ComfyUI Client for all image/video generation
try:
    from src.backend.comfyui_client import (
        ComfyUIClient,
        get_comfyui_client,
    )

    print("✅ ComfyUIClient imported successfully")
except ImportError as e:
    print(f"❌ Failed to import ComfyUIClient: {e}")
    ComfyUIClient = None
    get_comfyui_client = None

# WebSocket progress tracking
try:
    from websocket_handler import ws_manager
    from job_queue import job_queue_manager
    from comfyui_progress_monitor import progress_monitor

    print("✅ WebSocket progress modules imported successfully")
except ImportError as e:
    print(f"❌ Failed to import WebSocket progress modules: {e}")
    ws_manager = None
    job_queue_manager = None
    progress_monitor = None

# LLM prompt enhancement queue
try:
    from llm_queue import llm_queue_manager

    print("✅ LLM queue manager imported successfully")
except ImportError as e:
    print(f"❌ Failed to import LLM queue manager: {e}")
    llm_queue_manager = None

# RunPod Serverless client for cloud GPU offloading
try:
    from runpod_client import get_runpod_client, RunPodJobStatus

    _runpod = get_runpod_client()
    if _runpod.is_available():
        print("✅ RunPod client initialized (cloud GPU available)")
    else:
        print("⚠️ RunPod client: no API key (cloud GPU disabled)")
        _runpod = None
except ImportError as e:
    print(f"⚠️ RunPod client not available: {e}")
    _runpod = None
    RunPodJobStatus = None

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def resolve_yt_dlp() -> str:
    """Return the yt-dlp executable to run.

    ``YT_DLP_PATH`` wins when set, then whatever is on ``PATH``, then the binary next to the
    interpreter running this backend — which is the right guess for a virtualenv deployment and
    stops naming one specific venv that a rebuild would rename (AGENTS.md rule 6).
    """
    override = os.getenv("YT_DLP_PATH")
    if override:
        return override
    found = shutil.which("yt-dlp")
    if found:
        return found
    return str(Path(sys.executable).parent / "yt-dlp")


def _strip_think_tags(text: str) -> str:
    """Strip <think>...</think> reasoning blocks from LLM output.
    Handles both closed and unclosed <think> tags.
    If the ENTIRE content is inside think tags, extract it rather than deleting everything."""
    if not text or not text.strip():
        return text
    # First strip closed tags
    stripped = re.sub(r"<think>[\s\S]*?</think>", "", text)
    # Then strip unclosed <think> (tag to end of string)
    stripped = re.sub(r"<think>[\s\S]*$", "", stripped)
    stripped = stripped.strip()
    # If stripping removed everything but original had content, the actual
    # content might have been INSIDE the think tags — extract it
    if not stripped and len(text) > 20:
        # Try extracting JSON from inside the think tags
        inner = re.sub(r"</?think>", "", text).strip()
        if inner:
            return inner
    return stripped


# ─── Wire face_train_service into WebSocket progress broadcasts ──────────────
if face_train_service and ws_manager:
    import asyncio as _asyncio

    def _training_progress_callback(job_id: str, event: str, data: dict):
        """Bridge face training thread events to async WebSocket broadcasts."""
        prompt_id = f"train_{job_id}"
        try:
            loop = _asyncio.get_event_loop()
        except RuntimeError:
            return  # No event loop available

        payload = {"job_id": job_id, "prompt_id": prompt_id, "status": event, **data}
        if event == "started":
            payload["status"] = "running"
        elif event == "progress":
            payload["status"] = "running"
        # "completed" and "failed" map directly

        coro = ws_manager.broadcast_to_all("training_update", payload)
        _asyncio.run_coroutine_threadsafe(coro, loop)

    face_train_service.set_progress_callback(_training_progress_callback)
    print("✅ face_train_service wired to WebSocket broadcasts")

# Log Buffer for UI
log_buffer = deque(maxlen=1000)  # Increased buffer size for shell output
progress_store = {}  # job_id -> {progress, status, message, updated_at}
ticker_store = {}  # job_id -> threading.Event to stop ticker

# WebSocket connections for live log streaming
log_subscribers: set[WebSocket] = set()

# Global debug switch for verbose backend traces
DEBUG_ENABLED = os.getenv("OELALA_DEBUG", "0") == "1"

# WebSocket and polling configuration
WEBSOCKET_AUTH_TIMEOUT = 5.0  # seconds - timeout for WebSocket authentication
QUEUE_POLLING_INTERVAL = 2.0  # seconds - interval for ComfyUI queue polling

# Global MediaService instance (initialized lazily)
_media_service: Optional[MediaService] = None


def get_media_service() -> MediaService:
    """Get or create the global MediaService instance."""
    global _media_service
    if _media_service is None:
        _media_service = MediaService()
        logger.info("🗄️ MediaService initialized")
    return _media_service


def debug_log(message: str):
    """Emit debug logs when DEBUG_ENABLED is true."""
    if DEBUG_ENABLED:
        logger.info(f"🐛 {message}")


def start_progress_ticker(
    job_id: str, step: int = 5, interval: float = 2.0, ceiling: int = 95
):
    """Start a background ticker that nudges progress up to a ceiling while job is running."""
    debug_log(f"🔍 starting progress ticker for job {job_id}")
    stop_event = threading.Event()
    ticker_store[job_id] = stop_event

    def _tick():
        while not stop_event.is_set():
            record = progress_store.get(job_id)
            if not record or record.get("status") != "running":
                break
            pct = min(ceiling, record.get("progress", 0) + step)
            progress_store[job_id] = {
                **record,
                "progress": pct,
                "updated_at": datetime.now().isoformat(),
            }
            stop_event.wait(interval)
        debug_log(f"✅ progress ticker finished for job {job_id}")
        ticker_store.pop(job_id, None)

    threading.Thread(target=_tick, daemon=True).start()


def stop_progress_ticker(job_id: str):
    """Stop and clean up ticker for a job."""
    event = ticker_store.pop(job_id, None)
    if event:
        debug_log(f"⚠️ stopping progress ticker for job {job_id}")
        event.set()
    else:
        debug_log(f"⚠️ no active ticker found for job {job_id}")


def inject_png_workflow_metadata(
    image_path: str, workflow: dict, prompt_params: dict
) -> bool:
    """
    Inject ComfyUI-compatible workflow metadata into a PNG file.
    This allows ComfyUI to read the workflow when opening the image.
    Preserves existing T2I prompt metadata if present.

    Args:
        image_path: Path to the PNG file
        workflow: The ComfyUI API workflow dict
        prompt_params: Additional prompt parameters for reference

    Returns:
        True if successful, False otherwise
    """
    try:
        img = Image.open(image_path)

        # Check for existing metadata (e.g., T2I prompt from original image)
        existing_info = img.info if hasattr(img, "info") else {}

        # Try to extract original T2I prompt from existing workflow
        original_t2i_prompt = None
        if "prompt" in existing_info:
            try:
                existing_wf = json.loads(existing_info["prompt"])
                for node_id, node in existing_wf.items():
                    if isinstance(node, dict):
                        inputs = node.get("inputs", {})
                        # CLIPTextEncode has long T2I prompts
                        if "text" in inputs and isinstance(inputs["text"], str):
                            text = inputs["text"]
                            if len(text) > 50:  # Long prompts are likely T2I
                                original_t2i_prompt = text
                                break
            except json.JSONDecodeError as e:
                logger.debug(
                    f"🐛 Failed to decode existing prompt metadata as JSON: {e}"
                )

        # Create PNG metadata
        metadata = PngInfo()

        # ComfyUI expects 'prompt' to contain the API workflow
        metadata.add_text("prompt", json.dumps(workflow))

        # Add extra info for reference
        metadata.add_text(
            "workflow", json.dumps(workflow)
        )  # Some versions look for this

        # Preserve original T2I prompt if we found one
        if original_t2i_prompt:
            prompt_params = dict(prompt_params)  # Don't modify original
            prompt_params["original_t2i_prompt"] = original_t2i_prompt
            logger.info(
                f"📝 Preserved original T2I prompt ({len(original_t2i_prompt)} chars)"
            )

        metadata.add_text("oelala_params", json.dumps(prompt_params))

        # Save with metadata
        img.save(image_path, pnginfo=metadata)
        logger.info(f"📝 Injected workflow metadata into {image_path}")
        return True
    except Exception as e:
        logger.warning(f"⚠️ Failed to inject PNG metadata: {e}")
        return False


async def broadcast_log(log_entry: dict):
    """Broadcast a log entry to all WebSocket subscribers"""
    if not log_subscribers:
        return
    message = json.dumps(log_entry)
    disconnected = set()
    for ws in set(log_subscribers):
        try:
            await ws.send_text(message)
        except Exception:
            disconnected.add(ws)
    log_subscribers.difference_update(disconnected)


class BufferHandler(logging.Handler):
    def emit(self, record):
        try:
            msg = self.format(record)
            log_entry = {
                "timestamp": datetime.now().isoformat(),
                "level": record.levelname,
                "message": msg,
            }
            log_buffer.append(log_entry)
            # Queue broadcast to WebSocket subscribers
            if log_subscribers:
                try:
                    asyncio.get_event_loop().create_task(broadcast_log(log_entry))
                except RuntimeError:
                    pass  # No event loop available (startup phase)
        except Exception:
            self.handleError(record)


# Capture Stdout/Stderr for Shell Output (tqdm, print, etc)
class StreamToBuffer:
    """Proxy stream that mirrors output and stores human-readable lines in log_buffer."""

    def __init__(self, original_stream, level="INFO"):
        self.original_stream = original_stream
        self.level = level

    def write(self, message):
        try:
            # Write to original stream first
            self.original_stream.write(message)
            self.original_stream.flush()

            # Filter out empty newlines or carriage returns that are just moving cursor
            if message and message.strip():
                # Clean up tqdm's carriage returns for the web view
                clean_msg = message.replace("\r", "").strip()
                if clean_msg:
                    log_entry = {
                        "timestamp": datetime.now().isoformat(),
                        "level": self.level,
                        "message": clean_msg,
                    }
                    log_buffer.append(log_entry)
                    # Broadcast to WebSocket subscribers
                    if log_subscribers:
                        try:
                            asyncio.get_event_loop().create_task(
                                broadcast_log(log_entry)
                            )
                        except RuntimeError as exc:
                            # 🐛 Debug: ignore missing event loop when broadcasting logs
                            logging.debug(
                                "🐛 Failed to schedule log broadcast task: %s", exc
                            )
        except Exception:
            # If writing to buffer fails, don't crash the app
            pass

    def flush(self):
        try:
            self.original_stream.flush()
        except Exception:
            # Ignore flush errors to avoid crashing on non-critical I/O issues
            pass

    # Proxy common file-like attributes used by uvicorn/print/tqdm
    def isatty(self):
        return getattr(self.original_stream, "isatty", lambda: False)()

    @property
    def encoding(self):
        return getattr(self.original_stream, "encoding", "utf-8")

    def fileno(self):
        return getattr(self.original_stream, "fileno", lambda: -1)()

    def writelines(self, lines):
        for line in lines:
            self.write(line)


# Redirect sys.stdout and sys.stderr
sys.stdout = StreamToBuffer(sys.stdout, "INFO")
sys.stderr = StreamToBuffer(
    sys.stderr, "SHELL"
)  # Use SHELL level for stderr (tqdm usually goes here)

# Add buffer handler to root logger only (module loggers propagate by default)
buffer_handler = BufferHandler()
buffer_handler.setFormatter(
    logging.Formatter("%(asctime)s - %(levelname)s - %(message)s")
)
logging.getLogger().addHandler(buffer_handler)

# Attach to common libraries used by the generators so their INFO logs appear
for noisy_logger in ["diffusers", "transformers", "accelerate"]:
    logging.getLogger(noisy_logger).setLevel(logging.INFO)
    logging.getLogger(noisy_logger).addHandler(buffer_handler)

# Create FastAPI app
app = FastAPI(
    title="Oelala AI Video Generator",
    description="AI-powered image, video and audio generation",
    version="1.0.10",
)

# CRITICAL: Add CORS middleware FIRST, before any mounts or routes
# NOTE: allow_origins=["*"] + allow_credentials=True is INVALID per CORS spec.
# Starlette returns 'Access-Control-Allow-Origin: *' on non-preflight requests,
# which browsers reject when credentials/Authorization headers are sent.
# Must list specific origins for credentialed requests to work.
# ALLOWED_ORIGINS is imported from storage_utils (single source of truth).
app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
    expose_headers=["*"],
)


# Cache control middleware — sets appropriate headers based on path
@app.middleware("http")
async def cache_control_middleware(request, call_next):
    response = await call_next(request)
    path = request.url.path

    # Skip if Cache-Control already set (e.g. by endpoint)
    if "cache-control" not in response.headers:
        if path.startswith("/avatars/"):
            # Avatars can change — cache 1 day
            response.headers["Cache-Control"] = "public, max-age=86400"
        elif path.startswith("/comfyui-output/"):
            # Immutable generated content
            response.headers["Cache-Control"] = "public, max-age=31536000, immutable"
        elif path.startswith("/static/assets/"):
            # Vite hashed assets — immutable
            response.headers["Cache-Control"] = "public, max-age=31536000, immutable"
        elif path.startswith("/static/"):
            # Non-hashed static (index.html etc) — revalidate
            response.headers["Cache-Control"] = "no-cache"
        elif path.startswith("/api/loras") and request.method == "GET":
            # LoRA list changes rarely
            response.headers["Cache-Control"] = (
                "public, s-maxage=300, stale-while-revalidate=600"
            )
        elif path.startswith("/api/gallery") and request.method == "GET":
            # Gallery listings — short CDN cache
            response.headers["Cache-Control"] = (
                "public, s-maxage=60, stale-while-revalidate=300"
            )
        elif request.method in ("POST", "PUT", "DELETE", "PATCH"):
            response.headers["Cache-Control"] = "private, no-store"

    # Ensure Vary header for compressed content
    if "Vary" not in response.headers:
        response.headers["Vary"] = "Accept-Encoding"

    return response


# ── Request timing & metrics middleware ──────────────────────────────
# Tracks request counts, latencies, and error rates per endpoint.
# Stored in-memory; exposed via /api/admin/metrics.
from collections import Counter

_request_metrics = {
    "total_requests": 0,
    "total_errors": 0,  # 5xx responses
    "status_counts": Counter(),  # status code → count
    "endpoint_latencies": {},  # path → list of recent ms values (capped)
    "started_at": datetime.now().isoformat(),
}
_LATENCY_CAP = 200  # keep last N measurements per path


@app.middleware("http")
async def request_metrics_middleware(request: Request, call_next):
    start = time.perf_counter()
    try:
        response = await call_next(request)
    except Exception as exc:
        _request_metrics["total_requests"] += 1
        _request_metrics["total_errors"] += 1
        _request_metrics["status_counts"]["500"] += 1
        if _sentry_dsn:
            sentry_sdk.capture_exception(exc)
        raise
    elapsed_ms = round((time.perf_counter() - start) * 1000, 1)

    status = response.status_code
    _request_metrics["total_requests"] += 1
    _request_metrics["status_counts"][str(status)] += 1
    if status >= 500:
        _request_metrics["total_errors"] += 1

    # Track latency for API endpoints only (skip static files)
    path = request.url.path
    if path.startswith("/api/"):
        bucket = _request_metrics["endpoint_latencies"]
        if path not in bucket:
            bucket[path] = deque(maxlen=_LATENCY_CAP)
        bucket[path].append(elapsed_ms)

    # Header for debugging
    response.headers["X-Response-Time"] = f"{elapsed_ms}ms"
    return response


# Request-ID middleware + /v2 structured error envelope handlers
# Installed last so it wraps the other HTTP middlewares and stamps every
# response, including errors, with X-Request-ID.
install_request_id_support(app)


# API v1 router (programmatic access)
from api_v1 import router as api_v1_router

# API keys management router
from api_keys_management import router as api_keys_router

# Include API routers
app.include_router(api_v1_router)  # REST API v1 at /api/v1/*
app.include_router(api_keys_router)  # API key management at /api/keys/*
app.include_router(credits_router)
app.include_router(stripe_router)  # Stripe webhook at /api/stripe/webhook
app.include_router(gallery_router)
app.include_router(profile_router)  # User profiles at /api/profile/*
app.include_router(admin_router)  # Admin panel at /api/admin/*
app.include_router(lora_router)  # LoRA browser at /api/loras/*
app.include_router(webhooks_router)  # Webhooks at /webhooks/*
app.include_router(moderation_public_router)  # Content reports at /api/report/*
app.include_router(
    moderation_admin_router
)  # Admin moderation at /api/admin/moderation/*

# Tool profiles (per-user settings persistence)
from tool_profiles_api import router as tool_profiles_router

app.include_router(tool_profiles_router)  # Tool settings at /api/settings/*

# V2 Unified Generation API
from src.backend.generation.v2_api import router as v2_generation_router
from src.backend.generation.h3_config import H3Config, get_h3_config
from src.backend.generation.h3_sequence import (
    H3SequenceRequest,
    H3SequenceSceneRegenerateRequest,
    H3SequenceStore,
    extract_last_frame_data_url,
    find_ffmpeg_binary,
    new_sequence_state,
    normalize_h3_sequence_scene_references,
    resolve_h3_sequence_scene_references,
    sequence_eta,
    stitch_videos,
    validate_h3_sequence_request,
)

app.include_router(v2_generation_router)  # V2 generation at /v2/*

# Agent index (markdown) at /llms.txt
from llms_api import router as llms_router

app.include_router(llms_router)

# Create directories
# Both go through project_paths so a deployment can point them at persistent storage; the
# defaults are the historical /tmp locations (OELALA_UPLOAD_DIR / OELALA_GENERATED_DIR).
UPLOAD_DIR = paths.uploads_dir()
OUTPUT_DIR = paths.generated_dir()
FRONTEND_DIR = paths.frontend_dir()
COMFYUI_OUTPUT_DIR = paths.comfyui_output_dir()
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

SAFE_PATH_SEGMENT_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._@()+,= -]{0,254}$")
SAFE_EXTERNAL_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:-]{0,127}$")
MAX_STORAGE_KEY_LENGTH = 1024
MAX_METADATA_IMAGE_BYTES = 20 * 1024 * 1024
BLOCKED_METADATA_HOSTS = {"localhost", "localhost.localdomain"}
ALLOWED_USER_MEDIA_TYPES = {"images", "videos", "audio", "uploads"}
ALLOWED_YOUTUBE_HOSTS = {
    "youtube.com",
    "www.youtube.com",
    "m.youtube.com",
    "music.youtube.com",
    "youtube-nocookie.com",
    "www.youtube-nocookie.com",
    "youtu.be",
}


def _normalize_storage_key(key: str, *, allow_subdirectories: bool = True) -> str:
    """Normalize a MinIO object key and reject traversal or unsafe path segments."""
    raw_key = str(key or "")
    if (
        not raw_key
        or len(raw_key) > MAX_STORAGE_KEY_LENGTH
        or "\x00" in raw_key
        or "\\" in raw_key
        or raw_key.startswith("/")
    ):
        raise HTTPException(status_code=400, detail="Invalid file path")

    normalized = posixpath.normpath(raw_key)
    if normalized in ("", ".", "..") or normalized.startswith("../"):
        raise HTTPException(status_code=400, detail="Invalid file path")
    if not allow_subdirectories and "/" in normalized:
        raise HTTPException(status_code=400, detail="Invalid filename")

    segments = normalized.split("/")
    if any(segment in ("", ".", "..") for segment in segments):
        raise HTTPException(status_code=400, detail="Invalid file path")
    if any(not SAFE_PATH_SEGMENT_RE.fullmatch(segment) for segment in segments):
        raise HTTPException(status_code=400, detail="Invalid file path")

    return normalized


def _safe_filename(filename: str, *, default: str = "file") -> str:
    """Return a validated basename for user-facing file routes."""
    raw_name = str(filename or default).replace("\\", "/")
    basename = posixpath.basename(raw_name)
    return _normalize_storage_key(basename, allow_subdirectories=False)


def _delete_bucket_candidates(filename: str) -> list[str]:
    """Candidate storage keys for a legacy media-delete request, most specific first.

    Media-list items may carry pathed keys ("cloud-minimaxh3/file.mp4") while
    legacy callers send bare basenames; the stored object key includes the
    directory part, so the pathed key is tried first and the flat basename
    second. A path that fails validation falls back to the basename only.
    """
    flat = _safe_filename(filename)
    try:
        pathed = _normalize_storage_key(str(filename), allow_subdirectories=True)
    except HTTPException:
        pathed = None
    candidates: list[str] = []
    for candidate in (pathed, flat):
        if candidate and candidate not in candidates:
            candidates.append(candidate)
    return candidates


def _safe_child_path(base_dir: Path, filename: str) -> Path:
    """Resolve a validated filename under a fixed directory."""
    safe_name = _safe_filename(filename)
    base = base_dir.resolve()
    candidate = (base / safe_name).resolve()
    try:
        candidate.relative_to(base)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail="Invalid file path") from exc
    return candidate


def _find_existing_media_path(media_ref: str) -> Optional[str]:
    """Resolve an existing media reference under known local media roots."""
    ref = str(media_ref or "").strip()
    if not ref:
        return None

    parsed = urlparse(ref)
    ref_path = unquote(parsed.path if parsed.scheme in {"http", "https"} else ref)
    lower_ref_path = ref_path.lower()
    for prefix in ("/comfyui/output/", "comfyui/output/"):
        if lower_ref_path.startswith(prefix):
            relative = ref_path[len(prefix) :]
            normalized_rel = _normalize_storage_key(relative)
            base = COMFYUI_OUTPUT_DIR.resolve()
            candidate = (base / normalized_rel).resolve()
            try:
                candidate.relative_to(base)
            except ValueError as exc:
                raise HTTPException(
                    status_code=400, detail="Invalid media path"
                ) from exc
            return str(candidate) if candidate.exists() else None
    if ref_path.startswith(("/media/", "/generated/", "/uploads/")):
        ref_path = ref_path.lstrip("/")
    workspace_root = paths.checkout_root()
    allowed_roots = (
        OUTPUT_DIR.resolve(),
        COMFYUI_OUTPUT_DIR.resolve(),
        UPLOAD_DIR.resolve(),
        (workspace_root / "media").resolve(),
        (workspace_root / "generated").resolve(),
    )

    if Path(ref_path).is_absolute():
        candidate = Path(ref_path).resolve()
        for root in allowed_roots:
            try:
                candidate.relative_to(root)
                return str(candidate) if candidate.exists() else None
            except ValueError:
                continue
        raise HTTPException(status_code=400, detail="Invalid media path")

    normalized = _normalize_storage_key(ref_path)
    for prefix in ("media/", "generated/", "uploads/"):
        if normalized.startswith(prefix):
            candidate = (workspace_root / normalized).resolve()
            for root in allowed_roots:
                try:
                    candidate.relative_to(root)
                    return str(candidate) if candidate.exists() else None
                except ValueError:
                    continue
            raise HTTPException(status_code=400, detail="Invalid media path")

    safe_filename = _safe_filename(normalized)
    for search_dir in (OUTPUT_DIR, COMFYUI_OUTPUT_DIR, UPLOAD_DIR):
        candidate = _safe_child_path(search_dir, safe_filename)
        if candidate.exists():
            return str(candidate)
    return None


def _safe_user_media_type(media_type: str) -> str:
    """Validate a user media type path segment."""
    safe_type = _normalize_storage_key(media_type, allow_subdirectories=False)
    if safe_type not in ALLOWED_USER_MEDIA_TYPES:
        raise HTTPException(status_code=400, detail="Invalid media type")
    return safe_type


def _safe_external_id(value: str, label: str) -> str:
    """Validate an external service ID before using it as a URL path segment."""
    safe_value = str(value or "").strip()
    if not SAFE_EXTERNAL_ID_RE.fullmatch(safe_value):
        raise HTTPException(status_code=400, detail=f"Invalid {label}")
    return safe_value


def _validate_public_image_url(image_url: str) -> str:
    """Validate a user-provided image URL before server-side fetching."""
    url = str(image_url or "").strip()
    parsed = urlparse(url)
    if parsed.scheme not in {"http", "https"} or not parsed.hostname:
        raise HTTPException(status_code=400, detail="Invalid image URL")
    if parsed.username or parsed.password:
        raise HTTPException(status_code=400, detail="Invalid image URL")

    hostname = parsed.hostname.rstrip(".").lower()
    if hostname in BLOCKED_METADATA_HOSTS or hostname.endswith(".local"):
        raise HTTPException(status_code=400, detail="Image URL host is not allowed")

    try:
        addresses = socket.getaddrinfo(
            hostname,
            parsed.port or (443 if parsed.scheme == "https" else 80),
            type=socket.SOCK_STREAM,
        )
    except socket.gaierror as exc:
        raise HTTPException(
            status_code=400, detail="Image URL host is invalid"
        ) from exc

    for address in addresses:
        ip = ipaddress.ip_address(address[4][0])
        if (
            ip.is_private
            or ip.is_loopback
            or ip.is_link_local
            or ip.is_multicast
            or ip.is_reserved
            or ip.is_unspecified
        ):
            raise HTTPException(status_code=400, detail="Image URL host is not allowed")

    return url


def _validate_youtube_url(video_url: str) -> str:
    """Validate a YouTube URL before passing it to yt-dlp."""
    url = str(video_url or "").strip()
    parsed = urlparse(url)
    if parsed.scheme not in {"http", "https"} or not parsed.hostname:
        raise HTTPException(status_code=400, detail="Invalid YouTube URL")
    if parsed.username or parsed.password:
        raise HTTPException(status_code=400, detail="Invalid YouTube URL")
    hostname = parsed.hostname.rstrip(".").lower()
    if hostname not in ALLOWED_YOUTUBE_HOSTS:
        raise HTTPException(status_code=400, detail="Only YouTube URLs are supported")
    return url


def _js_string_literal(value: str) -> str:
    """Render a safe JavaScript string literal for server-generated HTML."""
    return json.dumps(value)


async def _save_upload(file: UploadFile, dest: Path) -> bytes:
    """Save an UploadFile to disk, returning the raw bytes.

    Seeks to 0 first (guards against consumed streams) and rejects
    empty uploads with a 400 so RunPod / ComfyUI never receives 0-byte files.
    """
    await file.seek(0)
    content = await file.read()
    if len(content) == 0:
        raise HTTPException(
            status_code=400,
            detail="Uploaded file is empty (0 bytes). Re-select or re-upload the file.",
        )
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_bytes(content)
    logger.info(f"📤 Saved upload: {dest} ({len(content)} bytes)")
    return content


# Mount static files after CORS
app.mount("/static", StaticFiles(directory=str(FRONTEND_DIR)), name="static")

# NOTE: /comfyui-output and /avatars StaticFiles mounts removed.
# These are now served via MinIO-backed storage proxy endpoints:
#   /comfyui/output/{filename}  → storage bucket "comfyui-local"
#   /avatars/{filename}         → storage bucket "avatars" (endpoint below)


@app.get("/avatars/{filename}")
async def get_avatar(filename: str, request: Request):
    """Serve avatar images via MinIO storage proxy."""
    return _storage_proxy_response(
        "avatars",
        filename,
        request,
        cache_control="public, max-age=86400, must-revalidate",
    )


# =============================================================================
# Helper Functions
# =============================================================================


def _storage_proxy_response(
    bucket: str,
    key: str,
    request: Request,
    cache_control: str = "public, max-age=3600, must-revalidate",
) -> Response:
    """
    Fetch a file from MinIO storage and return it as a FastAPI Response.

    Supports HTTP Range requests (partial content) for video seeking,
    ETag / Last-Modified for caching, and CORS headers compatible with
    Cloudflare caching.
    """
    key = _normalize_storage_key(key)
    storage = get_storage_client()

    range_header = request.headers.get("range")

    # For Range requests we need metadata first; for full responses we can
    # skip the stat and use get_with_metadata directly (single round-trip).
    if range_header and range_header.startswith("bytes="):
        try:
            meta = storage.stat(bucket, key)
            if meta is None:
                raise HTTPException(status_code=404, detail="File not found")
        except S3Error as exc:
            if exc.code in ("NoSuchKey", "NoSuchBucket"):
                raise HTTPException(status_code=404, detail="File not found")
            logger.error(f"Storage S3 error during stat({bucket}, {key}): {exc}")
            raise HTTPException(status_code=502, detail="Storage service error")
        except Exception as exc:
            logger.error(f"Storage error during stat({bucket}, {key}): {exc}")
            raise HTTPException(status_code=503, detail="Storage service unavailable")

        total_size = meta["size"]
        content_type = meta["content_type"]
        etag = meta.get("etag")
        last_modified = meta.get("last_modified")

        headers = {
            "Cache-Control": cache_control,
            "Accept-Ranges": "bytes",
            "Vary": "Origin",
        }
        if etag:
            headers["ETag"] = f'"{etag}"'
        if last_modified:
            headers["Last-Modified"] = format_last_modified(last_modified)

        origin = request.headers.get("origin")
        if origin and origin in ALLOWED_ORIGINS:
            headers["Access-Control-Allow-Origin"] = origin
            headers["Access-Control-Allow-Credentials"] = "true"

        try:
            parsed = parse_range_header(range_header, total_size)
            if parsed is None:
                pass  # malformed — fall through to full response below
            else:
                range_start, range_end = parsed
                content_length = range_end - range_start + 1
                content = storage.get_object_range(
                    bucket, key, offset=range_start, length=content_length
                )
                headers["Content-Range"] = (
                    f"bytes {range_start}-{range_end}/{total_size}"
                )
                headers["Content-Length"] = str(content_length)
                return Response(
                    content=content,
                    status_code=206,
                    media_type=content_type,
                    headers=headers,
                )
        except ValueError:
            # Unsatisfiable range → 416
            headers["Content-Range"] = f"bytes */{total_size}"
            return Response(
                status_code=416,
                headers=headers,
                media_type=content_type,
            )

    # Full response (no Range, malformed Range, or fallback)
    try:
        content, content_type, total_size, etag, last_modified = (
            storage.get_with_metadata(bucket, key)
        )
    except S3Error as exc:
        if exc.code in ("NoSuchKey", "NoSuchBucket"):
            raise HTTPException(status_code=404, detail="File not found")
        logger.error(f"Storage S3 error during get({bucket}, {key}): {exc}")
        raise HTTPException(status_code=502, detail="Storage service error")
    except Exception as exc:
        logger.error(f"Storage error during get({bucket}, {key}): {exc}")
        raise HTTPException(status_code=503, detail="Storage service unavailable")

    headers = {
        "Cache-Control": cache_control,
        "Accept-Ranges": "bytes",
        "Vary": "Origin",
        "Content-Length": str(total_size),
    }
    if etag:
        headers["ETag"] = etag
    if last_modified:
        headers["Last-Modified"] = last_modified

    origin = request.headers.get("origin")
    if origin and origin in ALLOWED_ORIGINS:
        headers["Access-Control-Allow-Origin"] = origin
        headers["Access-Control-Allow-Credentials"] = "true"

    return Response(content=content, media_type=content_type, headers=headers)


# =============================================================================
# Share Link Endpoint  (must be declared before static mounts take effect)
# =============================================================================

SITE_URL = os.getenv("SITE_URL", "http://localhost:5174")


@app.get("/share/{media_id}", response_class=HTMLResponse, include_in_schema=False)
async def share_media(media_id: str, request: Request):
    """
    Social-share page for a published gallery item.
    Returns HTML with Open Graph / Twitter Card meta tags and a JS redirect
    to the main SPA with ?openItem={media_id} so the gallery auto-opens it.
    """
    from gallery_api import get_supabase_client  # local import to avoid circular

    supabase = get_supabase_client()
    title = "Oelala – AI-generated media"
    description = "Check out this AI-generated creation on Oelala."
    og_image = f"{SITE_URL}/og-default.jpg"
    media_type_str = "video"

    if supabase:
        try:
            result = (
                supabase.table("published_media")
                .select("id,title,description,thumbnail_url,media_type,is_nsfw")
                .eq("id", media_id)
                .single()
                .execute()
            )
            if result.data:
                item = result.data
                if item.get("is_nsfw"):
                    description = (
                        "⚠️ This content is marked NSFW and requires login to view."
                    )
                else:
                    title = item.get("title") or title
                    description = item.get("description") or description
                media_type_str = item.get("media_type", "video")
                thumb = item.get("thumbnail_url")
                if thumb:
                    og_image = (
                        thumb if thumb.startswith("http") else f"{SITE_URL}{thumb}"
                    )
                elif media_type_str == "image":
                    og_image = f"{SITE_URL}/api/gallery/{media_id}/file"
        except Exception as exc:
            logger.warning(f"⚠️ Share page: failed to fetch media {media_id}: {exc}")

    safe_media_id = quote(media_id, safe="")
    share_url = f"{SITE_URL}/share/{safe_media_id}"
    redirect_url = f"{SITE_URL}/?openItem={safe_media_id}"
    og_type = "video.other" if media_type_str == "video" else "website"
    title_html = html_lib.escape(title, quote=True)
    description_html = html_lib.escape(description, quote=True)
    og_image_html = html_lib.escape(og_image, quote=True)
    share_url_html = html_lib.escape(share_url, quote=True)
    redirect_url_html = html_lib.escape(redirect_url, quote=True)
    og_type_html = html_lib.escape(og_type, quote=True)

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
    <title>{title_html}</title>

  <!-- Open Graph -->
    <meta property="og:title" content="{title_html}">
    <meta property="og:description" content="{description_html}">
    <meta property="og:image" content="{og_image_html}">
    <meta property="og:url" content="{share_url_html}">
    <meta property="og:type" content="{og_type_html}">
  <meta property="og:site_name" content="Oelala">

  <!-- Twitter Card -->
  <meta name="twitter:card" content="summary_large_image">
    <meta name="twitter:title" content="{title_html}">
    <meta name="twitter:description" content="{description_html}">
    <meta name="twitter:image" content="{og_image_html}">

  <!-- Redirect humans to the SPA -->
    <meta http-equiv="refresh" content="0;url={redirect_url_html}">
    <link rel="canonical" href="{share_url_html}">
</head>
<body>
    <p>Redirecting… <a href="{redirect_url_html}">Click here if not redirected.</a></p>
</body>
</html>"""
    return HTMLResponse(content=html)


def create_progress_callback(prompt_id: str):
    """
    Create a progress callback function for broadcasting WebSocket updates.

    Args:
        prompt_id: The job/prompt ID to broadcast progress for

    Returns:
        Async callback function that broadcasts progress updates
    """

    async def progress_callback(progress: int, node_name: str):
        """Broadcast progress to user's WebSocket connections"""
        if ws_manager:
            await ws_manager.broadcast_progress(
                job_id=prompt_id,
                progress=progress,
                node_name=node_name,
                message=f"Processing {node_name}",
            )

    return progress_callback


async def upload_generated_media(
    user_id: str,
    file_path: Path,
    generation_type: str,
    prompt: str,
    workflow_id: Optional[str] = None,
    extra_metadata: Optional[dict] = None,
) -> Optional[MediaRecord]:
    """
    Upload a generated media file to MinIO and sync metadata to Supabase.

    Args:
        user_id: User ID who owns the media
        file_path: Path to the generated file
        generation_type: Type of generation (t2v, i2v, t2i, etc.)
        prompt: The prompt used for generation
        workflow_id: Optional ComfyUI workflow ID
        extra_metadata: Additional metadata (resolution, fps, model_name, etc.)

    Returns:
        MediaRecord if successful, None if failed
    """
    try:
        media_service = get_media_service()

        # Read file data
        file_data = file_path.read_bytes()

        # Merge extra metadata
        metadata = extra_metadata or {}
        metadata["prompt"] = prompt
        metadata["generation_type"] = generation_type
        metadata["size_bytes"] = len(file_data)

        # Upload to storage + sync metadata
        record = await media_service.upload(
            user_id=user_id,
            file_data=file_data,
            filename=file_path.name,
            generation_type=generation_type,
            prompt=prompt,
            workflow_id=workflow_id,
            extra_metadata=metadata,
        )

        logger.info(f"🗄️ Media uploaded to storage: {record.storage_path}")

        # Clean up local file after successful upload to keep media dirs empty
        try:
            if file_path.exists():
                file_path.unlink()
                logger.info(f"🗑️ Cleaned up local file: {file_path}")
        except Exception as e:
            logger.warning(f"Failed to clean up local file {file_path}: {e}")

        return record

    except Exception as e:
        logger.error(f"❌ Failed to upload media to storage: {e}")
        return None


def get_signed_media_url(storage_path: str, expires_in: int = 3600) -> str:
    """
    Generate a signed URL for a media file.

    Args:
        storage_path: Full storage path (e.g., users/{user_id}/videos/file.mp4)
        expires_in: URL expiration time in seconds (default 1 hour)

    Returns:
        Signed URL for public access
    """
    media_service = get_media_service()
    return media_service.generate_signed_url(storage_path, expires_in)


def _user_media_url_from_storage_path(
    storage_path: Optional[str],
    expected_user_id: Optional[str] = None,
) -> Optional[str]:
    """Map a stored user file to the stable authenticated ``/user/media`` URL.

    MediaService uploads live at ``users/{user_id}/{media_type}/{filename}``;
    the legacy sync uploader returns ``{media_type}/{filename}`` for the same
    object. ``GET /user/media/{media_type}/{filename}`` serves bucket
    ``users/{user.id}`` under key ``{media_type}/{filename}``, so the URL must
    keep the plural storage segment (``videos``/``images``) instead of the
    singular generation type.

    Returns ``None`` for an unrecognised path so callers can avoid deleting the
    file that the advertised URL still points to.
    """
    if not storage_path:
        return None
    parts = [part for part in str(storage_path).replace("\\", "/").split("/") if part]
    if len(parts) == 4 and parts[0] == "users":
        owner_id = parts[1]
        if owner_id.lower() in {"none", "null", "undefined"} or (
            expected_user_id is not None and owner_id != expected_user_id
        ):
            return None
        media_type = parts[2]
    elif len(parts) == 2:
        media_type = parts[0]
    else:
        return None
    if media_type not in ALLOWED_USER_MEDIA_TYPES:
        return None
    return f"/user/media/{media_type}/{parts[-1]}"


# =============================================================================
# API Endpoints
# =============================================================================


@app.get("/logs")
async def get_logs():
    """Get recent server logs"""
    return list(log_buffer)


@app.websocket("/ws/logs")
async def websocket_logs(websocket: WebSocket):
    """WebSocket endpoint for streaming server logs"""
    await websocket.accept()
    log_subscribers.add(websocket)
    logger.info(f"📡 Log WebSocket connected (total: {len(log_subscribers)})")
    try:
        # Send recent logs on connect
        for log_entry in list(log_buffer)[-50:]:  # Last 50 logs
            await websocket.send_text(json.dumps(log_entry))
        # Keep connection alive
        while True:
            try:
                # Wait for pings/close from client
                await websocket.receive_text()
            except WebSocketDisconnect:
                break
    finally:
        log_subscribers.discard(websocket)
        logger.info(
            f"📡 Log WebSocket disconnected (remaining: {len(log_subscribers)})"
        )


@app.websocket("/ws/progress")
async def websocket_progress(websocket: WebSocket):
    """
    WebSocket endpoint for real-time job progress updates.
    Requires JWT authentication via initial message.
    """
    await websocket.accept()

    if not ws_manager:
        await websocket.close(code=1011, reason="WebSocket progress not available")
        return

    user_id = None

    try:
        # Wait for authentication message
        auth_message = await asyncio.wait_for(
            websocket.receive_text(), timeout=WEBSOCKET_AUTH_TIMEOUT
        )
        auth_data = json.loads(auth_message)

        if auth_data.get("type") != "auth":
            await websocket.close(code=1008, reason="Expected auth message")
            return

        # Verify JWT token
        token = auth_data.get("token")
        if not token:
            await websocket.close(code=1008, reason="Missing token")
            return

        # Try to decode JWT (imported at top of file)
        payload = decode_jwt_with_secret(token)
        if not payload:
            payload = decode_jwt_with_jwks(token)

        if not payload:
            await websocket.close(code=1008, reason="Invalid token")
            return

        user_id = payload.get("sub")
        if not user_id:
            await websocket.close(code=1008, reason="Missing user_id in token")
            return

        # Authentication successful
        await ws_manager.connect(websocket, user_id=user_id)
        await websocket.send_json({"type": "auth_success"})
        logger.info(f"📡 Progress WebSocket authenticated for user {user_id}")

        # Keep connection alive and listen for close
        while True:
            try:
                await websocket.receive_text()
            except WebSocketDisconnect:
                break

    except asyncio.TimeoutError:
        await websocket.close(code=1008, reason="Authentication timeout")
    except json.JSONDecodeError:
        await websocket.close(code=1008, reason="Invalid JSON")
    except Exception as e:
        logger.error(f"WebSocket progress error: {e}")
        await websocket.close(code=1011, reason="Internal error")
    finally:
        if user_id and ws_manager:
            ws_manager.disconnect(websocket, user_id=user_id)
        logger.info(f"📡 Progress WebSocket disconnected for user {user_id}")


@app.get("/progress/{job_id}")
async def get_progress(job_id: str):
    data = progress_store.get(job_id, None)
    if not data:
        return {"job_id": job_id, "progress": 0, "status": "unknown"}
    return data


@app.get("/video-test.html")
async def serve_video_test():
    """Serve video test page"""
    test_page = FRONTEND_DIR / "video-test.html"
    if not test_page.exists():
        raise HTTPException(status_code=404, detail="Test page not found")
    return FileResponse(test_page, media_type="text/html")


@app.on_event("startup")
async def startup_event():
    """Initialize services on startup"""
    # Recover training jobs orphaned by the previous process. Daemon training threads
    # do not survive a restart, so any job still marked 'running' is dead and must be
    # failed to let users retry it. This deliberately does NOT run at import time:
    # importing this module (tests, scripts, CI, a REPL) is not a restart, and doing it
    # there rewrote live job state (#220).
    if face_train_service is not None:
        try:
            recovered = face_train_service.recover_stuck_jobs()
            if recovered:
                print(f"🔄 Recovered {recovered} orphaned training job(s)")
        except Exception as e:
            logger.warning(f"⚠️ Could not recover orphaned training jobs: {e}")

    # Check ComfyUI availability
    client = get_comfyui_client()
    if client and client.is_available():
        logger.info("✅ ComfyUI backend available and ready!")
    else:
        logger.warning("⚠️ ComfyUI backend not available - some features may not work")

    # Start WebSocket progress monitoring
    if ws_manager and job_queue_manager and progress_monitor:
        logger.info("🔄 Starting WebSocket progress monitoring...")
        # Start background queue polling
        await job_queue_manager.start_polling(
            ws_manager, interval=QUEUE_POLLING_INTERVAL
        )
        # Start ComfyUI progress monitor
        progress_monitor.start()
        logger.info("✅ WebSocket progress monitoring started!")
    else:
        logger.warning(
            "⚠️ WebSocket progress modules not available - real-time updates disabled"
        )

    # Start LLM queue worker
    if llm_queue_manager:
        logger.info("🔄 Starting LLM queue worker...")
        asyncio.create_task(llm_queue_manager.start_worker(_process_llm_job))
        logger.info("✅ LLM queue worker started!")
    else:
        logger.warning(
            "⚠️ LLM queue not available — prompt enhancement will use sync fallback"
        )

    # Start webhook retry worker
    logger.info("🪝 Starting webhook retry worker...")
    await webhook_service.start_retry_worker(interval=30.0)
    logger.info("✅ Webhook retry worker started!")

    # Backfill generation times from ComfyUI history
    try:
        from websocket_handler import backfill_generation_times_from_comfyui

        count = await backfill_generation_times_from_comfyui()
        if count:
            logger.info(f"⏱ Backfilled {count} generation times from ComfyUI history")
    except Exception as e:
        logger.warning(f"Generation time backfill failed: {e}")

    # Start background cloud job poller
    global _cloud_poller_task, _local_poller_task, _v2_gen_router, _h3_sequence_store
    # Start unconditionally: beside RunPod polling it also reconciles pending
    # cloud-job refunds, which must work even when RunPod is not configured.
    _cloud_poller_task = asyncio.create_task(_cloud_job_poller())
    logger.info("☁️ Background cloud job poller started")

    _local_poller_task = asyncio.create_task(_local_job_poller())
    logger.info("🖼️ Background local job poller started")
    # ── V2 Unified Generation Core ──────────────────────────────
    try:
        from src.backend.generation.factory import create_registry
        from src.backend.generation.router import GenerationRouter
        from src.backend.generation.v2_api import init_v2_api

        v2_registry = create_registry(
            comfyui_client_fn=get_comfyui_client,
            submit_to_runpod_fn=_submit_to_runpod if _runpod else None,
            face_service_mod=face_service,
            runpod_endpoint_ltx23=os.getenv("RUNPOD_LTX23_ENDPOINT_ID"),
            runpod_endpoint_i2i=os.getenv("RUNPOD_I2I_ENDPOINT_ID"),
        )

        # Async wrapper for ComfyUI b64 image upload (used by router)
        async def _comfyui_upload_b64(b64_data: str, filename: str) -> str:
            import base64 as _b64

            b64_data = "".join(b64_data.split())
            missing = (-len(b64_data)) % 4
            if missing:
                b64_data = b64_data + ("=" * missing)

            img_bytes = _b64.b64decode(b64_data)
            client = get_comfyui_client()
            result = await asyncio.to_thread(
                client.upload_image_from_bytes, img_bytes, filename
            )
            if result is None:
                raise RuntimeError(f"ComfyUI image upload failed for {filename}")
            return result

        v2_gen_router = GenerationRouter(
            v2_registry,
            comfyui_upload_fn=_comfyui_upload_b64,
            track_local_job_fn=track_v2_local_job,
            track_cloud_credits_fn=track_v2_cloud_credits,
        )
        init_v2_api(
            registry=v2_registry,
            gen_router=v2_gen_router,
            get_current_user=get_current_user,
            check_credits=check_credits,
            deduct_credits=deduct_credits,
        )

        _v2_gen_router = v2_gen_router
        _h3_sequence_store = H3SequenceStore(paths.data_dir() / "h3_sequence_jobs.json")

        # Initialize V1 compat layer so dispatch_v1() endpoints work
        from src.backend.generation.v1_compat import init_v1_compat

        init_v1_compat(
            router=v2_gen_router,
            check_credits=check_credits,
            deduct_credits=deduct_credits,
            get_comfyui_client=get_comfyui_client,
        )
        logger.info(f"🚀 V2 Generation API ready ({len(v2_registry)} adapters)")
    except Exception as e:
        logger.error(f"❌ V2 Generation API failed to initialize: {e}", exc_info=True)


@app.on_event("shutdown")
async def shutdown_event():
    """Clean up on shutdown"""
    if job_queue_manager:
        logger.info("🛑 Stopping queue polling...")
        await job_queue_manager.stop_polling()

    if progress_monitor:
        logger.info("🛑 Stopping progress monitor...")
        progress_monitor.stop()

    # Stop webhook retry worker
    logger.info("🛑 Stopping webhook retry worker...")
    await webhook_service.stop_retry_worker()

    # Stop cloud job poller
    if _cloud_poller_task and not _cloud_poller_task.done():
        logger.info("🛑 Stopping cloud job poller...")
        _cloud_poller_task.cancel()
        try:
            await _cloud_poller_task
        except asyncio.CancelledError:
            pass
    if _local_poller_task and not _local_poller_task.done():
        logger.info("🛑 Stopping local job poller...")
        _local_poller_task.cancel()
        try:
            await _local_poller_task
        except asyncio.CancelledError:
            pass

    for sequence_id, task in list(_h3_sequence_tasks.items()):
        if not task.done():
            logger.info(f"🛑 Stopping H3 sequence task {sequence_id}")
            task.cancel()

    logger.info("✅ Shutdown complete")


@app.get("/")
async def root():
    """Root endpoint"""
    client = get_comfyui_client()
    comfyui_ok = client and client.is_available() if client else False
    return {
        "message": "Oelala AI Video Generator API",
        "version": "1.0.0",
        "status": "ready" if comfyui_ok else "error",
        "endpoints": {
            "POST /generate": "Generate video from image",
            "POST /generate-text": "Generate video from text prompt",
            "POST /generate-image": "Generate image from text prompt",
            "GET /files/{filename}": "Download generated video",
            "GET /health": "Health check",
        },
    }


@app.get("/list-comfyui-media")
async def list_comfyui_media(
    type: str = "all",
    grouped: bool = False,
    include_metadata: bool = False,
    hide_start_images: bool = True,
    user: User = Depends(get_current_user),
):
    """List media files from ComfyUI output directory (admin only)

    Args:
        type: Filter by media type ('all', 'video', 'image', 'audio')
        grouped: Group videos with source images (not implemented yet)
        include_metadata: Include PNG metadata in response
        hide_start_images: Hide images that are start frames for videos (default True)
    """
    # Admin-only: these are shared server directories
    if not await check_admin(user):
        raise HTTPException(status_code=403, detail="Admin access required")

    comfyui_output = paths.comfyui_output_dir()

    if not comfyui_output.exists():
        return {"media": [], "stats": {"videos": 0, "images": 0, "audio": 0}}

    media = []
    video_count = 0
    image_count = 0
    audio_count = 0

    # First pass: collect all files and extract timestamps from videos
    video_timestamps = set()
    all_files = []

    for file_path in comfyui_output.iterdir():
        if not file_path.is_file():
            continue
        ext = file_path.suffix.lower()
        if ext in [".mp4", ".webm", ".mov", ".avi"]:
            # Extract timestamp from video filename (e.g., oelala_20260102_075057)
            import re

            match = re.search(r"(\d{8}_\d{6})", file_path.name)
            if match:
                video_timestamps.add(match.group(1))
            all_files.append((file_path, "video"))
        elif ext in [".png", ".jpg", ".jpeg", ".webp"]:
            all_files.append((file_path, "image"))
        elif ext in [".wav", ".mp3", ".flac", ".ogg", ".opus", ".m4a", ".aac"]:
            all_files.append((file_path, "audio"))

    # Second pass: process files and mark start images
    for file_path, media_type in all_files:
        if media_type == "video":
            video_count += 1
        elif media_type == "image":
            image_count += 1
        elif media_type == "audio":
            audio_count += 1

        # Filter by type if requested
        if type != "all" and media_type != type:
            continue

        # Check if this image is a start image for a video
        is_start_image = False
        if media_type == "image" and hide_start_images:
            import re

            match = re.search(r"(\d{8}_\d{6})", file_path.name)
            if match and match.group(1) in video_timestamps:
                is_start_image = True
                # Skip this image if hiding start images
                continue

        stat = file_path.stat()
        item = {
            "filename": file_path.name,
            "type": media_type,
            "size": stat.st_size,
            "mtime": stat.st_mtime,
            "created": datetime.fromtimestamp(stat.st_ctime).isoformat(),
            "modified": datetime.fromtimestamp(stat.st_mtime).isoformat(),
            "url": f"/comfyui-output/{file_path.name}",
            "is_start_image": is_start_image,
        }

        # Include metadata if requested (for images with embedded prompts)
        if include_metadata and media_type == "image":
            try:
                from PIL import Image

                img = Image.open(file_path)
                metadata = {"has_metadata": False}

                if hasattr(img, "info") and img.info:
                    # Try to extract prompt from ComfyUI workflow JSON
                    if "prompt" in img.info:
                        metadata["has_metadata"] = True
                        try:
                            workflow = json.loads(img.info["prompt"])
                            # Collect all text prompts for later analysis
                            all_texts = []
                            loras_found = []

                            # Extract prompts from various node types
                            for node_id, node in workflow.items():
                                if isinstance(node, dict):
                                    inputs = node.get("inputs", {})
                                    class_type = node.get("class_type", "")

                                    # Legacy Wan 2.2 / standard positive_prompt
                                    # (stored metadata of older generations)
                                    if "positive_prompt" in inputs and isinstance(
                                        inputs["positive_prompt"], str
                                    ):
                                        text = inputs["positive_prompt"].strip()
                                        if len(text) > 20:
                                            metadata["positive_prompt"] = text
                                    # Negative prompt
                                    if "negative_prompt" in inputs and isinstance(
                                        inputs["negative_prompt"], str
                                    ):
                                        text = inputs["negative_prompt"].strip()
                                        if text:
                                            metadata["negative_prompt"] = text

                                    # CLIPTextEncode text - collect all for analysis
                                    if "text" in inputs and isinstance(
                                        inputs["text"], str
                                    ):
                                        text = inputs["text"].strip()
                                        if len(text) > 10:
                                            all_texts.append(
                                                {
                                                    "text": text,
                                                    "class_type": class_type,
                                                    "node_id": node_id,
                                                }
                                            )

                                    # Extract generation params
                                    if "steps" in inputs and isinstance(
                                        inputs["steps"], (int, float)
                                    ):
                                        metadata["steps"] = int(inputs["steps"])
                                    if "cfg" in inputs and isinstance(
                                        inputs["cfg"], (int, float)
                                    ):
                                        metadata["cfg"] = float(inputs["cfg"])
                                    if "seed" in inputs and isinstance(
                                        inputs["seed"], (int, float)
                                    ):
                                        metadata["seed"] = int(inputs["seed"])

                                    # Extract sampler info
                                    if "sampler_name" in inputs and isinstance(
                                        inputs["sampler_name"], str
                                    ):
                                        metadata["sampler"] = inputs["sampler_name"]
                                    if "scheduler" in inputs and isinstance(
                                        inputs["scheduler"], str
                                    ):
                                        metadata["scheduler"] = inputs["scheduler"]

                                    # Extract resolution from EmptyLatentImage or similar
                                    if "width" in inputs and "height" in inputs:
                                        w = inputs.get("width")
                                        h = inputs.get("height")
                                        if isinstance(w, (int, float)) and isinstance(
                                            h, (int, float)
                                        ):
                                            metadata["width"] = int(w)
                                            metadata["height"] = int(h)

                                    # Extract LoRA info
                                    if (
                                        "LoraLoader" in class_type
                                        or "lora" in class_type.lower()
                                    ):
                                        lora_name = inputs.get("lora_name", "")
                                        lora_strength = inputs.get(
                                            "strength_model",
                                            inputs.get("strength", 1.0),
                                        )
                                        if lora_name:
                                            loras_found.append(
                                                {
                                                    "name": lora_name,
                                                    "strength": float(lora_strength)
                                                    if isinstance(
                                                        lora_strength, (int, float)
                                                    )
                                                    else 1.0,
                                                }
                                            )

                                    # Legacy Wan 2.2 dual-noise LoRA loader
                                    # (stored metadata of older generations)
                                    if (
                                        "WanVideoLoraSelect" in class_type
                                        or "lora_high" in inputs
                                        or "lora_low" in inputs
                                    ):
                                        for key in [
                                            "lora_high",
                                            "lora_low",
                                            "lora_name",
                                        ]:
                                            if key in inputs and inputs[key]:
                                                lora_name = inputs[key]
                                                if isinstance(
                                                    lora_name, str
                                                ) and lora_name not in [
                                                    "None",
                                                    "none",
                                                    "",
                                                ]:
                                                    strength = inputs.get(
                                                        "strength",
                                                        inputs.get(
                                                            "lora_strength", 1.0
                                                        ),
                                                    )
                                                    loras_found.append(
                                                        {
                                                            "name": lora_name,
                                                            "strength": float(strength)
                                                            if isinstance(
                                                                strength, (int, float)
                                                            )
                                                            else 1.0,
                                                        }
                                                    )

                                    # Extract model/checkpoint info
                                    if "ckpt_name" in inputs and isinstance(
                                        inputs["ckpt_name"], str
                                    ):
                                        metadata["model"] = inputs["ckpt_name"]
                                    if "unet_name" in inputs and isinstance(
                                        inputs["unet_name"], str
                                    ):
                                        if not metadata.get("model"):
                                            metadata["model"] = inputs["unet_name"]

                            # Store unique LoRAs
                            if loras_found:
                                # Deduplicate by name
                                seen = set()
                                unique_loras = []
                                for lora in loras_found:
                                    if lora["name"] not in seen:
                                        seen.add(lora["name"])
                                        unique_loras.append(lora)
                                metadata["loras"] = unique_loras

                            # If no positive_prompt found, analyze CLIPTextEncode texts
                            if not metadata.get("positive_prompt") and all_texts:
                                # Heuristics: negative prompts often contain these keywords
                                negative_indicators = [
                                    "worst",
                                    "bad",
                                    "ugly",
                                    "blurry",
                                    "low quality",
                                    "低质量",
                                    "最差",
                                    "deformed",
                                ]

                                for item_text in all_texts:
                                    text = item_text["text"]
                                    text_lower = text.lower()

                                    # Check if it looks like a negative prompt
                                    is_negative = any(
                                        ind in text_lower for ind in negative_indicators
                                    )

                                    if is_negative and not metadata.get(
                                        "negative_prompt"
                                    ):
                                        metadata["negative_prompt"] = text
                                    elif not is_negative and not metadata.get(
                                        "positive_prompt"
                                    ):
                                        metadata["positive_prompt"] = text

                                # Fallback: if still no positive, use first text
                                if not metadata.get("positive_prompt") and all_texts:
                                    metadata["positive_prompt"] = all_texts[0]["text"]

                        except json.JSONDecodeError:
                            # Ignore malformed JSON in PNG 'prompt' metadata
                            pass

                    # Oelala params format
                    if "oelala_params" in img.info:
                        metadata["has_metadata"] = True
                        try:
                            params = json.loads(img.info["oelala_params"])
                            if params.get("prompt"):
                                metadata["positive_prompt"] = params["prompt"]
                            if params.get("negative_prompt"):
                                metadata["negative_prompt"] = params["negative_prompt"]
                            if params.get("steps"):
                                metadata["steps"] = params["steps"]
                            if params.get("cfg"):
                                metadata["cfg"] = params["cfg"]
                            if params.get("seed"):
                                metadata["seed"] = params["seed"]
                        except json.JSONDecodeError:
                            logging.getLogger(__name__).debug(
                                "🐛 Failed to decode oelala_params JSON from image metadata",
                                exc_info=True,
                            )

                img.close()
                item["metadata"] = metadata
            except Exception as e:
                logger.debug("Metadata extraction failed for %s: %s", file_path.name, e)
                item["metadata"] = {
                    "has_metadata": False,
                    "error": "metadata unavailable",
                }

        # For videos, try to find associated PNG with same timestamp or base name
        if include_metadata and media_type == "video":
            import re

            metadata_found = False

            def extract_metadata_from_png(png_path):
                """Extract full metadata from PNG file including LoRAs, sampler, model etc."""
                from PIL import Image

                img = Image.open(png_path)
                metadata = {"has_metadata": False}

                if hasattr(img, "info") and "prompt" in img.info:
                    metadata["has_metadata"] = True
                    try:
                        workflow = json.loads(img.info["prompt"])
                        all_texts = []
                        loras_found = []

                        for node_id, node in workflow.items():
                            if isinstance(node, dict):
                                inputs = node.get("inputs", {})
                                class_type = node.get("class_type", "")

                                # Legacy Wan 2.2 / standard positive_prompt
                                # (stored metadata of older generations)
                                if "positive_prompt" in inputs and isinstance(
                                    inputs["positive_prompt"], str
                                ):
                                    text = inputs["positive_prompt"].strip()
                                    if len(text) > 20:
                                        metadata["positive_prompt"] = text
                                if "negative_prompt" in inputs and isinstance(
                                    inputs["negative_prompt"], str
                                ):
                                    text = inputs["negative_prompt"].strip()
                                    if text:
                                        metadata["negative_prompt"] = text

                                # CLIPTextEncode text
                                if "text" in inputs and isinstance(inputs["text"], str):
                                    text = inputs["text"].strip()
                                    if len(text) > 10:
                                        all_texts.append(
                                            {"text": text, "class_type": class_type}
                                        )

                                # Generation params
                                if "steps" in inputs and isinstance(
                                    inputs["steps"], (int, float)
                                ):
                                    metadata["steps"] = int(inputs["steps"])
                                if "cfg" in inputs and isinstance(
                                    inputs["cfg"], (int, float)
                                ):
                                    metadata["cfg"] = float(inputs["cfg"])
                                if "seed" in inputs and isinstance(
                                    inputs["seed"], (int, float)
                                ):
                                    metadata["seed"] = int(inputs["seed"])

                                # Sampler info
                                if "sampler_name" in inputs and isinstance(
                                    inputs["sampler_name"], str
                                ):
                                    metadata["sampler"] = inputs["sampler_name"]
                                if "scheduler" in inputs and isinstance(
                                    inputs["scheduler"], str
                                ):
                                    metadata["scheduler"] = inputs["scheduler"]

                                # Resolution
                                if "width" in inputs and "height" in inputs:
                                    w, h = inputs.get("width"), inputs.get("height")
                                    if isinstance(w, (int, float)) and isinstance(
                                        h, (int, float)
                                    ):
                                        metadata["width"] = int(w)
                                        metadata["height"] = int(h)

                                # LoRA info
                                if (
                                    "LoraLoader" in class_type
                                    or "lora" in class_type.lower()
                                ):
                                    lora_name = inputs.get("lora_name", "")
                                    lora_strength = inputs.get(
                                        "strength_model", inputs.get("strength", 1.0)
                                    )
                                    if lora_name:
                                        loras_found.append(
                                            {
                                                "name": lora_name,
                                                "strength": float(lora_strength)
                                                if isinstance(
                                                    lora_strength, (int, float)
                                                )
                                                else 1.0,
                                            }
                                        )

                                # Legacy Wan 2.2 dual-noise LoRA loader
                                # (stored metadata of older generations)
                                if (
                                    "WanVideoLoraSelect" in class_type
                                    or "lora_high" in inputs
                                    or "lora_low" in inputs
                                ):
                                    for key in ["lora_high", "lora_low", "lora_name"]:
                                        if key in inputs and inputs[key]:
                                            lora_name = inputs[key]
                                            if isinstance(
                                                lora_name, str
                                            ) and lora_name not in ["None", "none", ""]:
                                                strength = inputs.get(
                                                    "strength",
                                                    inputs.get("lora_strength", 1.0),
                                                )
                                                loras_found.append(
                                                    {
                                                        "name": lora_name,
                                                        "strength": float(strength)
                                                        if isinstance(
                                                            strength, (int, float)
                                                        )
                                                        else 1.0,
                                                    }
                                                )

                                # Model/checkpoint info
                                if "ckpt_name" in inputs and isinstance(
                                    inputs["ckpt_name"], str
                                ):
                                    metadata["model"] = inputs["ckpt_name"]
                                if "unet_name" in inputs and isinstance(
                                    inputs["unet_name"], str
                                ):
                                    if not metadata.get("model"):
                                        metadata["model"] = inputs["unet_name"]

                        # Store unique LoRAs
                        if loras_found:
                            seen = set()
                            unique_loras = []
                            for lora in loras_found:
                                if lora["name"] not in seen:
                                    seen.add(lora["name"])
                                    unique_loras.append(lora)
                            metadata["loras"] = unique_loras

                        # Analyze CLIPTextEncode texts if no positive_prompt found
                        if not metadata.get("positive_prompt") and all_texts:
                            negative_indicators = [
                                "worst",
                                "bad",
                                "ugly",
                                "blurry",
                                "low quality",
                                "低质量",
                                "最差",
                                "deformed",
                            ]
                            for item in all_texts:
                                text = item["text"]
                                text_lower = text.lower()
                                is_negative = any(
                                    ind in text_lower for ind in negative_indicators
                                )
                                if is_negative and not metadata.get("negative_prompt"):
                                    metadata["negative_prompt"] = text
                                elif not is_negative and not metadata.get(
                                    "positive_prompt"
                                ):
                                    metadata["positive_prompt"] = text
                            if not metadata.get("positive_prompt") and all_texts:
                                metadata["positive_prompt"] = all_texts[0]["text"]

                    except json.JSONDecodeError as exc:
                        logging.debug(
                            "🐛 Failed to decode JSON metadata from PNG prompt in %s: %s",
                            png_path,
                            exc,
                        )

                img.close()
                return metadata

            # Method 1: Look for PNG with same timestamp
            match = re.search(r"(\d{8}_\d{6})", file_path.name)
            if match:
                timestamp = match.group(1)
                for png_file in comfyui_output.glob(f"*{timestamp}*.png"):
                    try:
                        metadata = extract_metadata_from_png(png_file)
                        item["metadata"] = metadata
                        metadata_found = True
                        break  # Use first matching PNG
                    except Exception:
                        # Ignore errors reading individual PNG metadata
                        pass

            # Method 2: Look for PNG with same base name (video.mp4 -> video.png)
            if not metadata_found:
                base_name = file_path.stem  # filename without extension
                png_candidates = [
                    comfyui_output / f"{base_name}.png",
                    comfyui_output / f"{base_name}_00001.png",  # ComfyUI pattern
                ]
                for png_file in png_candidates:
                    if png_file.exists():
                        try:
                            metadata = extract_metadata_from_png(png_file)
                            item["metadata"] = metadata
                            metadata_found = True
                            break
                        except Exception:
                            # Ignore errors reading PNG metadata from start image
                            pass

            if not metadata_found:
                item["metadata"] = {"has_metadata": False}

        media.append(item)

    # Sort by modified time descending
    media.sort(key=lambda x: x["modified"], reverse=True)

    return {
        "media": media,
        "videos": video_count,
        "images": image_count,
        "audio": audio_count,
        "stats": {"videos": video_count, "images": image_count, "audio": audio_count},
    }


from pydantic import BaseModel


class DeleteMediaRequest(BaseModel):
    filenames: List[str]


@app.delete("/delete-comfyui-media")
async def delete_comfyui_media(request: DeleteMediaRequest):
    """Delete media files via MinIO with local fallback."""
    storage = get_storage_client()
    deleted = []
    errors = []

    logger.info(f"🗑️ Delete request for {len(request.filenames)} files")

    for filename in request.filenames:
        # Pathed keys must keep their directory part (see
        # _delete_bucket_candidates): the flat basename silently matched
        # nothing, and MinIO treats deleting a missing key as success —
        # deletes reported ✅ while the media stayed visible (2026-10-23).
        candidates = _delete_bucket_candidates(filename)
        flat_filename = candidates[-1]
        requested_key = candidates[0]

        found = False
        delete_failed = False

        # Try storage buckets first — only keys that actually exist, so the
        # result is honest instead of a no-op "success". An existing candidate
        # that fails to delete stops the search: falling through to a less
        # specific key could delete an unrelated file with the same basename.
        for candidate in candidates:
            candidate_failed = False
            for bucket in ("comfyui-local", "generated"):
                try:
                    if not storage.exists(bucket, candidate):
                        continue
                except Exception:
                    candidate_failed = True
                    continue
                try:
                    if not storage.delete(bucket, candidate):
                        candidate_failed = True
                        continue
                except Exception:
                    candidate_failed = True
                    continue
                deleted.append(candidate)
                found = True
                logger.info(f"   ✅ Deleted from storage/{bucket}: {candidate}")
                break
            if found:
                break
            if candidate_failed:
                delete_failed = True
                break

        # Fallback: try local ComfyUI output dir (ComfyUI may write here directly)
        if not found and not delete_failed:
            comfyui_output = paths.comfyui_output_dir()
            file_path = _safe_child_path(comfyui_output, flat_filename)
            if (
                str(file_path.resolve()).startswith(str(comfyui_output.resolve()))
                and file_path.exists()
            ):
                try:
                    file_path.unlink()
                    deleted.append(flat_filename)
                    found = True
                    logger.info(f"   ✅ Deleted from local ComfyUI: {flat_filename}")
                except Exception as e:
                    logger.warning(
                        f"Failed to delete local ComfyUI media {flat_filename}: {e}"
                    )
                    errors.append({"filename": requested_key, "error": "delete failed"})
                    found = True

        if delete_failed:
            errors.append({"filename": requested_key, "error": "delete failed"})
            logger.warning(f"   ⚠️ Failed to delete from storage: {requested_key}")
        elif not found:
            errors.append({"filename": requested_key, "error": "File not found"})
            logger.warning(f"   ⚠️ Not found: {requested_key}")

    logger.info(f"🗑️ Delete complete: {len(deleted)} deleted, {len(errors)} errors")
    return {"deleted": deleted, "errors": errors, "count": len(deleted)}


@app.get("/loras")
async def list_loras():
    """
    List available LoRA models from ComfyUI/models/loras folder.
    LoRAs are grouped by noise type (high/low), a legacy dual-pass convention:
    Wan 2.2 was retired 2026-10-01 and the live families (MiniMax-H3, LTX-2.3)
    use single-stage LoRAs, so the high/low buckets only ever fill from the
    parked Wan library.
    Includes NSFW detection based on filename patterns.
    """
    lora_dirs = [d for d in paths.lora_roots() if d.exists()]

    if not lora_dirs:
        return {
            "loras": [],
            "high_noise": [],
            "low_noise": [],
            "general": [],
            "by_category": {},
        }

    # Base-model family per LoRA (krea2, sdxl, pony, ...) so the UI can filter
    # the picker per selected model. Derivation lives in lora_scanner (single
    # source of truth, covered by tests/test_lora_scanner_base_model.py).
    from lora_scanner import _derive_base_model

    # NSFW keywords for detection
    NSFW_KEYWORDS = [
        "nsfw",
        "nude",
        "naked",
        "sex",
        "porn",
        "xxx",
        "adult",
        "erotic",
        "cumshot",
        "cum",
        "anal",
        "blowjob",
        "bj",
        "fuck",
        "cock",
        "dick",
        "pussy",
        "boob",
        "tit",
        "nipple",
        "ass",
        "butt",
        "penis",
        "vagina",
        "masturbat",
        "orgasm",
        "penetrat",
        "bbc",
        "creampie",
        "gangbang",
        "threesome",
        "foursome",
        "orgy",
        "handjob",
        "footjob",
        "titjob",
        "lesbian",
        "gay",
        "milf",
        "teen",
        "hentai",
        "ahegao",
        "ecchi",
        "bounce",
        "ride",
        "cowgirl",
        "doggy",
        "missionary",
        "facial",
        "deepthroat",
        "swallow",
        "squirt",
        "fetish",
        "bdsm",
        "bondage",
        "dominat",
        "submiss",
        "slave",
        "whip",
        "spank",
        "choke",
    ]

    # Model name patterns that cause false positives with NSFW keywords
    # e.g., "LTXXX" is a stylized "LTX" model name, not adult "XXX"
    MODEL_NAME_STRIPS = ["ltxxx", "ltx-xxx"]

    # Whole directories that are NSFW by content (documented in
    # docs/lora_registry.yaml) even when filenames carry no NSFW keyword,
    # e.g. "krea2/KNP_000003000.safetensors".
    NSFW_PATH_PREFIXES = ("krea2/",)

    def is_nsfw(name: str, path: str) -> bool:
        """Check if a LoRA is NSFW based on name/path."""
        check_str = f"{name} {path}".lower()
        # Strip model name patterns that cause false positives
        for strip in MODEL_NAME_STRIPS:
            check_str = check_str.replace(strip, "ltx")
        # Directories that are NSFW as a whole
        for prefix in NSFW_PATH_PREFIXES:
            if path.startswith(prefix):
                return True
        # Check for NSFW keywords
        for kw in NSFW_KEYWORDS:
            if kw in check_str:
                return True
        return False

    all_loras = []
    high_noise = []
    low_noise = []
    general = []
    by_category = {}  # Group by subdirectory

    for scan_dir in lora_dirs:
        for lora_path in scan_dir.rglob("*.safetensors"):
            # Get relative path from loras folder
            rel_path = str(lora_path.relative_to(scan_dir))
            name = lora_path.stem

            # Get category (subdirectory name, or "root" for top-level files)
            parent = lora_path.parent.relative_to(scan_dir)
            category = str(parent) if str(parent) != "." else "root"

            # Detect NSFW
            nsfw = is_nsfw(name, rel_path)

            lora_info = {
                "path": rel_path,
                "name": name,
                "category": category,
                "base_model": _derive_base_model(rel_path),
                "size_mb": round(lora_path.stat().st_size / (1024 * 1024), 1),
                "nsfw": nsfw,
            }
            all_loras.append(lora_info)

            # Group by category
            if category not in by_category:
                by_category[category] = []
            by_category[category].append(lora_info)

            # Categorize by noise type
            lower_name = name.lower()
            lower_path = rel_path.lower()

            if (
                "high" in lower_name
                or "high" in lower_path
                or "_h_" in lower_name
                or "-h-" in lower_name
            ):
                high_noise.append(lora_info)
            elif (
                "low" in lower_name
                or "low" in lower_path
                or "_l_" in lower_name
                or "-l-" in lower_name
            ):
                low_noise.append(lora_info)
            else:
                general.append(lora_info)

    # Sort by name
    all_loras.sort(key=lambda x: x["name"].lower())
    high_noise.sort(key=lambda x: x["name"].lower())
    low_noise.sort(key=lambda x: x["name"].lower())
    general.sort(key=lambda x: x["name"].lower())

    # Sort each category
    for cat in by_category:
        by_category[cat].sort(key=lambda x: x["name"].lower())

    return {
        "loras": all_loras,
        "high_noise": high_noise,
        "low_noise": low_noise,
        "general": general,
        "by_category": by_category,
        "count": len(all_loras),
    }


@app.get("/loras/registry")
async def get_lora_registry():
    """Get all LoRAs enriched with registry metadata (trigger words, strengths, source URLs)."""
    from lora_scanner import lora_cache

    all_loras = lora_cache.get_all()
    return {
        "loras": [lora_cache.to_dict(l) for l in all_loras],
        "count": len(all_loras),
        "registry_count": sum(1 for l in all_loras if l.registry is not None),
    }


@app.post("/loras/validate")
async def validate_lora_config(request: Request):
    """Validate LoRA usage: check trigger words in prompt, strength ranges, dual-noise pairs.

    Body: {"loras": [{"filename": "...", "strength": 1.0}], "positive_prompt": "..."}
    """
    from lora_scanner import validate_lora_batch
    from dataclasses import asdict

    body = await request.json()
    loras = body.get("loras", [])
    prompt = body.get("positive_prompt", "")

    if not loras:
        return {"validations": [], "all_valid": True}

    results = validate_lora_batch(loras, prompt)
    return {
        "validations": [asdict(v) for v in results],
        "all_valid": all(v.is_valid for v in results),
    }


@app.post("/ai-suggest")
async def ai_suggest_settings(request: Request, user: User = Depends(get_current_user)):
    """Analyze current generation settings with LLM and suggest improvements.

    Takes current form state (prompt, LoRAs, resolution, etc.) and available LoRA
    registry data. Returns actionable suggestions the user can accept/reject.

    Body: {
        "prompt": str,
        "negative_prompt": str,
        "tool": "i2v" | "t2v",
        "model_mode": str,
        "resolution": str,
        "steps": int,
        "cfg": float,
        "fps": int,
        "duration": int,
        "loras": [{"filename": str, "strength": float}],
        "model": str | null  # LLM model override
    }
    """

    body = await request.json()
    prompt = body.get("prompt", "").strip()
    negative_prompt = body.get("negative_prompt", "").strip()
    tool = body.get("tool", "i2v")
    model_mode = body.get("model_mode", "")
    resolution = body.get("resolution", "")
    steps = body.get("steps", 6)
    cfg = body.get("cfg", 3.0)
    fps = body.get("fps", 16)
    duration = body.get("duration", 5)
    current_loras = body.get("loras", [])
    model_override = body.get("model")

    if not prompt:
        raise HTTPException(
            status_code=400, detail="Prompt is required for suggestions"
        )

    # Load LoRA registry for context
    from lora_scanner import lora_cache

    all_loras = lora_cache.get_all()

    # Map model_mode to base_model for LoRA filtering. Model modes are the live
    # I2V/T2V families (MiniMax-H3, LTX-2.3); Wan 2.2 was retired 2026-10-01 and
    # its parked LoRAs must not be offered as suggestions.
    BASE_MODEL_MAP = {
        "minimax_h3": "minimax_h3",
        "minimax_h3_local": "minimax_h3",
        "ltx2": "ltx",
        "ltx23": "ltx",
    }
    required_base = BASE_MODEL_MAP.get(model_mode, "")

    # Build compact LoRA catalog for LLM context — minimal fields to keep prompt small
    # STRICT filtering: only include LoRAs confirmed compatible with current tool+model
    lora_catalog = []
    for lora in all_loras:
        lora_base = lora.base_model or (
            lora.registry.base_model if lora.registry else ""
        )

        # Skip LoRAs with unknown base model — they're unverified and can't be applied
        if required_base and not lora_base:
            continue
        # Skip LoRAs that don't match the required base model
        if required_base and lora_base and lora_base != required_base:
            continue
        # Skip LoRAs whose registry modes don't include this tool
        if lora.registry and lora.registry.modes and tool not in lora.registry.modes:
            continue

        # Determine noise_level for frontend apply logic
        noise = lora.noise_level
        if not noise:
            # Infer from filename if scanner missed it
            lower_name = lora.filename.lower()
            lower_path = lora.path.lower()
            if any(
                k in lower_name or k in lower_path
                for k in ("high", "_h_", "-h-", "_hn", "-hn")
            ):
                noise = "high"
            elif any(
                k in lower_name or k in lower_path
                for k in ("low", "_l_", "-l-", "_ln", "-ln")
            ):
                noise = "low"

        entry = {
            "filename": lora.path,
            "name": lora.registry.display_name if lora.registry else lora.name,
            "noise_level": noise or "single",  # "high", "low", or "single" (non-paired)
        }
        if lora.registry:
            if lora.registry.trigger_words:
                entry["trigger_words"] = lora.registry.trigger_words
            if lora.registry.trigger_mode and lora.registry.trigger_mode != "none":
                entry["trigger_mode"] = lora.registry.trigger_mode
            entry["strength"] = lora.registry.recommended_strength
        lora_catalog.append(entry)

    # Build current settings summary
    current_lora_info = []
    for lc in current_loras:
        fn = lc.get("filename", "")
        strength = lc.get("strength", 1.0)
        # Find registry info
        reg_info = next(
            (l for l in all_loras if l.path == fn or l.filename == fn), None
        )
        info = {"filename": fn, "strength": strength}
        if reg_info and reg_info.registry:
            info["trigger_words"] = reg_info.registry.trigger_words
            info["trigger_mode"] = reg_info.registry.trigger_mode
            info["recommended_strength"] = reg_info.registry.recommended_strength
        current_lora_info.append(info)

    # Model-specific constraints for the LLM
    MODEL_CONSTRAINTS = {
        "minimax_h3": {
            "cfg_range": "1.0 ONLY — MiniMax-H3 samples with a BasicGuider, there is no classifier-free guidance. Do NOT suggest CFG changes.",
            "steps_range": "4 (turbo draft), 8 (turbo standard) or 20 (non-turbo full) — fixed by the selected model variant",
            "notes": "MiniMax-H3 renders video WITH native stereo audio in one pass at a fixed 24 fps and has no negative prompt; steer the result through the positive prompt (including the audio you want).",
        },
        "minimax_h3_local": {
            "cfg_range": "1.0 ONLY — MiniMax-H3 samples with a BasicGuider, there is no classifier-free guidance. Do NOT suggest CFG changes.",
            "steps_range": "20 (the local backend always runs the official non-turbo weights)",
            "notes": "MiniMax-H3 on the local ComfyUI node: fixed 24 fps, native stereo audio, no negative prompt.",
        },
        "ltx2": {
            "cfg_range": "1.0 ONLY — DO NOT suggest changing CFG. LTX 2.3 distilled is trained without classifier-free guidance. Any value above 1.0 DEGRADES quality.",
            "steps_range": "6-10 (default 8, distilled model needs few steps)",
            "notes": "LTX 2.3 distilled model. CFG must stay at 1.0. Do NOT suggest CFG changes.",
        },
        "ltx23": {
            "cfg_range": "1.0 ONLY — DO NOT suggest changing CFG.",
            "steps_range": "6-10 (default 8)",
            "notes": "LTX 2.3 distilled. CFG must stay at 1.0.",
        },
    }
    constraints = MODEL_CONSTRAINTS.get(model_mode, {})
    constraints_text = ""
    if constraints:
        constraints_text = f"\nModel constraints for {model_mode}:\n- CFG: {constraints['cfg_range']}\n- Steps: {constraints['steps_range']}\n- {constraints['notes']}"

    system_prompt = f"""You are an AI video generation settings optimizer. Analyze user settings and suggest concrete improvements. Max 6 suggestions. Output ONLY a valid JSON array.
{constraints_text}

CRITICAL RULES:
- ONLY suggest LoRAs from the "Available LoRAs" list. Do NOT invent LoRA filenames.
- Each LoRA has a noise_level: "high", "low", or "single". Include it in lora_add suggestions.
- Live families (MiniMax-H3, LTX-2.3) use single-stage LoRAs. The dual-noise high+low pairing was specific to Wan 2.2, which is retired — never invent high/low pairs.
- Do NOT suggest lora_trigger separately when lora_add already includes trigger_words — the frontend handles trigger word injection automatically.
- Only suggest lora_trigger for LoRAs that are ALREADY active but missing trigger words in the prompt.

Each suggestion: {{"id":"s1","type":"TYPE","title":"Short title","description":"Why","priority":"high|medium|low","apply":{{...}}}}

Types and apply shapes:
- prompt_add: {{"text":"append this"}}
- prompt_replace: {{"find":"old","replace":"new"}}
- negative_add: {{"text":"append this"}}
- lora_add: {{"filename":"exact_path.safetensors","strength":1.0,"noise_level":"high|low|single","trigger_words":["word"]}}
- lora_strength: {{"filename":"exact_path.safetensors","new_strength":0.8}}
- lora_trigger: {{"text":"trigger words to add","lora_filename":"exact_path.safetensors"}}
- setting_change: {{"setting":"steps|cfg|fps|resolution","value":6}}"""

    user_prompt = f"""Analyze these {tool.upper()} settings and suggest improvements.

Tool: {tool.upper()}, Model: {model_mode}, Resolution: {resolution}
Steps: {steps}, CFG: {cfg}, FPS: {fps}, Duration: {duration}s
Prompt: "{prompt}"
Negative: "{negative_prompt[:200]}"

Active LoRAs: {json.dumps(current_lora_info, separators=(",", ":")) if current_lora_info else "None"}

Available LoRAs (suggest from these only):
{json.dumps(lora_catalog, separators=(",", ":"))}

Focus on: missing trigger words, strength adjustments, matching LoRAs not yet active, prompt improvements. Return JSON array."""

    # Determine LLM model — prefer Gemma 4 (fast MoE, good at structured JSON)
    AI_SUGGEST_MODEL = "Huihui-gemma-4-26B-A4B-it-abliterated"
    ai_settings = load_ai_settings()
    model = model_override or AI_SUGGEST_MODEL

    # Gemma 4 26B needs ~14GB VRAM — free ComfyUI first
    from guardian_client import (
        wait_for_comfyui_idle,
        free_comfyui_vram as _free_comfy_vram,
    )

    await wait_for_comfyui_idle()
    await _free_comfy_vram()

    # Retry loop for 503 (Guardian reloading model)
    max_retries = 3
    retry_delay = 15
    data = None
    base_url = _require_guardian_base()

    for attempt in range(max_retries):
        try:
            async with httpx.AsyncClient(
                timeout=300.0, headers=_guardian_headers()
            ) as client:
                resp = await client.post(
                    f"{base_url}/v1/chat/completions",
                    json={
                        "model": model,
                        "messages": [
                            {"role": "system", "content": system_prompt},
                            {"role": "user", "content": user_prompt},
                        ],
                        "temperature": 0.3,
                    },
                )

                if resp.status_code == 503 and attempt < max_retries - 1:
                    logger.info(
                        f"⏳ Guardian 503 (model loading), retry {attempt + 1}/{max_retries} in {retry_delay}s..."
                    )
                    await asyncio.sleep(retry_delay)
                    continue

                resp.raise_for_status()
                data = resp.json()
                break

        except httpx.ReadTimeout:
            if attempt < max_retries - 1:
                logger.warning(
                    f"⏳ AI suggest timeout, retry {attempt + 1}/{max_retries}..."
                )
                continue
            logger.error("AI suggest error: LLM request timed out after retries")
            raise HTTPException(
                status_code=504,
                detail="LLM took too long to respond. Try again or use a shorter prompt.",
            )
        except httpx.ConnectError:
            raise HTTPException(status_code=503, detail="Guardian LLM not available")
        except Exception as e:
            if "503" in str(e) and attempt < max_retries - 1:
                logger.info(
                    f"⏳ Guardian 503, retry {attempt + 1}/{max_retries} in {retry_delay}s..."
                )
                await asyncio.sleep(retry_delay)
                continue
            raise

    if data is None:
        raise HTTPException(
            status_code=503,
            detail="Guardian still loading model after retries — try again",
        )

    try:
        finish_reason = data.get("choices", [{}])[0].get("finish_reason", "unknown")
        logger.info(
            f"🐛 AI suggest LLM responded: finish_reason={finish_reason}, model={data.get('model', '?')}"
        )

        msg = data["choices"][0]["message"]
        content = (msg.get("content") or msg.get("reasoning_content", "")).strip()
        content = _strip_think_tags(content)
        logger.info(
            f"🐛 AI suggest LLM response ({len(content)} chars, finish={finish_reason}): {content[:300]}"
        )

        # Parse JSON from response (handle markdown code blocks)
        if not content:
            detail = (
                "LLM returned empty response"
                + (" (hit token limit)" if finish_reason == "length" else "")
                + ". Try again."
            )
            logger.warning(f"AI suggest: {detail}")
            return JSONResponse(status_code=502, content={"detail": detail})
        if content.startswith("```"):
            # Remove markdown code fences
            lines = content.split("\n")
            lines = [l for l in lines if not l.strip().startswith("```")]
            content = "\n".join(lines).strip()

        # Try to extract JSON array if LLM added extra text around it
        if not content.startswith("["):
            start = content.find("[")
            end = content.rfind("]")
            if start != -1 and end != -1:
                content = content[start : end + 1]

        suggestions = json.loads(content)
        if not isinstance(suggestions, list):
            suggestions = []

        # Validate and sanitize suggestions
        valid_types = {
            "prompt_add",
            "prompt_replace",
            "negative_add",
            "lora_add",
            "lora_strength",
            "lora_trigger",
            "setting_change",
        }
        sanitized = []
        for s in suggestions:
            if isinstance(s, dict) and s.get("type") in valid_types and "apply" in s:
                sanitized.append(
                    {
                        "id": s.get("id", f"s{len(sanitized)}"),
                        "type": s["type"],
                        "title": s.get("title", "Suggestion"),
                        "description": s.get("description", ""),
                        "priority": s.get("priority", "medium"),
                        "apply": s["apply"],
                        "checked": True,
                    }
                )
        sanitized.sort(
            key=lambda x: {"high": 0, "medium": 1, "low": 2}.get(x["priority"], 1)
        )

        return {
            "suggestions": sanitized,
            "model_used": model,
            "settings_analyzed": {
                "tool": tool,
                "model_mode": model_mode,
                "resolution": resolution,
                "active_loras": len(current_loras),
            },
        }

    except json.JSONDecodeError as e:
        logger.error(f"Failed to parse LLM suggestions JSON: {e}")
        raise HTTPException(
            status_code=502, detail="LLM returned invalid suggestion format"
        )
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"AI suggest error: {type(e).__name__}: {e}")
        raise HTTPException(status_code=500, detail="AI suggestion failed")


# =============================================================================
# ComfyUI Queue Management Endpoints
# =============================================================================

# In-memory store for active jobs submitted through Oelala
# Maps prompt_id -> {status, prompt, created_at, output_path, ...}
active_jobs = {}

# V2 generation router and MiniMax-H3 sequence orchestration state.
_v2_gen_router = None
_h3_sequence_store: Optional[H3SequenceStore] = None
_h3_sequence_tasks: dict[str, asyncio.Task] = {}

# Terminal RunPod statuses that leave a cloud job failed and eligible for a refund.
_CLOUD_TERMINAL_FAILURE_STATUSES = frozenset(
    {"FAILED", "CANCELLED", "TIMED_OUT", "EXPIRED"}
)


def _cloud_job_needs_refund(job_info: dict) -> bool:
    """Return True when a terminal-failed cloud job was charged but not refunded."""
    try:
        credits_required = int(job_info.get("credits_required") or 0)
    except (TypeError, ValueError):
        return False
    return (
        job_info.get("compute_target") == "cloud"
        and bool(job_info.get("_cloud_completed"))
        and job_info.get("_cloud_status") in _CLOUD_TERMINAL_FAILURE_STATUSES
        and bool(job_info.get("user_id"))
        and credits_required > 0
        and not job_info.get("_credit_refunded")
    )


# Last observed local ComfyUI queue availability (None = not polled yet). Used
# to log one warning/info on state transitions instead of once per 3s poll.
_local_comfyui_queue_available: Optional[bool] = None

# Store for pending post-processing chains
# Maps prompt_id -> [{type: "upscale", scale: 2}, {type: "interpolate", target_fps: 60}]
pending_post_processing = {}

# Persistence file for cloud jobs (survives backend restarts)
CLOUD_JOBS_FILE = paths.data_dir() / "cloud_jobs.json"


def _persist_cloud_jobs() -> None:
    """Save active cloud jobs to disk so they survive backend restarts."""
    try:
        cloud_jobs = {
            pid: info
            for pid, info in active_jobs.items()
            if info.get("compute_target") == "cloud"
            and (not info.get("_cloud_completed") or _cloud_job_needs_refund(info))
        }
        if not cloud_jobs:
            # Remove file if no active cloud jobs
            if CLOUD_JOBS_FILE.exists():
                CLOUD_JOBS_FILE.unlink()
            return
        # Filter out non-serializable keys
        serializable = {}
        for pid, info in cloud_jobs.items():
            serializable[pid] = {
                k: v
                for k, v in info.items()
                if not k.startswith("_")
                or k
                in (
                    "_cloud_status",
                    "_start_time",
                    "_cloud_completed",
                    "_cloud_error",
                    "_credit_refunded",
                    "_refund_attempts",
                    "_refund_next_attempt_at",
                )
            }
        CLOUD_JOBS_FILE.parent.mkdir(parents=True, exist_ok=True)
        with open(CLOUD_JOBS_FILE, "w") as f:
            json.dump(serializable, f, indent=2)
        logger.debug(f"☁️ Persisted {len(serializable)} cloud job(s) to disk")
    except Exception as e:
        logger.warning(f"⚠️ Failed to persist cloud jobs: {e}")


def _restore_cloud_jobs() -> int:
    """Restore cloud jobs from disk on startup. Returns count restored."""
    if not CLOUD_JOBS_FILE.exists():
        return 0
    try:
        with open(CLOUD_JOBS_FILE, "r") as f:
            saved_jobs = json.load(f)
        count = 0
        for pid, info in saved_jobs.items():
            if pid not in active_jobs:
                if not info.get("_start_time"):
                    created_at = info.get("created_at")
                    if created_at:
                        try:
                            info["_start_time"] = datetime.strptime(
                                created_at, "%Y%m%d_%H%M%S"
                            ).timestamp()
                        except Exception:
                            info["_start_time"] = time.time()
                    else:
                        info["_start_time"] = time.time()
                active_jobs[pid] = info
                count += 1
                logger.info(
                    f"☁️ Restored cloud job: {pid} (RunPod: {info.get('runpod_job_id', '?')})"
                )
        if count > 0:
            logger.info(f"☁️ Restored {count} cloud job(s) from previous session")
        return count
    except Exception as e:
        logger.warning(f"⚠️ Failed to restore cloud jobs: {e}")
        return 0


# Restore cloud jobs on module load
_restore_cloud_jobs()

# ── Background cloud job poller ─────────────────────────────────────────
# Polls active (non-completed) cloud jobs every CLOUD_POLL_INTERVAL seconds
# so completions are processed even if the frontend isn't watching.
CLOUD_POLL_INTERVAL = int(os.getenv("CLOUD_POLL_INTERVAL", "10"))
# Max age before a cloud job is considered abandoned (2 hours)
CLOUD_JOB_MAX_AGE = int(os.getenv("CLOUD_JOB_MAX_AGE", "7200"))
CLOUD_REFUND_RETRY_BASE_SECONDS = int(
    os.getenv("CLOUD_REFUND_RETRY_BASE_SECONDS", "30")
)
CLOUD_REFUND_RETRY_MAX_SECONDS = int(
    os.getenv("CLOUD_REFUND_RETRY_MAX_SECONDS", "3600")
)
CLOUD_REFUND_RECONCILE_BATCH = int(os.getenv("CLOUD_REFUND_RECONCILE_BATCH", "25"))

_cloud_poller_task: Optional[asyncio.Task] = None
_refund_inflight: set[str] = set()


async def _cloud_job_poller() -> None:
    """Background task: poll active cloud jobs and reconcile pending refunds."""
    logger.info(f"☁️ Cloud job poller started (interval={CLOUD_POLL_INTERVAL}s)")
    while True:
        try:
            await asyncio.sleep(CLOUD_POLL_INTERVAL)
            await _reconcile_pending_cloud_refunds()

            if _runpod:
                # Collect cloud jobs that need polling
                cloud_jobs = {
                    pid: info
                    for pid, info in active_jobs.items()
                    if info.get("compute_target") == "cloud"
                    and not info.get("_cloud_completed")
                }
                if cloud_jobs:
                    logger.debug(
                        f"☁️ Background poll: {len(cloud_jobs)} active cloud job(s)"
                    )

                    for prompt_id, job_info in list(cloud_jobs.items()):
                        try:
                            # Check if job is too old (RunPod may have purged it)
                            job_age = time.time() - float(
                                job_info.get("_start_time", time.time())
                            )
                            if job_age > CLOUD_JOB_MAX_AGE:
                                logger.warning(
                                    f"☁️ Expiring stale cloud job {prompt_id} "
                                    f"(age={int(job_age)}s, runpod={job_info.get('runpod_job_id')})"
                                )
                                error_msg = f"Cloud job expired (age {int(job_age)}s exceeds {CLOUD_JOB_MAX_AGE}s limit)"
                                active_jobs[prompt_id]["_cloud_completed"] = True
                                active_jobs[prompt_id]["_cloud_status"] = "EXPIRED"
                                active_jobs[prompt_id]["_cloud_error"] = error_msg
                                _cloud_completed_cache[prompt_id] = {
                                    "prompt_id": prompt_id,
                                    "status": "failed",
                                    "error": error_msg,
                                    "compute_target": "cloud",
                                }
                                record_generation_complete(
                                    prompt_id, success=False, error=error_msg
                                )
                                await _refund_cloud_job_credits(
                                    prompt_id, job_info, error_msg
                                )
                                _persist_cloud_jobs()
                                await _emit_v2_terminal_webhook(
                                    prompt_id,
                                    job_info,
                                    _cloud_completed_cache[prompt_id],
                                )
                                continue

                            result = await _handle_cloud_job_status(prompt_id, job_info)
                            status = result.get("status")
                            if status in ("completed", "failed"):
                                logger.info(
                                    f"☁️ Background poll resolved {prompt_id}: {status}"
                                )
                        except Exception as e:
                            logger.warning(
                                f"☁️ Background poll error for {prompt_id}: {e}"
                            )
                        # Small delay between individual polls to avoid hammering RunPod
                        await asyncio.sleep(2)

            # Cleanup: remove completed cloud jobs from active_jobs after 5 min
            # (keeps them briefly so frontend can read the final status). Keep
            # failed jobs that still owe a refund until reconciliation finishes.
            CLOUD_CLEANUP_DELAY = 300  # 5 minutes
            stale_ids = [
                pid
                for pid, info in active_jobs.items()
                if info.get("compute_target") == "cloud"
                and info.get("_cloud_completed")
                and not _cloud_job_needs_refund(info)
                and (time.time() - float(info.get("_start_time", time.time())))
                > CLOUD_CLEANUP_DELAY
            ]
            for pid in stale_ids:
                del active_jobs[pid]
                logger.debug(f"☁️ Cleaned up completed cloud job {pid} from memory")

        except asyncio.CancelledError:
            logger.info("☁️ Cloud job poller stopping")
            break
        except Exception as e:
            logger.error(f"☁️ Cloud poller unexpected error: {e}")
            await asyncio.sleep(10)


def _get_cached_local_result(
    prompt_id: str, user_id: Optional[str] = None
) -> Optional[dict]:
    """Return a cached local result when it belongs to the requesting user."""

    result = _local_completed_cache.get(prompt_id)
    if not result:
        return None
    if user_id is not None and result.get("user_id") != user_id:
        return None
    return {k: v for k, v in result.items() if k != "_cached_at"}


def _local_job_history_error(job_data: dict) -> Optional[str]:
    """Return ComfyUI's failure message when a history entry ended in error."""
    status = job_data.get("status") or {}
    if not isinstance(status, dict):
        return None
    status_str = str(status.get("status_str") or "").lower()
    messages = status.get("messages") or []
    for message in messages:
        if not isinstance(message, (list, tuple)) or len(message) < 2:
            continue
        msg_type, payload = message[0], message[1]
        if msg_type not in ("execution_error", "execution_interrupted"):
            continue
        detail = payload if isinstance(payload, dict) else {}
        error = detail.get("exception_message") or detail.get("exception_type")
        if not error:
            error = (
                "ComfyUI execution interrupted"
                if msg_type == "execution_interrupted"
                else "ComfyUI execution failed"
            )
        return str(error)
    if status_str in ("error", "failed"):
        return "ComfyUI execution failed"
    return None


async def _emit_v2_terminal_webhook(
    prompt_id: str, job_info: dict, result: dict
) -> None:
    """Emit job.completed/job.failed once for a terminal V2 job.

    Covers local V2 jobs (``_resolve_local_job_result``) and cloud/RunPod V2
    jobs (``_handle_cloud_job_status``, queue timeout, purged/expired and
    background-poller expiry paths). Only V2-tracked jobs (``source == "v2"``)
    emit; legacy non-V2 entries and non-terminal results are skipped. The
    job-keyed ``claim_job_event`` guard makes repeated status polls, poller
    resolutions and cache-evicted re-resolutions at-most-once within this
    process. Webhook failures are logged and never block status resolution.

    Durability gap (known, out of scope for issue #466): claims are
    process-local memory, so a backend restart forgets them. A cloud job
    restored from ``cloud_jobs.json`` and re-resolved after a restart can
    emit its terminal event again. Durable claims/persisted event state need
    a separate persistence/migration decision.
    """
    if job_info.get("source") != "v2":
        return
    status = result.get("status")
    if status not in ("completed", "failed"):
        return
    user_id = job_info.get("user_id") or result.get("user_id")
    if not user_id:
        return
    try:
        from webhook_service import (
            WebhookEvent,
            claim_job_event,
            trigger_job_completed,
            trigger_job_failed,
        )
    except ImportError as exc:  # pragma: no cover - deployment without webhooks
        logger.warning(f"⚠️ Webhook service unavailable: {exc}")
        return

    event_type = (
        WebhookEvent.JOB_COMPLETED if status == "completed" else WebhookEvent.JOB_FAILED
    )
    if not claim_job_event(prompt_id, event_type):
        return

    job_type = str(
        job_info.get("job_type") or job_info.get("_job_type") or "generation"
    )
    try:
        if status == "completed":
            start_time = job_info.get("_start_time")
            processing_time = (
                round(max(0.0, time.time() - float(start_time)), 2)
                if start_time
                else None
            )
            compute_target = str(
                job_info.get("compute_target")
                or result.get("compute_target")
                or "local"
            )
            metadata = {"compute_target": compute_target}
            if job_info.get("adapter_name"):
                metadata["adapter_name"] = job_info["adapter_name"]
            await trigger_job_completed(
                user_id=str(user_id),
                job_id=prompt_id,
                job_type=job_type,
                output_url=result.get("url"),
                processing_time_seconds=processing_time,
                metadata=metadata,
            )
        else:
            await trigger_job_failed(
                user_id=str(user_id),
                job_id=prompt_id,
                job_type=job_type,
                error=str(result.get("error") or "Generation failed"),
            )
    except Exception as exc:
        logger.warning(
            f"⚠️ Failed to trigger {event_type} webhook for {prompt_id}: {exc}"
        )


def _release_v2_webhook_claims(prompt_ids: list[str]) -> None:
    """Drop V2 webhook dedupe claims once jobs are unresolvable.

    Local jobs release when their result cache is discarded or they are
    cancelled without a cached result; cloud jobs release when dismissed
    before any completed result was cached.
    """
    if not prompt_ids:
        return
    try:
        from webhook_service import release_job_event_claims
    except ImportError:  # pragma: no cover - deployment without webhooks
        return
    for prompt_id in prompt_ids:
        release_job_event_claims(prompt_id)


async def _resolve_local_job_result(prompt_id: str, job_info: dict) -> Optional[dict]:
    """Resolve a local ComfyUI job from history and trigger upload when ready."""
    import requests

    cached = _get_cached_local_result(prompt_id)
    if cached is not None:
        return cached

    # Resolve the ComfyUI client that actually ran the job. The backend_id
    # attached at dispatch drives it via the compute backend inventory (any
    # enabled comfyui backend, e.g. a second server running MiniMax-H3).
    adapter_name = job_info.get("adapter_name", "")
    backend_id = job_info.get("backend_id")
    comfyui = None
    if backend_id:
        try:
            from src.backend.comfyui_client import (
                get_comfyui_client_for_backend as _gcfb,
            )
            from src.backend.generation.compute_backends import get_backend

            _backend = get_backend(backend_id)
            if _backend is not None:
                comfyui = _gcfb(_backend)
        except Exception:
            # Keep good diagnostics: if resolving the configured backend fails
            # (bad inventory entry, import error, ...), log it with the
            # backend_id before falling back so polling/downloads never silently
            # hit the wrong ComfyUI server without breadcrumbs.
            logger.warning(
                f"⚠️ Failed to resolve ComfyUI client for backend_id={backend_id}; "
                "falling back",
                exc_info=True,
            )
            comfyui = None
    if comfyui is None:
        comfyui = get_comfyui_client()
    if comfyui is None:
        return None
    comfyui_base = comfyui.base_url

    history_resp = await asyncio.to_thread(
        requests.get,
        f"{comfyui_base}/history/{quote(prompt_id, safe='')}",
        timeout=5,
    )
    if history_resp.status_code != 200:
        return None

    history = history_resp.json()
    if prompt_id not in history:
        return None

    job_data = history[prompt_id]
    error_msg = _local_job_history_error(job_data)
    if error_msg:
        _local_log = format_comfyui_history_log(prompt_id, job_data)
        record_generation_complete(
            prompt_id, success=False, error=error_msg, log_text=_local_log
        )
        result = {
            **job_info,
            "prompt_id": prompt_id,
            "status": "failed",
            "error": error_msg,
            "compute_target": "local",
            "url": None,
            "signed_url": None,
            "storage_path": None,
            "_cached_at": time.time(),
        }
        _local_completed_cache[prompt_id] = result
        await _emit_v2_terminal_webhook(prompt_id, job_info, result)
        return _get_cached_local_result(prompt_id)

    outputs = job_data.get("outputs", {})

    output_video = None
    output_image = None
    output_audio = None
    for node_output in outputs.values():
        if "gifs" in node_output and output_video is None:
            for gif in node_output["gifs"]:
                if gif.get("type") == "output":
                    output_video = gif
                    break
        # SaveVideo (MiniMax-H3 local) writes the mp4 under the "images" key
        # (node output) with a .mp4 filename — recognise it as a video.
        if (
            output_video is None
            and "images" in node_output
            and node_output.get("images")
        ):
            for img in node_output["images"]:
                if img.get("type") == "output" and str(
                    img.get("filename", "")
                ).lower().endswith((".mp4", ".webm", ".mov", ".mkv")):
                    output_video = img
                    break
        if "images" in node_output and output_image is None:
            for img in node_output["images"]:
                if img.get("type") == "output" and not str(
                    img.get("filename", "")
                ).lower().endswith((".mp4", ".webm", ".mov", ".mkv")):
                    output_image = (
                        f"/comfyui/output/{_safe_filename(img.get('filename'))}"
                    )
                    break
        if "audio" in node_output and output_audio is None:
            for audio in node_output["audio"]:
                if audio.get("type") == "output":
                    output_audio = (
                        f"/comfyui/output/{_safe_filename(audio.get('filename'))}"
                    )
                    break

    # If the video was found as an output record (SaveVideo / VHS), try to
    # download it from the job's ComfyUI server so we have a local file to
    # upload. For a remote compute backend (e.g. MiniMax-H3 on a second
    # server) the file is NOT on ai-kvm2, so this download is required.
    if output_video and isinstance(output_video, dict):
        vf = output_video.get("filename")
        output_filename = _safe_filename(vf) if vf else None
        if output_filename:
            dl_params = {
                "filename": vf,
                "subfolder": output_video.get("subfolder", ""),
                "type": output_video.get("type", "output"),
            }
            try:
                dl_resp = await asyncio.to_thread(
                    requests.get,
                    f"{comfyui_base}/view",
                    params=dl_params,
                    timeout=15,
                )
                if dl_resp.status_code == 200:
                    out_dir = Path(COMFYUI_OUTPUT_DIR)
                    out_dir.mkdir(parents=True, exist_ok=True)
                    out_path = out_dir / output_filename
                    out_path.write_bytes(dl_resp.content)
                    output_video = f"/comfyui/output/{output_filename}"
                else:
                    logger.warning(
                        f"⚠️ Failed to download {output_filename}: HTTP {dl_resp.status_code}"
                    )
                    output_video = None
            except Exception as e:
                logger.error(
                    f"❌ Failed to download {output_filename} from {comfyui_base}: {e}"
                )
                output_video = None

    storage_path = None
    signed_url = None
    if comfyui and (output_video or output_image or output_audio):
        if output_video:
            output_type = "video"
            output_filename = output_video.split("/")[-1]
        elif output_image:
            output_type = "image"
            output_filename = output_image.split("/")[-1]
        else:
            output_type = "audio"
            output_filename = output_audio.split("/")[-1]

        output_path = _safe_child_path(COMFYUI_OUTPUT_DIR, output_filename)

        if prompt_id in pending_post_processing:
            chain_info = pending_post_processing.pop(prompt_id)
            logger.info(f"🔄 Continuing post-processing chain for {prompt_id}")
            await trigger_post_processing_chain(
                prompt_id=prompt_id,
                video_path=str(output_path),
                post_processing=chain_info["steps"],
                user_id=chain_info["user_id"],
                post_audio_path=chain_info.get("post_audio_path"),
            )
        elif job_info.get("post_processing") and output_video:
            logger.info(f"🔄 Starting post-processing chain for {prompt_id}")
            await trigger_post_processing_chain(
                prompt_id=prompt_id,
                video_path=str(output_path),
                post_processing=job_info["post_processing"],
                user_id=job_info.get("user_id", "unknown"),
                post_audio_path=job_info.get("post_audio_path"),
            )

        if output_path.exists():
            storage_path = await comfyui.on_job_complete_async(
                prompt_id, str(output_path), output_type
            )
            if storage_path:
                logger.info(
                    f"✅ Auto-uploaded {output_type} for job {prompt_id}: {storage_path}"
                )
                signed_url = get_signed_media_url(storage_path, expires_in=86400)

    _local_log = format_comfyui_history_log(prompt_id, job_data)
    record_generation_complete(prompt_id, success=True, log_text=_local_log)

    result = {
        "prompt_id": prompt_id,
        "status": "completed",
        "output_video": output_video,
        "output_image": output_image,
        "output_audio": output_audio,
        "url": signed_url or output_image or output_video or output_audio,
        "signed_url": signed_url,
        "storage_path": storage_path,
        **job_info,
        "_cached_at": time.time(),
    }
    _local_completed_cache[prompt_id] = result
    await _emit_v2_terminal_webhook(prompt_id, job_info, result)
    return _get_cached_local_result(prompt_id)


async def _local_job_poller() -> None:
    """Background task: resolve local ComfyUI completions without frontend polling."""

    logger.info(f"🖼️ Local job poller started (interval={LOCAL_JOB_POLL_INTERVAL}s)")
    while True:
        try:
            await asyncio.sleep(LOCAL_JOB_POLL_INTERVAL)

            local_jobs = {
                pid: info
                for pid, info in active_jobs.items()
                if info.get("compute_target") == "local"
            }

            for prompt_id, job_info in list(local_jobs.items()):
                try:
                    result = await _resolve_local_job_result(prompt_id, job_info)
                    if result and result.get("status") in ("completed", "failed"):
                        active_jobs.pop(prompt_id, None)
                        logger.info(
                            f"🖼️ Background poll resolved {prompt_id}: {result.get('status')}"
                        )
                except Exception as e:
                    logger.warning(f"🖼️ Background poll error for {prompt_id}: {e}")
                await asyncio.sleep(0.5)

            stale_ids = [
                pid
                for pid, result in _local_completed_cache.items()
                if (time.time() - float(result.get("_cached_at", time.time())))
                > LOCAL_COMPLETED_CACHE_TTL
            ]
            for pid in stale_ids:
                del _local_completed_cache[pid]
            _release_v2_webhook_claims(stale_ids)

        except asyncio.CancelledError:
            logger.info("🖼️ Local job poller stopping")
            break
        except Exception as e:
            logger.error(f"🖼️ Local poller unexpected error: {e}")
            await asyncio.sleep(10)


# Generation stats file for analysis
GENERATION_STATS_FILE = paths.data_dir() / "generation_stats.json"


def load_generation_stats() -> list:
    """Load generation stats from file"""
    if GENERATION_STATS_FILE.exists():
        try:
            with open(GENERATION_STATS_FILE, "r") as f:
                return json.load(f)
        except Exception as e:
            logger.warning(f"Failed to load generation stats: {e}")
    return []


def save_generation_stat(stat: dict) -> bool:
    """Append a generation stat to the stats file"""
    try:
        GENERATION_STATS_FILE.parent.mkdir(parents=True, exist_ok=True)
        stats = load_generation_stats()
        stats.append(stat)
        # Keep only last 10000 entries to prevent file from growing too large
        if len(stats) > 10000:
            stats = stats[-10000:]
        with open(GENERATION_STATS_FILE, "w") as f:
            json.dump(stats, f, indent=2)
        return True
    except Exception as e:
        logger.error(f"Failed to save generation stat: {e}")
        return False


def record_generation_start(prompt_id: str, job_info: dict) -> None:
    """Record the start of a generation job"""
    import time

    if prompt_id in active_jobs:
        active_jobs[prompt_id]["_start_time"] = time.time()
        active_jobs[prompt_id]["_job_type"] = job_info.get("job_type", "unknown")
        # Persist user_id so record_generation_complete can upload log to user bucket
        if "user_id" in job_info:
            active_jobs[prompt_id]["user_id"] = job_info["user_id"]


def track_v2_local_job(prompt_id: str, job_info: dict) -> None:
    """Register a queued local V2 job in active_jobs for queue/status polling."""

    active_jobs[prompt_id] = {
        "prompt_id": prompt_id,
        "user_id": job_info.get("user_id"),
        "prompt": job_info.get("prompt", ""),
        "job_type": job_info.get("job_type", "unknown"),
        "model_name": job_info.get("model_name") or job_info.get("model_type"),
        "model_type": job_info.get("model_type"),
        "resolution": job_info.get("resolution"),
        "aspect_ratio": job_info.get("aspect_ratio"),
        "num_frames": job_info.get("num_frames"),
        "fps": job_info.get("fps"),
        "steps": job_info.get("steps"),
        "cfg": job_info.get("cfg"),
        "sampler": job_info.get("sampler"),
        "scheduler": job_info.get("scheduler"),
        "adapter_name": job_info.get("adapter_name"),
        # The backend-scoped ComfyUI client holds the register_job metadata;
        # completion polling (_resolve_local_job_result) needs backend_id to
        # resolve the SAME client or the auto-upload is skipped (404 outputs).
        "backend_id": job_info.get("backend_id"),
        "source": job_info.get("source", "v2"),
        "compute_target": "local",
        "created_at": datetime.now(timezone.utc).isoformat(),
    }
    record_generation_start(prompt_id, active_jobs[prompt_id])


async def track_v2_cloud_credits(prompt_id: str, amount: int) -> None:
    """Persist the deducted credit cost on a tracked cloud job for refunds.

    Cloud jobs are submitted (and persisted) before the router deducts credits,
    so the amount is attached here after a successful deduction. Every refund
    path reads ``credits_required`` from this record (issue #375).

    The background poller can observe a terminal failure in the window between
    submission and deduction. Now that the amount is known, catch up the refund
    exactly once for an already-failed job instead of leaving it unrefunded.
    """
    job = active_jobs.get(prompt_id)
    if not job or job.get("compute_target") != "cloud":
        return
    job["credits_required"] = amount
    # Persist before any catch-up await so the deducted amount is durable even
    # if the process restarts or the refund fails while awaiting.
    _persist_cloud_jobs()
    if _cloud_job_needs_refund(job):
        reason = job.get("_cloud_error") or "Cloud generation failed - credits refunded"
        try:
            await _refund_cloud_job_credits(prompt_id, job, reason)
        except Exception as exc:
            logger.error(f"❌ Cloud credit catch-up failed for {prompt_id}: {exc}")
        finally:
            _persist_cloud_jobs()


def record_generation_complete(
    prompt_id: str, success: bool = True, error: str = None, log_text: str = None
) -> None:
    """Record completion of a generation job and save stats + execution log to user bucket."""
    import time

    job_info = active_jobs.get(prompt_id, {})
    start_time = job_info.get("_start_time")

    if not start_time:
        logger.warning(f"No start time recorded for job {prompt_id}")
        return

    duration_seconds = time.time() - start_time

    stat = {
        "prompt_id": prompt_id,
        "timestamp": datetime.now().isoformat(),
        "duration_seconds": round(duration_seconds, 2),
        "success": success,
        "error": error,
        "job_type": job_info.get("_job_type", "unknown"),
        "resolution": job_info.get("resolution", "unknown"),
        "aspect_ratio": job_info.get("aspect_ratio", "unknown"),
        "num_frames": job_info.get("num_frames", 0),
        "fps": job_info.get("fps", 0),
        "steps": job_info.get("steps", 0),
        "model_mode": job_info.get("model_mode", "unknown"),
        "extend_mode": job_info.get("extend_mode", False),
        "clip_count": job_info.get("clip_count", 1),
        "lora_count": job_info.get("lora_count", 0),
        "cfg": job_info.get("cfg", 1.0),
    }

    save_generation_stat(stat)
    logger.info(
        f"📊 Generation stats recorded: {prompt_id} - {duration_seconds:.1f}s {'✅' if success else '❌'}"
    )

    # Save execution log to user's generation artifact bundle
    user_id = job_info.get("user_id")
    if user_id:
        status_str = "completed" if success else "failed"
        # Build log content: use provided log_text or generate a summary from stat
        if not log_text:
            log_lines = [
                f"prompt_id: {prompt_id}",
                f"status: {status_str}",
                f"timestamp: {stat['timestamp']}",
                f"duration_seconds: {stat['duration_seconds']}",
                f"job_type: {stat['job_type']}",
                f"resolution: {stat['resolution']}",
                f"num_frames: {stat['num_frames']}",
                f"model_mode: {stat['model_mode']}",
                f"steps: {stat['steps']}",
                f"compute_target: {job_info.get('compute_target', 'local')}",
            ]
            if error:
                log_lines.append(f"error: {error}")
            log_text = "\n".join(log_lines) + "\n"
        save_gen_logs(user_id, prompt_id, log_text, status_str, duration_seconds)


# LoRA download source: the configured mount when there is one, else the checkout's
# own directory, so a clone without an SSD still resolves files it holds itself.
LORA_DIR = paths.lora_ssd_dir() or paths.comfyui_loras_dir()

# HuggingFace CDN sources for LoRAs — faster than self-hosted download.
# Map: resolved_filename → {"repo": "user/repo", "path": "file_in_repo.safetensors"}
# LoRAs listed here are downloaded from HF CDN by RunPod workers.
# LoRAs NOT listed here fall back to self-hosted download via api.oelala.xyz.
LORA_HF_SOURCES: dict[str, dict[str, str]] = {
    "ltx/DR34ML4Y_LTXXX_PREVIEW_RC1.safetensors": {
        "repo": "m0nk111/oelala-loras",
        "path": "ltx/DR34ML4Y_LTXXX_PREVIEW_RC1.safetensors",
    },
    "ltx/LTX-2.3 - Ahegao Face v1.safetensors": {
        "repo": "m0nk111/oelala-loras",
        "path": "ltx/LTX-2.3 - Ahegao Face v1.safetensors",
    },
    "ltx/SexGod_Nudity_LTX23_v2_0.safetensors": {
        "repo": "m0nk111/oelala-loras",
        "path": "ltx/SexGod_Nudity_LTX23_v2_0.safetensors",
    },
    "ltx/bounceV2_LTX23_I2V.comfy.safetensors": {
        "repo": "m0nk111/oelala-loras",
        "path": "ltx/bounceV2_LTX23_I2V.comfy.safetensors",
    },
    "ltx/head_swap_v3_rank_adaptive_fro_098.safetensors": {
        "repo": "m0nk111/oelala-loras",
        "path": "ltx/head_swap_v3_rank_adaptive_fro_098.safetensors",
    },
    "ltx/ltx2.3_nsfw_furry.safetensors": {
        "repo": "m0nk111/oelala-loras",
        "path": "ltx/ltx2.3_nsfw_furry.safetensors",
    },
    "ltx/ltxdeepthroat_v01.safetensors": {
        "repo": "m0nk111/oelala-loras",
        "path": "ltx/ltxdeepthroat_v01.safetensors",
    },
    "ltx/sfbehind_LTX2_3_v0_1.safetensors": {
        "repo": "m0nk111/oelala-loras",
        "path": "ltx/sfbehind_LTX2_3_v0_1.safetensors",
    },
}
# HF token for private repos (optional — public repos don't need it)
HF_LORA_TOKEN = os.getenv("HF_LORA_TOKEN", "")

# Cache for completed cloud jobs (prevent re-processing on repeated polls)
_cloud_completed_cache: dict[str, dict] = {}
# Cache for completed local jobs so the frontend can still fetch the final result
# after the queue entry has been cleaned up.
_local_completed_cache: dict[str, dict] = {}

# Guard against cloud jobs that stay queued forever when RunPod never provisions a worker.
CLOUD_QUEUE_TIMEOUT_SECONDS = int(os.getenv("RUNPOD_QUEUE_TIMEOUT_SECONDS", "300"))
LOCAL_JOB_POLL_INTERVAL = int(os.getenv("LOCAL_JOB_POLL_INTERVAL", "3"))
LOCAL_COMPLETED_CACHE_TTL = int(os.getenv("LOCAL_COMPLETED_CACHE_TTL", "600"))
_local_poller_task: Optional[asyncio.Task] = None


def _lora_download_token(filename: str) -> str:
    """Generate HMAC-SHA256 token for LoRA download URL validation."""
    from src.backend.generation.lora_utils import lora_download_token

    return lora_download_token(filename)


def _resolve_lora_path(name: str) -> tuple[Path, str] | tuple[None, None]:
    """
    Resolve a LoRA name to its actual file path.
    Handles names with or without .safetensors extension,
    and LoRAs in subdirectories.

    Returns (full_path, filename) or (None, None) if not found.
    """
    try:
        name = _normalize_storage_key(name)
    except HTTPException:
        return None, None

    lora_root = LORA_DIR.resolve()

    # Try exact path first (may include extension and/or subdirectory)
    exact = (lora_root / name).resolve()
    if exact.is_file():
        try:
            return exact, str(exact.relative_to(lora_root))
        except ValueError:
            return None, None

    # Try adding .safetensors extension
    with_ext = (lora_root / f"{name}.safetensors").resolve()
    if with_ext.is_file():
        try:
            return with_ext, str(with_ext.relative_to(lora_root))
        except ValueError:
            return None, None

    if "/" in name:
        return None, None

    # Search subdirectories for exact filename match
    for match in lora_root.rglob(name):
        if match.is_file():
            return match, str(match.relative_to(lora_root))

    # Search subdirectories with extension added
    for match in lora_root.rglob(f"{name}.safetensors"):
        if match.is_file():
            return match, str(match.relative_to(lora_root))

    return None, None


CLOUD_LOGS_DIR = paths.logs_dir() / "cloud"
CLOUD_LOGS_DIR.mkdir(parents=True, exist_ok=True)


def _save_cloud_logs(runpod_job_id: str, prompt_id: str, rp_job) -> Optional[Path]:
    """Save raw ComfyUI logs from a cloud job to logs/cloud/."""
    try:
        output = rp_job.output
        logs_text = None
        if isinstance(output, dict):
            logs_text = output.get("logs")
        if not logs_text:
            return None
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        status_val = (
            rp_job.status.value
            if hasattr(rp_job.status, "value")
            else str(rp_job.status)
        )
        log_file = CLOUD_LOGS_DIR / f"{ts}_{status_val}_{runpod_job_id}.log"
        log_file.write_text(logs_text)
        logger.info(f"☁️ Saved cloud logs: {log_file.name} ({len(logs_text)} chars)")
        return log_file
    except Exception as e:
        logger.warning(f"⚠️ Failed to save cloud logs: {e}")
        return None


def _mark_cloud_job_timed_out(
    prompt_id: str, job_info: dict, queue_age: float
) -> Optional[dict]:
    """Mark a cloud job as failed when it sits in queue beyond the allowed timeout."""
    if queue_age < CLOUD_QUEUE_TIMEOUT_SECONDS:
        return None

    runpod_job_id = job_info.get("runpod_job_id", "?")
    error_msg = f"RunPod job stuck in queue for {int(queue_age)}s; no cloud worker was provisioned"
    logger.error(f"☁️ Cloud job timed out in queue: {runpod_job_id} — {error_msg}")

    result = {
        "prompt_id": prompt_id,
        "status": "failed",
        "error": error_msg,
        "compute_target": "cloud",
        **job_info,
    }
    _cloud_completed_cache[prompt_id] = result

    if prompt_id in active_jobs:
        active_jobs[prompt_id]["_cloud_completed"] = True
        active_jobs[prompt_id]["_cloud_status"] = "TIMED_OUT"
        active_jobs[prompt_id]["_cloud_error"] = error_msg

    _persist_cloud_jobs()
    record_generation_complete(prompt_id, success=False, error=error_msg)
    return result


def _mark_cloud_job_refunded(prompt_id: str, job_info: dict) -> None:
    """Mark a cloud job as refunded in both its tracked record and caller copy."""
    job_info["_credit_refunded"] = True
    tracked = active_jobs.get(prompt_id)
    if tracked is not None:
        tracked["_credit_refunded"] = True


async def _refund_cloud_job_credits(
    prompt_id: str,
    job_info: dict,
    reason: str = "Cloud generation failed - credits refunded",
) -> bool:
    """Refund credits for a failed/timed-out cloud job exactly once.

    Idempotency has two layers: the in-memory ``_credit_refunded`` flag skips
    repeated local attempts, and an existing refund transaction for the same
    ``reference_id`` (checked before crediting) prevents a retry from
    double-crediting after a previous refund was applied but not acknowledged.
    """
    tracked_job = active_jobs.get(prompt_id) or {}
    if job_info.get("_credit_refunded") or tracked_job.get("_credit_refunded"):
        logger.debug(f"⚠️ Refund skipped for {prompt_id} — already refunded")
        return False

    user_id = job_info.get("user_id") or tracked_job.get("user_id")
    credits_required = job_info.get("credits_required") or tracked_job.get(
        "credits_required", 0
    )

    if not user_id or not credits_required:
        logger.debug(
            f"⚠️ Refund skipped for {prompt_id}: user_id={user_id}, credits={credits_required}"
        )
        return False

    if prompt_id in _refund_inflight:
        logger.debug(f"⚠️ Refund already in progress for {prompt_id}")
        return False

    _refund_inflight.add(prompt_id)
    try:
        manager = get_credit_manager()
        try:
            already_refunded = await manager.has_refund_transaction(
                user_id=user_id, reference_id=prompt_id
            )
        except Exception as e:
            logger.error(
                f"❌ Could not verify existing refund for {prompt_id}; "
                f"skipping refund attempt: {e}"
            )
            return False

        if already_refunded:
            logger.info(
                f"🔄 Refund already logged for cloud job {prompt_id}; "
                f"marking refunded without crediting again"
            )
            _mark_cloud_job_refunded(prompt_id, job_info)
            return False

        await manager.refund(
            user_id=user_id,
            amount=credits_required,
            reference_id=prompt_id,
            reason=reason,
        )
        logger.info(
            f"🔄 Refunded {credits_required} credits to user {user_id} for failed cloud job {prompt_id}"
        )
        _mark_cloud_job_refunded(prompt_id, job_info)
        return True
    except Exception as e:
        logger.error(f"❌ Failed to refund credits for {prompt_id}: {e}")
        return False
    finally:
        _refund_inflight.discard(prompt_id)


async def _reconcile_pending_cloud_refunds() -> int:
    """Retry refunds for terminal-failed cloud jobs that still owe credits.

    Runs from the background poller only, never from a request path. Jobs stay
    in ``active_jobs`` (and ``cloud_jobs.json``) until the refund succeeds or an
    existing refund transaction is found, so cleanup, dismissal and process
    restarts cannot drop a pending refund. Retries use capped exponential
    backoff and a per-cycle batch bound.
    """
    now = time.time()
    candidates = [
        (prompt_id, job_info)
        for prompt_id, job_info in list(active_jobs.items())
        if _cloud_job_needs_refund(job_info)
        and float(job_info.get("_refund_next_attempt_at") or 0) <= now
    ]
    if not candidates:
        return 0

    refunded = 0
    attempted = 0
    for prompt_id, job_info in candidates[:CLOUD_REFUND_RECONCILE_BATCH]:
        attempted += 1
        reason = (
            job_info.get("_cloud_error") or "Cloud generation failed - credits refunded"
        )
        try:
            did_refund = await _refund_cloud_job_credits(prompt_id, job_info, reason)
        except Exception as e:
            logger.error(f"❌ Cloud refund reconciliation error for {prompt_id}: {e}")
            did_refund = False
        if did_refund:
            refunded += 1
        if _cloud_job_needs_refund(job_info):
            attempts = int(job_info.get("_refund_attempts") or 0) + 1
            delay = min(
                CLOUD_REFUND_RETRY_BASE_SECONDS * (2 ** min(attempts - 1, 10)),
                CLOUD_REFUND_RETRY_MAX_SECONDS,
            )
            job_info["_refund_attempts"] = attempts
            job_info["_refund_next_attempt_at"] = time.time() + delay
    if attempted:
        _persist_cloud_jobs()
    return refunded


async def _handle_cloud_job_status(prompt_id: str, job_info: dict) -> dict:
    """
    Handle status polling for a cloud (RunPod) job.

    When the job completes, this function:
    1. Decodes the base64 video output from RunPod
    2. Saves it to MinIO under media/generated/cloud-<family>/
    3. Uploads to MinIO via MediaService
    4. Returns the same response format as local jobs
    5. Saves raw ComfyUI logs to logs/cloud/
    """
    # Return cached result if already processed
    if prompt_id in _cloud_completed_cache:
        return _cloud_completed_cache[prompt_id]

    runpod_job_id = job_info.get("runpod_job_id")
    if not runpod_job_id:
        result = {
            "prompt_id": prompt_id,
            "status": "failed",
            "error": "Missing runpod_job_id",
            **job_info,
        }
        await _emit_v2_terminal_webhook(prompt_id, job_info, result)
        return result

    try:
        rp_job = await _runpod.get_job_status(
            runpod_job_id, endpoint_id=job_info.get("runpod_endpoint_id")
        )
    except Exception as e:
        error_str = str(e)
        # 404 = RunPod purged the job — it's gone forever
        if "404" in error_str:
            error_msg = f"RunPod job expired/purged (404): {runpod_job_id}"
            logger.warning(f"☁️ {error_msg}")
            result = {
                "prompt_id": prompt_id,
                "status": "failed",
                "error": error_msg,
                "compute_target": "cloud",
                **job_info,
            }
            _cloud_completed_cache[prompt_id] = result
            if prompt_id in active_jobs:
                active_jobs[prompt_id]["_cloud_completed"] = True
                active_jobs[prompt_id]["_cloud_status"] = "EXPIRED"
                active_jobs[prompt_id]["_cloud_error"] = error_msg
            _persist_cloud_jobs()
            record_generation_complete(prompt_id, success=False, error=error_msg)
            await _refund_cloud_job_credits(prompt_id, job_info, error_msg)
            _persist_cloud_jobs()
            await _emit_v2_terminal_webhook(prompt_id, job_info, result)
            return result
        logger.error(f"☁️ Failed to poll RunPod job {runpod_job_id}: {e}")
        return {
            "prompt_id": prompt_id,
            "status": "running",
            "error": "Cloud job status temporarily unavailable",
            **job_info,
        }

    status_val = (
        rp_job.status.value if hasattr(rp_job.status, "value") else str(rp_job.status)
    )

    # Map RunPod statuses to our status values
    if status_val in ("IN_QUEUE",):
        queue_age = max(
            0.0, time.time() - float(job_info.get("_start_time") or time.time())
        )
        timed_out_result = _mark_cloud_job_timed_out(prompt_id, job_info, queue_age)
        if timed_out_result:
            await _refund_cloud_job_credits(
                prompt_id,
                job_info,
                "RunPod queue timeout — no worker provisioned, credits refunded",
            )
            _persist_cloud_jobs()
            await _emit_v2_terminal_webhook(prompt_id, job_info, timed_out_result)
            return timed_out_result
        active_jobs[prompt_id]["_cloud_status"] = status_val
        return {
            "prompt_id": prompt_id,
            "status": "pending",
            "compute_target": "cloud",
            "queue_age_seconds": int(queue_age),
            **job_info,
        }
    elif status_val in ("IN_PROGRESS",):
        active_jobs[prompt_id]["_cloud_status"] = status_val
        # Include progress info from RunPod if available
        progress = {}
        if rp_job.output and isinstance(rp_job.output, dict):
            progress["message"] = rp_job.output.get("message", "Generating...")
        return {
            "prompt_id": prompt_id,
            "status": "running",
            "compute_target": "cloud",
            **progress,
            **job_info,
        }
    elif status_val in ("FAILED", "CANCELLED", "TIMED_OUT"):
        error_msg = rp_job.error or f"RunPod job {status_val}"
        logger.error(f"☁️ Cloud job failed: {runpod_job_id} — {error_msg}")
        _save_cloud_logs(runpod_job_id, prompt_id, rp_job)
        _rp_log_text = (
            (rp_job.output or {}).get("logs")
            if isinstance(rp_job.output, dict)
            else None
        )
        record_generation_complete(
            prompt_id, success=False, error=error_msg, log_text=_rp_log_text
        )
        result = {
            "prompt_id": prompt_id,
            "status": "failed",
            "error": error_msg,
            "compute_target": "cloud",
            **job_info,
        }
        _cloud_completed_cache[prompt_id] = result
        # Clean up active_jobs after a delay (keep for a bit so UI can read the failure)
        active_jobs[prompt_id]["_cloud_completed"] = True
        active_jobs[prompt_id]["_cloud_status"] = status_val
        active_jobs[prompt_id]["_cloud_error"] = error_msg
        _persist_cloud_jobs()
        await _refund_cloud_job_credits(
            prompt_id, job_info, f"RunPod job {status_val} — credits refunded"
        )
        _persist_cloud_jobs()
        await _emit_v2_terminal_webhook(prompt_id, job_info, result)
        # WS notification for failure
        if ws_manager:
            cloud_user_id = job_info.get("user_id")
            if cloud_user_id:
                await ws_manager.broadcast_to_user(
                    cloud_user_id,
                    "job_failed",
                    {
                        "job_id": prompt_id,
                        "prompt_id": prompt_id,
                        "error": error_msg,
                        "compute_target": "cloud",
                    },
                )
        return result
    elif status_val != "COMPLETED":
        # Unknown status — treat as running
        return {
            "prompt_id": prompt_id,
            "status": "running",
            "compute_target": "cloud",
            **job_info,
        }

    # ── COMPLETED — process output ──────────────────────────────────────
    logger.info(f"☁️ Cloud job COMPLETED: {runpod_job_id}")
    _save_cloud_logs(runpod_job_id, prompt_id, rp_job)

    output = rp_job.output
    _rp_log_text = output.get("logs") if isinstance(output, dict) else None
    if not output or not isinstance(output, dict):
        error_msg = "RunPod returned empty output"
        record_generation_complete(
            prompt_id, success=False, error=error_msg, log_text=_rp_log_text
        )
        result = {
            "prompt_id": prompt_id,
            "status": "failed",
            "error": error_msg,
            "compute_target": "cloud",
            **job_info,
        }
        _cloud_completed_cache[prompt_id] = result
        active_jobs[prompt_id]["_cloud_completed"] = True
        _persist_cloud_jobs()
        await _emit_v2_terminal_webhook(prompt_id, job_info, result)
        return result

    # Check for handler-level errors
    if "error" in output:
        error_msg = output["error"]
        logger.error(f"☁️ Cloud handler error: {error_msg}")
        record_generation_complete(
            prompt_id, success=False, error=error_msg, log_text=_rp_log_text
        )
        result = {
            "prompt_id": prompt_id,
            "status": "failed",
            "error": error_msg,
            "compute_target": "cloud",
            **job_info,
        }
        _cloud_completed_cache[prompt_id] = result
        active_jobs[prompt_id]["_cloud_completed"] = True
        _persist_cloud_jobs()
        await _emit_v2_terminal_webhook(prompt_id, job_info, result)
        return result

    files = output.get("files", [])
    if not files:
        error_msg = "No output files in RunPod response"
        record_generation_complete(
            prompt_id, success=False, error=error_msg, log_text=_rp_log_text
        )
        result = {
            "prompt_id": prompt_id,
            "status": "failed",
            "error": error_msg,
            "compute_target": "cloud",
            **job_info,
        }
        _cloud_completed_cache[prompt_id] = result
        active_jobs[prompt_id]["_cloud_completed"] = True
        _persist_cloud_jobs()
        await _emit_v2_terminal_webhook(prompt_id, job_info, result)
        return result

    # Decode and save all output files (usually 1 video)
    import base64
    from datetime import datetime as _dt

    output_video = None
    output_image = None
    saved_path = None
    saved_output_type = None

    for i, f in enumerate(files):
        b64_data = f.get("data")
        if not b64_data:
            continue

        # Generate filename — model-family aware. The legacy hardcode was
        # "wan22" from the days it was the only cloud video model (family
        # retired 2026-10-01); job_info now carries the actual family
        # (e.g. "minimax_h3", "ltx23") and an unknown one stays unknown
        # instead of being mislabelled.
        timestamp = _dt.now().strftime("%Y%m%d_%H%M%S")
        orig_name = _safe_filename(f.get("filename", f"output_{i:03d}.mp4"))
        ext = Path(orig_name).suffix or ".mp4"
        family = str(job_info.get("model") or "unknown").replace("_", "")
        save_name = f"cloud_{family}_{timestamp}_{i:03d}{ext}"

        try:
            file_bytes = base64.b64decode(b64_data)

            # Save to MinIO instead of local disk
            storage = get_storage_client()
            storage.put("generated", f"cloud-{family}/{save_name}", file_bytes)
            logger.info(
                f"☁️ Saved cloud output to storage: generated/cloud-{family}/{save_name} ({len(file_bytes)} bytes)"
            )

            mime = f.get("type", "video/mp4")
            if "video" in mime:
                output_video = f"/media/generated/cloud-{family}/{save_name}"
                saved_path = f"generated/cloud-{family}/{save_name}"
                saved_output_type = "video"
            elif "image" in mime:
                output_image = f"/media/generated/cloud-{family}/{save_name}"
                saved_path = f"generated/cloud-{family}/{save_name}"
                saved_output_type = "image"
        except Exception as e:
            logger.error(f"☁️ Failed to save cloud output file {i}: {e}")

    if not saved_path:
        error_msg = "Failed to save any output files"
        record_generation_complete(prompt_id, success=False, error=error_msg)
        result = {
            "prompt_id": prompt_id,
            "status": "failed",
            "error": error_msg,
            "compute_target": "cloud",
            **job_info,
        }
        _cloud_completed_cache[prompt_id] = result
        active_jobs[prompt_id]["_cloud_completed"] = True
        _persist_cloud_jobs()
        await _emit_v2_terminal_webhook(prompt_id, job_info, result)
        return result

    # Upload to MinIO via MediaService
    storage_path = None
    signed_url = None
    upload_ok = False
    try:
        comfyui = get_comfyui_client()
        if comfyui:
            # Register job metadata so on_job_complete_async can upload to user storage
            cloud_user_id = job_info.get("user_id")
            cloud_prompt = job_info.get("prompt", "")
            if cloud_user_id:
                comfyui.register_job(
                    prompt_id,
                    user_id=cloud_user_id,
                    prompt=cloud_prompt,
                    settings={
                        k: v
                        for k, v in job_info.items()
                        if k not in ("user_id", "prompt")
                    },
                )

            output_type = saved_output_type or ("video" if output_video else "image")
            staging_url = f"/media/{saved_path}"
            storage_path = await comfyui.on_job_complete_async(
                prompt_id, str(saved_path), output_type
            )
            if storage_path:
                logger.info(f"☁️ Auto-uploaded cloud output: {storage_path}")
                upload_ok = True
                try:
                    signed_url = get_signed_media_url(storage_path, expires_in=86400)
                except Exception as sign_err:
                    logger.warning(
                        f"⚠️ Failed to sign uploaded cloud output {storage_path}: {sign_err}"
                    )

                stable_url = _user_media_url_from_storage_path(
                    storage_path, job_info.get("user_id")
                )
                if stable_url:
                    # Advertise the durable authenticated route; the staging
                    # copy is removed below.
                    if output_video == staging_url:
                        output_video = stable_url
                    elif output_image == staging_url:
                        output_image = stable_url
                    # Remove staging copy — the file now lives in user storage
                    try:
                        storage = get_storage_client()
                        parts = saved_path.replace("\\", "/").split("/", 1)
                        if len(parts) == 2:
                            storage.delete(parts[0], parts[1])
                            logger.info(f"🗑️ Removed staging copy: {saved_path}")
                    except Exception as cleanup_err:
                        logger.warning(
                            f"⚠️ Failed to remove staging copy {saved_path}: {cleanup_err}"
                        )
                else:
                    # Never advertise a URL we are about to delete. Keeping the
                    # staging copy leaves the fallback URL reachable.
                    logger.warning(
                        f"⚠️ Keeping staging copy {saved_path}: storage path "
                        f"{storage_path!r} has no stable /user/media URL"
                    )
    except Exception as e:
        logger.warning(f"☁️ Storage upload failed — will retry next poll cycle: {e}")

    # If storage upload failed, DON'T mark as completed so poller retries
    if not upload_ok:
        logger.warning(f"☁️ Storage upload incomplete for {prompt_id}, will retry")
        return {
            "prompt_id": prompt_id,
            "status": "running",
            "compute_target": "cloud",
            **job_info,
        }

    # Record stats — fallback execution_time from _start_time if RunPod didn't provide it
    execution_time = output.get("execution_time_s")
    if execution_time is None:
        start_ts = job_info.get("_start_time")
        if start_ts:
            execution_time = round(time.time() - float(start_ts), 1)
    record_generation_complete(prompt_id, success=True, log_text=_rp_log_text)

    # Mark as completed in active_jobs
    active_jobs[prompt_id]["_cloud_completed"] = True
    _persist_cloud_jobs()

    output_url = output_video or output_image or signed_url
    result = {
        "prompt_id": prompt_id,
        "status": "completed",
        "output_video": output_video,
        "output_image": output_image,
        "url": output_url,
        "signed_url": signed_url,
        "storage_path": storage_path,
        "compute_target": "cloud",
        "execution_time_s": execution_time,
        **{k: v for k, v in job_info.items() if not k.startswith("_")},
    }
    _cloud_completed_cache[prompt_id] = result
    logger.info(f"☁️ Cloud job complete: {prompt_id} → {output_video or output_image}")
    await _emit_v2_terminal_webhook(prompt_id, job_info, result)

    # WebSocket notification — push to user immediately
    if ws_manager:
        cloud_user_id = job_info.get("user_id")
        if cloud_user_id:
            await ws_manager.broadcast_to_user(
                cloud_user_id,
                "job_complete",
                {
                    "job_id": prompt_id,
                    "prompt_id": prompt_id,
                    "output_video": output_video,
                    "output_image": output_image,
                    "url": output_url,
                    "signed_url": signed_url,
                    "storage_path": storage_path,
                    "compute_target": "cloud",
                    "execution_time_s": execution_time,
                },
            )
            logger.info(
                f"📡 WS notification sent to {cloud_user_id} for cloud job {prompt_id}"
            )

    return result


@app.get("/api/generation-stats")
async def get_generation_stats(
    limit: int = 100,
    job_type: str = None,
    success_only: bool = False,
):
    """
    Get generation statistics for analysis.

    Parameters:
    - limit: Max number of records to return (default 100)
    - job_type: Filter by job type (i2v, t2v, post_process_*, ...)
    - success_only: Only show successful generations
    """
    stats = load_generation_stats()

    # Apply filters
    if job_type:
        stats = [s for s in stats if s.get("job_type", "").startswith(job_type)]
    if success_only:
        stats = [s for s in stats if s.get("success", False)]

    # Most recent first
    stats = stats[-limit:][::-1]

    # Calculate summary stats
    if stats:
        durations = [s["duration_seconds"] for s in stats if s.get("duration_seconds")]
        successful = sum(1 for s in stats if s.get("success", False))
        summary = {
            "total": len(stats),
            "successful": successful,
            "failed": len(stats) - successful,
            "success_rate": round(successful / len(stats) * 100, 1) if stats else 0,
            "avg_duration": round(sum(durations) / len(durations), 1)
            if durations
            else 0,
            "min_duration": round(min(durations), 1) if durations else 0,
            "max_duration": round(max(durations), 1) if durations else 0,
        }
    else:
        summary = {
            "total": 0,
            "successful": 0,
            "failed": 0,
            "success_rate": 0,
            "avg_duration": 0,
        }

    return {"summary": summary, "records": stats}


async def trigger_post_processing_chain(
    prompt_id: str,
    video_path: str,
    post_processing: list,
    user_id: str,
    post_audio_path: str = None,
):
    """
    Trigger chained post-processing jobs after video generation completes.
    Each step queues a new ComfyUI job that triggers the next step on completion.
    """
    if not post_processing:
        return

    comfyui = get_comfyui_client()
    if not comfyui:
        logger.warning("⚠️ ComfyUI not available for post-processing chain")
        return

    current_video = video_path
    chain_id = f"chain_{prompt_id}"

    for idx, step in enumerate(post_processing):
        step_type = step.get("type")
        logger.info(
            f"🔄 Post-processing step {idx + 1}/{len(post_processing)}: {step_type}"
        )

        if step_type == "upscale":
            scale = step.get("scale", 2)
            # Queue upscale workflow
            workflow = comfyui.build_video_upscale_workflow(
                video_path=current_video,
                scale=scale,
                output_prefix=f"{chain_id}_upscale_{idx}",
            )
            if workflow:
                new_prompt_id = comfyui.queue_prompt(workflow)
                if new_prompt_id:
                    # Store remaining chain for this new job
                    remaining_steps = post_processing[idx + 1 :]
                    if remaining_steps:
                        pending_post_processing[new_prompt_id] = {
                            "steps": remaining_steps,
                            "user_id": user_id,
                            "post_audio_path": post_audio_path,
                        }
                    logger.info(f"   📈 Queued upscale job: {new_prompt_id}")
                return  # Chain continues via completion callback

        elif step_type == "interpolate":
            target_fps = step.get("target_fps", 60)
            # Queue RIFE interpolation workflow
            workflow = comfyui.build_rife_workflow(
                video_path=current_video,
                target_fps=target_fps,
                output_prefix=f"{chain_id}_rife_{idx}",
            )
            if workflow:
                new_prompt_id = comfyui.queue_prompt(workflow)
                if new_prompt_id:
                    remaining_steps = post_processing[idx + 1 :]
                    if remaining_steps:
                        pending_post_processing[new_prompt_id] = {
                            "steps": remaining_steps,
                            "user_id": user_id,
                            "post_audio_path": post_audio_path,
                        }
                    logger.info(f"   🔄 Queued RIFE job: {new_prompt_id}")
                return

        elif step_type == "add_audio":
            if post_audio_path and Path(post_audio_path).exists():
                # Use ffmpeg to add audio (simpler than ComfyUI workflow)
                import subprocess

                output_with_audio = current_video.replace(".mp4", "_audio.mp4")
                try:
                    subprocess.run(
                        [
                            "ffmpeg",
                            "-y",
                            "-i",
                            current_video,
                            "-i",
                            post_audio_path,
                            "-c:v",
                            "copy",
                            "-c:a",
                            "aac",
                            "-shortest",
                            output_with_audio,
                        ],
                        check=True,
                        capture_output=True,
                    )
                    logger.info(f"   🔊 Added audio: {output_with_audio}")
                    current_video = output_with_audio
                except Exception as e:
                    logger.error(f"   ❌ Failed to add audio: {e}")

    logger.info(f"✅ Post-processing chain completed for {prompt_id}")


@app.get("/comfyui/queue")
async def get_comfyui_queue(user: Optional[User] = Depends(get_optional_user)):
    """
    Get ComfyUI queue status including running and pending jobs.
    Enriches with Oelala job metadata where available.
    """
    global _local_comfyui_queue_available

    import requests

    empty_queue = {
        "running": [],
        "pending": [],
        "failed": [],
        "training": [],
        "total_running": 0,
        "total_pending": 0,
        "total_failed": 0,
        "total_training": 0,
    }

    if not user:
        return empty_queue

    running = []
    pending = []

    # Local ComfyUI may be idle-stopped by caretaker, in which case the wake
    # proxy answers non-200 (e.g. 503 comfy_not_running). Treat any failure or
    # malformed payload as an empty local queue instead of failing the whole
    # route: cloud (RunPod), training and remote-backend jobs must stay visible.
    local_queue_error = None
    try:
        # Keep the blocking ComfyUI/wake-proxy call off the event loop. A slow
        # or stuck proxy must not starve storage/media requests on this single
        # uvicorn worker (polled every 3s by QueueIndicator/ProgressTracker).
        resp = await asyncio.to_thread(
            requests.get, "http://localhost:8188/queue", timeout=5
        )
        if resp.status_code != 200:
            local_queue_error = f"HTTP {resp.status_code}"
        else:
            data = resp.json()
            if not isinstance(data, dict):
                raise ValueError("local ComfyUI queue response is not a JSON object")

            # Parse queue data
            for item in data.get("queue_running", []):
                if len(item) >= 2:
                    prompt_id = item[1]
                    active_job = active_jobs.get(prompt_id)
                    if not active_job or active_job.get("user_id") != user.id:
                        continue
                    job_info = {
                        "prompt_id": prompt_id,
                        "status": "running",
                        "queue_position": 0,
                    }
                    job_info.update(active_job)
                    running.append(job_info)

            for idx, item in enumerate(data.get("queue_pending", [])):
                if len(item) >= 2:
                    prompt_id = item[1]
                    active_job = active_jobs.get(prompt_id)
                    if not active_job or active_job.get("user_id") != user.id:
                        continue
                    job_info = {
                        "prompt_id": prompt_id,
                        "status": "pending",
                        "queue_position": idx + 1,
                    }
                    job_info.update(active_job)
                    pending.append(job_info)
    except requests.exceptions.RequestException as e:
        running = []
        pending = []
        local_queue_error = f"{type(e).__name__}: {e}"
    except (ValueError, TypeError, AttributeError) as e:
        running = []
        pending = []
        local_queue_error = f"malformed queue data ({type(e).__name__}: {e})"

    if local_queue_error is not None:
        if _local_comfyui_queue_available is not False:
            logger.warning(
                f"⚠️ Local ComfyUI queue unavailable ({local_queue_error}); "
                "continuing with cloud/training/remote jobs"
            )
        else:
            logger.debug(
                f"🐛 Local ComfyUI queue still unavailable ({local_queue_error})"
            )
        _local_comfyui_queue_available = False
    else:
        if _local_comfyui_queue_available is False:
            logger.info("✅ Local ComfyUI queue reachable again")
        _local_comfyui_queue_available = True

    # ── Remote ComfyUI backends (compute node inventory) ──────────────
    # Local jobs may run on any enabled 'comfyui' backend from the compute
    # inventory (e.g. a second server running MiniMax-H3), not just the
    # ai-kvm2 default server. Surface each backend this user's active local
    # jobs are tagged with in the queue indicator alongside local/cloud
    # ones. The default server is already polled above, so backends whose
    # resolved client equals it are skipped.
    remote_running = []
    remote_pending = []
    try:
        from src.backend.comfyui_client import get_comfyui_client_for_backend
        from src.backend.generation.compute_backends import get_backend

        default_base = get_comfyui_client().base_url
        # Group this user's active local (non-cloud) jobs by backend.
        by_backend: dict = {}
        for pid, info in active_jobs.items():
            if info.get("user_id") != user.id:
                continue
            if info.get("compute_target") == "cloud":
                continue
            bid = info.get("backend_id")
            if bid:
                by_backend.setdefault(bid, {})[pid] = info

        if by_backend:
            for bid, jobs in by_backend.items():
                backend = get_backend(bid)
                if backend is None or backend.type != "comfyui":
                    continue
                client = get_comfyui_client_for_backend(backend)
                if client is None or client.base_url == default_base:
                    # Resolves to the default server — polled above.
                    continue
                queue_resp = await asyncio.to_thread(
                    requests.get, f"{client.base_url}/queue", timeout=5
                )
                if queue_resp.status_code != 200:
                    continue
                queue = queue_resp.json()
                seen = set()
                for item in queue.get("queue_running", []):
                    if len(item) >= 2 and item[1] in jobs:
                        pid = item[1]
                        seen.add(pid)
                        job_info = {
                            "prompt_id": pid,
                            "status": "running",
                            "queue_position": 0,
                            "server": backend.name,
                        }
                        job_info.update(jobs[pid])
                        remote_running.append(job_info)
                for idx, item in enumerate(queue.get("queue_pending", [])):
                    if len(item) >= 2 and item[1] in jobs:
                        pid = item[1]
                        seen.add(pid)
                        job_info = {
                            "prompt_id": pid,
                            "status": "pending",
                            "queue_position": idx + 1,
                            "server": backend.name,
                        }
                        job_info.update(jobs[pid])
                        remote_pending.append(job_info)
                # Locally tracked jobs no longer on this backend's queue →
                # treat as pending (still to be released).
                for pid in jobs:
                    if pid not in seen:
                        job_info = {
                            "prompt_id": pid,
                            "status": "pending",
                            "queue_position": 0,
                            "server": backend.name,
                        }
                        job_info.update(jobs[pid])
                        remote_pending.append(job_info)
    except Exception as e:
        logger.warning(f"⚠️ Failed to poll remote ComfyUI backends: {e}")

    # Include face LoRA training jobs in the queue
    training = []
    if face_train_service:
        for job in face_train_service.list_jobs():
            if job.get("user_id") and job.get("user_id") != user.id:
                continue
            if job.get("status") in ("pending", "running"):
                progress = 0
                if job.get("steps_total", 0) > 0:
                    progress = round(
                        (job.get("steps_done", 0) / job["steps_total"]) * 100
                    )
                training.append(
                    {
                        "prompt_id": f"train_{job['id']}",
                        "job_id": job["id"],
                        "status": job["status"],
                        "job_type": "face_lora_training",
                        "name": job.get("name", ""),
                        "trigger": job.get("trigger", ""),
                        "steps_done": job.get("steps_done", 0),
                        "steps_total": job.get("steps_total", 0),
                        "progress": progress,
                        "images_count": job.get("images_count", 0),
                        "created_at": job.get("created_at"),
                        "started_at": job.get("started_at"),
                    }
                )

    # Include cloud (RunPod) jobs from active_jobs tracking
    cloud_running = []
    cloud_failed = []
    for pid, info in list(active_jobs.items()):
        if info.get("user_id") != user.id:
            continue
        if info.get("compute_target") != "cloud":
            continue
        cloud_status = info.get("_cloud_status", "IN_QUEUE")
        cloud_job = {
            "prompt_id": pid,
            "compute_target": "cloud",
            "runpod_job_id": info.get("runpod_job_id"),
            "prompt": info.get("prompt", ""),
            "resolution": info.get("resolution", ""),
            "aspect_ratio": info.get("aspect_ratio", ""),
            "num_frames": info.get("num_frames"),
            "model_name": info.get("model_name") or info.get("model") or "Cloud",
            "queue_position": 0,
        }
        # Completed-successfully jobs are hidden from queue
        if info.get("_cloud_completed") and cloud_status not in (
            "FAILED",
            "CANCELLED",
            "TIMED_OUT",
        ):
            continue
        # Failed/cancelled/timed-out → show as failed so user can dismiss
        if cloud_status in ("FAILED", "CANCELLED", "TIMED_OUT") or info.get(
            "_cloud_completed"
        ):
            cloud_job["status"] = "failed"
            cloud_job["error"] = info.get("_cloud_error", f"RunPod job {cloud_status}")
            cloud_failed.append(cloud_job)
        elif cloud_status in ("IN_QUEUE", "IN_PROGRESS"):
            # Show as pending/running based on local cache. Do NOT timeout here —
            # timeouts only fire when RunPod is actually polled via get_job_status,
            # to avoid killing jobs that are IN_PROGRESS but not yet polled.
            queue_age = max(
                0.0, time.time() - float(info.get("_start_time") or time.time())
            )
            cloud_job["status"] = (
                "running" if cloud_status == "IN_PROGRESS" else "pending"
            )
            cloud_job["queue_age_seconds"] = int(queue_age)
            if cloud_status == "IN_PROGRESS":
                cloud_running.append(cloud_job)
            else:
                pending.append(cloud_job)
        else:
            # Only real in-progress cloud jobs belong in the running list.
            cloud_job["status"] = "running"
            cloud_running.append(cloud_job)

    all_running = running + cloud_running + remote_running
    all_pending = pending + remote_pending

    return {
        "running": all_running,
        "pending": all_pending,
        "failed": cloud_failed,
        "training": training,
        "total_running": len(all_running),
        "total_pending": len(all_pending),
        "total_failed": len(cloud_failed),
        "total_training": len(training),
    }


@app.get("/comfyui/job/{prompt_id}")
async def get_job_status(
    prompt_id: str,
    user: Optional[User] = Depends(get_optional_user),
):
    """
    Get status of a specific job by prompt_id.
    Returns status (queued/running/completed/failed) and output if available.
    Handles both local ComfyUI jobs and cloud (RunPod) jobs transparently.
    """
    import requests

    safe_prompt_id = _safe_external_id(prompt_id, "prompt ID")

    if not user:
        raise HTTPException(status_code=404, detail="Job not found")

    cached_local = _get_cached_local_result(safe_prompt_id, user.id)
    if cached_local is not None:
        return cached_local

    # Check in our active jobs store
    job_info = active_jobs.get(safe_prompt_id, {})
    if not job_info or job_info.get("user_id") != user.id:
        raise HTTPException(status_code=404, detail="Job not found")

    # ── Cloud (RunPod) job handling ──────────────────────────────────────
    if job_info.get("compute_target") == "cloud" and _runpod:
        return await _handle_cloud_job_status(safe_prompt_id, job_info)

    # ── Local ComfyUI job handling ──────────────────────────────────────
    # Check ComfyUI history for completion status
    try:
        result = await _resolve_local_job_result(safe_prompt_id, job_info)
        if result is not None:
            return result
    except Exception as e:
        logger.warning(f"Error checking history for {safe_prompt_id}: {e}")

    # Check if it's in the queue
    try:
        queue_resp = await asyncio.to_thread(
            requests.get, "http://localhost:8188/queue", timeout=5
        )
        if queue_resp.status_code == 200:
            queue_data = queue_resp.json()

            # Check running
            for item in queue_data.get("queue_running", []):
                if len(item) >= 2 and item[1] == safe_prompt_id:
                    return {
                        "prompt_id": safe_prompt_id,
                        "status": "running",
                        **job_info,
                    }

            # Check pending
            for idx, item in enumerate(queue_data.get("queue_pending", [])):
                if len(item) >= 2 and item[1] == safe_prompt_id:
                    return {
                        "prompt_id": safe_prompt_id,
                        "status": "pending",
                        "queue_position": idx + 1,
                        **job_info,
                    }
    except Exception as e:
        logger.warning(f"Error checking queue for {safe_prompt_id}: {e}")

    # Not found anywhere - might have failed or been cancelled
    return {"prompt_id": safe_prompt_id, "status": "unknown", **job_info}


@app.get("/comfyui/output/{filename}")
async def get_comfyui_output(filename: str, request: Request):
    """Serve ComfyUI output files via MinIO proxy."""
    safe_filename = _safe_filename(filename)
    return _storage_proxy_response("comfyui-local", safe_filename, request)


# Historical storage path: Wan 2.2 was retired 2026-10-01, but videos produced
# while it was live are still stored under cloud-wan22/. Kept read-only so those
# files stay downloadable.
@app.get("/media/generated/cloud-wan22/{filename}")
async def get_cloud_wan22_media(filename: str, request: Request):
    """Backwards-compat: serve Cloud Wan 2.2 output files (retired family)."""
    safe_filename = _safe_filename(filename)
    return _storage_proxy_response("generated", f"cloud-wan22/{safe_filename}", request)


# Legacy alias — existing storage data is under cloud-max/
@app.get("/media/generated/cloud-max/{filename}")
async def get_cloud_max_media_legacy(filename: str, request: Request):
    """Backwards-compat: serve old cloud-max output files."""
    safe_filename = _safe_filename(filename)
    return _storage_proxy_response("generated", f"cloud-max/{safe_filename}", request)


@app.get("/media/generated/cloud-{family}/{filename}")
async def get_cloud_family_media(family: str, filename: str, request: Request):
    """Serve cloud output files for any model family
    (cloud-wan22, cloud-minimaxh3, cloud-ltx23, ...)."""
    import re as _re

    if not _re.fullmatch(r"[a-z0-9]+", family or ""):
        raise HTTPException(status_code=404, detail="Not found")
    safe_filename = _safe_filename(filename)
    return _storage_proxy_response(
        "generated", f"cloud-{family}/{safe_filename}", request
    )


@app.get("/loras/download/{filename:path}")
async def download_lora_for_cloud(filename: str, token: str = Query(...)):
    """
    Serve LoRA files for RunPod cloud workers.
    Protected with HMAC-signed token (derived from RUNPOD_API_KEY).
    Files are streamed from the configured LoRA mount (LORA_SSD_DIR).
    Handles filenames with or without .safetensors extension.
    """
    import hmac as _hmac_mod

    safe_filename = _normalize_storage_key(filename)
    expected = _lora_download_token(safe_filename)
    if not _hmac_mod.compare_digest(token, expected):
        logger.warning(f"⚠️ Invalid LoRA download token for: {safe_filename}")
        raise HTTPException(status_code=403, detail="Invalid download token")

    lora_path, resolved_name = _resolve_lora_path(safe_filename)
    if not lora_path:
        raise HTTPException(status_code=404, detail="LoRA not found")

    size_mb = lora_path.stat().st_size / (1024 * 1024)
    logger.info(f"☁️ Serving LoRA for cloud worker: {resolved_name} ({size_mb:.0f}MB)")
    return FileResponse(
        lora_path,
        media_type="application/octet-stream",
        filename=resolved_name,
        headers={
            "Content-Disposition": f'attachment; filename="{resolved_name}"',
            "Cache-Control": "private, no-cache",
        },
    )


@app.get("/media/generated/{filename:path}")
async def get_generated_media(
    filename: str, request: Request, user: User = Depends(get_current_user)
):
    """Serve files from generated bucket via MinIO (authenticated users)."""
    if not await check_admin(user):
        raise HTTPException(status_code=403, detail="Admin access required")

    safe_filename = _normalize_storage_key(filename)
    return _storage_proxy_response(
        "generated",
        safe_filename,
        request,
        cache_control="public, max-age=31536000, immutable",
    )


# =============================================================================
# Unified storage proxy route (Phase 4)
# =============================================================================

ALLOWED_STORAGE_BUCKETS = {"generated", "comfyui-local", "avatars"}


@app.get("/storage/{bucket}/{key:path}")
async def unified_storage_proxy(bucket: str, key: str, request: Request):
    """
    Unified storage proxy endpoint.
    Serves content from MinIO buckets via a single route pattern.
    Only whitelisted public buckets are accessible without auth.
    """
    if bucket not in ALLOWED_STORAGE_BUCKETS:
        raise HTTPException(status_code=404, detail="Bucket not found")

    safe_key = _normalize_storage_key(key)

    return _storage_proxy_response(
        bucket,
        safe_key,
        request,
        cache_control="public, max-age=3600, must-revalidate",
    )


@app.get("/comfyui-metadata/{filename}")
async def get_comfyui_metadata(filename: str, user: User = Depends(get_current_user)):
    """
    Extract and return the ComfyUI workflow/metadata from an output file.
    Works with videos (mp4, webm, mov) and images (png).
    Checks local ComfyUI output first, then fetches from storage.
    """
    import subprocess
    import tempfile

    # Check local ComfyUI output directory first
    output_path = None
    safe_filename = _safe_filename(filename)
    candidate = _safe_child_path(COMFYUI_OUTPUT_DIR, safe_filename)
    if candidate.exists():
        output_path = candidate

    # Fall back to storage (download to temp file for ffprobe)
    tmp_file = None
    if not output_path:
        storage = get_storage_client()
        ext = Path(safe_filename).suffix.lower()
        subfolder = (
            "videos"
            if ext in [".mp4", ".webm", ".mov"]
            else ("audio" if ext in [".wav", ".mp3", ".flac"] else "images")
        )

        # Check user bucket first, then public generated bucket
        sources = [
            ("users", f"{user.id}/{subfolder}/{safe_filename}"),
            ("generated", safe_filename),
        ]

        for bucket, key in sources:
            try:
                data, _, _ = storage.get_with_metadata(bucket, key)
                tmp_file = tempfile.NamedTemporaryFile(suffix=ext, delete=False)
                tmp_file.write(data)
                tmp_file.close()
                output_path = Path(tmp_file.name)
                break
            except Exception:
                continue

    if not output_path:
        raise HTTPException(status_code=404, detail="Output file not found")

    ext = output_path.suffix.lower()
    metadata = None

    try:
        if ext in [".mp4", ".webm", ".mov"]:
            # Extract from video metadata using ffprobe
            result = subprocess.run(
                [
                    "ffprobe",
                    "-v",
                    "quiet",
                    "-print_format",
                    "json",
                    "-show_format",
                    str(output_path),
                ],
                capture_output=True,
                text=True,
                timeout=10,
            )
            if result.returncode == 0:
                probe_data = json.loads(result.stdout)
                comment = (
                    probe_data.get("format", {}).get("tags", {}).get("comment", "")
                )
                if comment and comment.startswith("{"):
                    workflow_data = json.loads(comment)
                    prompt = workflow_data.get("prompt", workflow_data)
                    # Handle double-encoded JSON
                    if isinstance(prompt, str):
                        metadata = json.loads(prompt)
                    else:
                        metadata = prompt

        elif ext in [".png"]:
            # Extract from PNG metadata
            from PIL import Image

            img = Image.open(str(output_path))
            if hasattr(img, "text"):
                if "prompt" in img.text:
                    metadata = json.loads(img.text["prompt"])
                elif "workflow" in img.text:
                    metadata = json.loads(img.text["workflow"])

        if metadata:
            return {"metadata": metadata, "filename": safe_filename}
        else:
            raise HTTPException(status_code=404, detail="No metadata found in file")

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Failed to extract metadata from {safe_filename}: {e}")
        raise HTTPException(status_code=500, detail="Failed to extract metadata")
    finally:
        # Clean up temp file if we downloaded from storage
        if tmp_file:
            try:
                Path(tmp_file.name).unlink(missing_ok=True)
            except Exception:
                pass


@app.delete("/comfyui/queue/{prompt_id}")
async def cancel_job(prompt_id: str):
    """Cancel or dismiss a queued, running, or failed job."""
    import requests

    try:
        # Cloud job — just remove from tracking (dismiss)
        if (
            prompt_id in active_jobs
            and active_jobs[prompt_id].get("compute_target") == "cloud"
        ):
            job_info = active_jobs[prompt_id]
            if _cloud_job_needs_refund(job_info):
                reason = (
                    job_info.get("_cloud_error")
                    or "Cloud generation failed - credits refunded"
                )
                await _refund_cloud_job_credits(prompt_id, job_info, reason)
                _persist_cloud_jobs()
                if _cloud_job_needs_refund(job_info):
                    logger.warning(
                        f"⚠️ Keeping cloud job {prompt_id} tracked until its refund reconciles"
                    )
                    return {"success": True, "prompt_id": prompt_id}
            del active_jobs[prompt_id]
            _persist_cloud_jobs()
            if prompt_id not in _cloud_completed_cache:
                _release_v2_webhook_claims([prompt_id])
            logger.info(f"☁️ Dismissed cloud job: {prompt_id}")
            return {"success": True, "prompt_id": prompt_id}

        # Local ComfyUI job — interrupt + remove from queue
        resp = await asyncio.to_thread(
            requests.post,
            "http://localhost:8188/interrupt",
            json={"prompt_id": prompt_id},
            timeout=5,
        )
        resp.raise_for_status()

        await asyncio.to_thread(
            requests.post,
            "http://localhost:8188/queue",
            json={"delete": [prompt_id]},
            timeout=5,
        )

        if prompt_id in active_jobs:
            del active_jobs[prompt_id]
            if prompt_id not in _local_completed_cache:
                _release_v2_webhook_claims([prompt_id])

        return {"success": True, "prompt_id": prompt_id}
    except Exception as e:
        logger.error(f"Failed to cancel job {prompt_id}: {e}")
        raise HTTPException(status_code=500, detail="Failed to cancel job")


@app.post("/extract-metadata")
async def extract_metadata(file: UploadFile = File(...)):
    """
    Extract workflow/prompt metadata from uploaded PNG/image files.

    Generated images from T2I or I2V have embedded metadata containing:
    - prompt: The positive prompt used
    - negative_prompt: The negative prompt
    - workflow: The ComfyUI workflow used
    - oelala_params: Additional generation parameters

    Returns extracted metadata or empty dict if none found.
    """
    content = await file.read()
    metadata = {}
    try:
        # Try to read PNG metadata
        img = Image.open(io.BytesIO(content))

        # Check for various metadata formats
        if hasattr(img, "info"):
            info = img.info

            # Oelala params (our format)
            if "oelala_params" in info:
                try:
                    params = json.loads(info["oelala_params"])
                    metadata["prompt"] = params.get("prompt", "")
                    metadata["negative_prompt"] = params.get("negative_prompt", "")
                    metadata["workflow"] = params.get("workflow", "")
                    metadata["resolution"] = params.get("resolution", "")
                    metadata["steps"] = params.get("steps", "")
                    metadata["cfg"] = params.get("cfg", "")
                    metadata["seed"] = params.get("seed", "")
                    metadata["source"] = "oelala"
                    # Check for preserved original T2I prompt (longer, more descriptive)
                    if params.get("original_t2i_prompt"):
                        metadata["prompt"] = params["original_t2i_prompt"]
                        metadata["source"] = "oelala_t2i"
                    # Store oelala prompt separately so we can compare later
                    metadata["oelala_prompt"] = params.get("prompt", "")
                except json.JSONDecodeError as exc:
                    logger.debug(
                        "🐛 Failed to decode JSON from PNG 'oelala_params' metadata: %s",
                        exc,
                    )

            # ComfyUI workflow format - extract longer prompts from workflow nodes
            if "prompt" in info:
                try:
                    workflow = json.loads(info["prompt"])
                    # Extract prompt from various node types
                    for node_id, node in workflow.items():
                        if isinstance(node, dict):
                            inputs = node.get("inputs", {})
                            class_type = node.get("class_type", "")

                            # WanVideo text encoder (our I2V workflow) - skip short motion prompts
                            if "positive_prompt" in inputs and isinstance(
                                inputs["positive_prompt"], str
                            ):
                                if len(
                                    inputs["positive_prompt"]
                                ) > 50 and not metadata.get("prompt"):
                                    metadata["prompt"] = inputs["positive_prompt"]
                                    metadata["source"] = "comfyui_wan"
                            if "negative_prompt" in inputs and isinstance(
                                inputs["negative_prompt"], str
                            ):
                                if len(
                                    inputs["negative_prompt"]
                                ) > 10 and not metadata.get("negative_prompt"):
                                    metadata["negative_prompt"] = inputs[
                                        "negative_prompt"
                                    ]

                            # CLIPTextEncode (standard ComfyUI T2I) - prefer longer prompts
                            if "text" in inputs and isinstance(inputs["text"], str):
                                text = inputs["text"]
                                if len(text) > 20:
                                    # Check if it's a positive or negative prompt
                                    if "negative" in class_type.lower():
                                        if not metadata.get("negative_prompt") or len(
                                            text
                                        ) > len(metadata.get("negative_prompt", "")):
                                            metadata["negative_prompt"] = text
                                    else:
                                        # Prefer longer prompts (T2I prompts are usually longer than I2V motion prompts)
                                        current = metadata.get("prompt", "")
                                        if len(text) > len(current):
                                            metadata["prompt"] = text
                                            metadata["source"] = "comfyui"
                except json.JSONDecodeError as exc:
                    logger.debug(
                        "🐛 Failed to decode JSON from PNG 'prompt' metadata: %s", exc
                    )

            # A1111/Invoke AI format (parameters in 'parameters' key)
            if "parameters" in info and not metadata.get("prompt"):
                params_text = info["parameters"]
                # Format: "prompt text\nNegative prompt: negative text\nSteps: X, ..."
                lines = params_text.split("\n")
                if lines:
                    # First line(s) until "Negative prompt:" is the positive prompt
                    positive_lines = []
                    negative_started = False
                    for line in lines:
                        if line.startswith("Negative prompt:"):
                            negative_started = True
                            neg = line.replace("Negative prompt:", "").strip()
                            if neg:
                                metadata["negative_prompt"] = neg
                        elif line.startswith("Steps:"):
                            # Parse generation params
                            parts = line.split(",")
                            for part in parts:
                                if ":" in part:
                                    k, v = part.split(":", 1)
                                    k = k.strip().lower().replace(" ", "_")
                                    v = v.strip()
                                    if k in ["steps", "cfg", "seed", "sampler"]:
                                        metadata[k] = v
                        elif not negative_started:
                            positive_lines.append(line)

                    if positive_lines:
                        metadata["prompt"] = "\n".join(positive_lines).strip()
                    metadata["source"] = "a1111"

        logger.info(
            f"📋 Extracted metadata from {file.filename}: {list(metadata.keys())}"
        )

    except Exception as e:
        logger.warning(f"⚠️ Failed to extract metadata from {file.filename}: {e}")

    return metadata


class ExtractMetadataURLRequest(BaseModel):
    image_url: str


@app.post("/extract-metadata-url")
async def extract_metadata_from_url(request: ExtractMetadataURLRequest):
    """
    Extract workflow/prompt metadata from an image URL.
    Supports ComfyUI output URLs and local backend URLs.
    """
    image_url = _validate_public_image_url(request.image_url)
    metadata = {}

    try:
        # Download image from URL
        async with httpx.AsyncClient() as client:
            response = await client.get(image_url, timeout=30.0, follow_redirects=False)
            response.raise_for_status()
            content = response.content
        content_type = response.headers.get("content-type", "").lower()
        if "image/" not in content_type:
            raise HTTPException(status_code=400, detail="URL did not return an image")
        if len(content) > MAX_METADATA_IMAGE_BYTES:
            raise HTTPException(status_code=400, detail="Image is too large")

        # Extract metadata (same logic as file upload)
        img = Image.open(io.BytesIO(content))

        if hasattr(img, "info"):
            info = img.info

            # Oelala params (our format)
            if "oelala_params" in info:
                try:
                    params = json.loads(info["oelala_params"])
                    metadata["positive_prompt"] = params.get("prompt", "")
                    metadata["negative_prompt"] = params.get("negative_prompt", "")
                    metadata["workflow"] = params.get("workflow", "")
                    metadata["source"] = "oelala"
                    # Check for preserved original T2I prompt
                    if params.get("original_t2i_prompt"):
                        metadata["positive_prompt"] = params["original_t2i_prompt"]
                        metadata["source"] = "oelala_t2i"
                except json.JSONDecodeError:
                    # Ignore malformed oelala_params JSON in PNG metadata
                    pass

            # ComfyUI workflow format
            if "prompt" in info and not metadata.get("positive_prompt"):
                try:
                    workflow = json.loads(info["prompt"])
                    for node_id, node in workflow.items():
                        if isinstance(node, dict):
                            inputs = node.get("inputs", {})
                            class_type = node.get("class_type", "")

                            # Look for prompt inputs in various node types
                            # Wan nodes use positive_prompt/negative_prompt
                            if "positive_prompt" in inputs and isinstance(
                                inputs["positive_prompt"], str
                            ):
                                text = inputs["positive_prompt"].strip()
                                if text and len(text) > 5:
                                    current = metadata.get("positive_prompt", "")
                                    if len(text) > len(current):
                                        metadata["positive_prompt"] = text
                                        metadata["source"] = "comfyui_wan"

                            if "negative_prompt" in inputs and isinstance(
                                inputs["negative_prompt"], str
                            ):
                                text = inputs["negative_prompt"].strip()
                                if text and len(text) > 3:
                                    metadata["negative_prompt"] = text

                            # CLIP/text nodes use 'text' key
                            if "text" in inputs and isinstance(inputs["text"], str):
                                text = inputs["text"].strip()
                                if text and len(text) > 10:
                                    if "negative" in class_type.lower():
                                        if not metadata.get("negative_prompt") or len(
                                            text
                                        ) > len(metadata.get("negative_prompt", "")):
                                            metadata["negative_prompt"] = text
                                    else:
                                        current = metadata.get("positive_prompt", "")
                                        if len(text) > len(current):
                                            metadata["positive_prompt"] = text
                                            metadata["source"] = "comfyui"
                except json.JSONDecodeError as exc:
                    # 🐛 Ignore malformed JSON in embedded prompt metadata, but log for debugging
                    logger.debug(
                        "Failed to decode JSON from PNG 'prompt' metadata, skipping: %s",
                        exc,
                    )

            # A1111 format
            if "parameters" in info and not metadata.get("positive_prompt"):
                params_text = info["parameters"]
                lines = params_text.split("\n")
                positive_lines = []
                for line in lines:
                    if line.startswith("Negative prompt:"):
                        metadata["negative_prompt"] = line.replace(
                            "Negative prompt:", ""
                        ).strip()
                        break
                    elif not line.startswith("Steps:"):
                        positive_lines.append(line)
                if positive_lines:
                    metadata["positive_prompt"] = "\n".join(positive_lines).strip()
                    metadata["source"] = "a1111"

        logger.info(f"📋 Extracted metadata from URL: {list(metadata.keys())}")

    except HTTPException:
        raise
    except Exception as e:
        logger.warning(f"⚠️ Failed to extract metadata from URL: {e}")
        metadata["error"] = "Failed to extract metadata from URL"

    return metadata


def _non_negative_float_env(name: str, default: float) -> float:
    """Read a non-negative float from the environment; bad/empty values use *default*."""
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    try:
        value = float(raw)
    except ValueError:
        return default
    return value if math.isfinite(value) and value >= 0 else default


def _positive_float_env(name: str, default: float) -> float:
    """Read a positive float from the environment; bad/empty values use *default*."""
    value = _non_negative_float_env(name, default)
    return value if value > 0 else default


def _bounded_positive_int_env(name: str, default: int, maximum: int) -> int:
    """Read a positive int from the environment, clamped to *maximum*.

    Empty, non-integer or non-positive values use *default* so a bad value
    cannot disable the probe or raise on the request path.
    """
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    try:
        value = int(raw.strip())
    except ValueError:
        return default
    if value < 1:
        return default
    return min(value, maximum)


HEALTH_COMFYUI_TIMEOUT_SECONDS = _positive_float_env("HEALTH_COMFYUI_TIMEOUT", 1.0)
HEALTH_RUNPOD_TIMEOUT_SECONDS = _positive_float_env("HEALTH_RUNPOD_TIMEOUT", 1.0)
# Sequential /health polls reuse a recent RunPod reachability result instead of
# sending an authenticated RunPod request on every dashboard poll. Concurrent
# polls still share the single-flight probe; the TTL bounds how stale the
# component signal can be. Set HEALTH_RUNPOD_CACHE=0 to disable reuse.
HEALTH_RUNPOD_CACHE_SECONDS = _non_negative_float_env("HEALTH_RUNPOD_CACHE", 15.0)
# Scheduling headroom for the outer wait_for so a probe that finishes close to
# the client timeout is not discarded while the worker thread is still returning.
HEALTH_PROBE_GRACE_SECONDS = 0.1
#
# A probe that has not returned after this long is treated as wedged so the
# next poll may start a fresh probe. The generation guard keeps the old
# worker's finally block from clearing the newer probe's state.
HEALTH_PROBE_STALE_SECONDS = 5.0
#
# Maximum number of live probe workers per state. One slot is reserved for a
# stale replacement; once every slot holds a wedged worker, further polls
# report unavailable instead of spawning another permanently blocked thread.
HEALTH_PROBE_MAX_WORKERS = 2
# Upper bound for an env-configured worker cap: the cap exists to stop
# unbounded probe-thread growth, so an accidental huge value is clamped.
HEALTH_PROBE_MAX_WORKERS_LIMIT = 32


def _health_probe_max_workers() -> int:
    """Resolve the probe-worker cap at call time so env changes take effect."""
    return _bounded_positive_int_env(
        "HEALTH_PROBE_MAX_WORKERS",
        HEALTH_PROBE_MAX_WORKERS,
        HEALTH_PROBE_MAX_WORKERS_LIMIT,
    )


class _ProbeState:
    """Single-flight probe state: share the in-flight result, expire stale probes."""

    def __init__(self) -> None:
        self.cond = threading.Condition()
        self.inflight = False
        self.generation = 0
        self.started_at = 0.0
        self.result = False
        self.workers = 0

    def run(
        self,
        probe,
        wait_budget: float,
        stale_after: float,
        max_workers: int | None = None,
    ) -> bool:
        if max_workers is None:
            max_workers = _health_probe_max_workers()
        with self.cond:
            now = time.monotonic()
            if self.inflight and now - self.started_at < stale_after:
                # Wait for the running probe instead of reporting a false
                # negative for a healthy backend that is just slower.
                self.cond.wait_for(
                    lambda: not self.inflight,
                    timeout=wait_budget,
                )
                if self.inflight:
                    return False
                return self.result
            if self.workers >= max_workers:
                # Every worker slot is occupied by a probe that has not
                # returned yet; refuse to replace instead of spawning another
                # permanently blocked thread.
                return False
            # No probe in flight, or the previous one is wedged past stale_after:
            # start a fresh probe. The generation guard keeps the wedged
            # worker's finally block from clearing this newer probe's state.
            self.generation += 1
            generation = self.generation
            self.inflight = True
            self.started_at = now
            self.workers += 1
        result = False
        try:
            result = bool(probe())
        except Exception:
            result = False
        finally:
            with self.cond:
                self.workers -= 1
                if generation == self.generation:
                    self.result = result
                    self.inflight = False
                    self.cond.notify_all()
        return result


_comfyui_probe_state = _ProbeState()
_runpod_probe_state = _ProbeState()
_runpod_probe_cache_lock = threading.Lock()
_runpod_probe_cache: dict = {}


def _comfyui_probe_once() -> bool:
    """Single-flight ComfyUI probe: concurrent callers share the in-flight result."""
    wait_budget = HEALTH_COMFYUI_TIMEOUT_SECONDS + HEALTH_PROBE_GRACE_SECONDS

    def _probe() -> bool:
        factory = get_comfyui_client
        client = factory() if factory else None
        return bool(
            client and client.is_available(timeout=HEALTH_COMFYUI_TIMEOUT_SECONDS)
        )

    return _comfyui_probe_state.run(
        _probe,
        wait_budget=wait_budget,
        stale_after=max(wait_budget, HEALTH_PROBE_STALE_SECONDS),
    )


def _runpod_health_request(url: str, api_key: str, timeout: float) -> bool:
    """Run one bounded, authenticated RunPod health request; never raise.

    Returns False on transport errors, timeouts, rejected credentials, a
    non-2xx response, or an error payload so a configured-but-unreachable
    RunPod is never reported as available.
    """
    try:
        response = httpx.get(
            url,
            headers={"Authorization": f"Bearer {api_key}"},
            timeout=timeout,
        )
        if not 200 <= response.status_code < 300:
            return False
        payload = response.json()
    except Exception:
        return False

    if not isinstance(payload, dict) or payload.get("error"):
        return False
    status = payload.get("status")
    if status is not None and not isinstance(status, str):
        return False
    return status not in ("error", "no_endpoint", "unavailable")


def _runpod_reachable(client, timeout: float) -> bool:
    """Return True only when RunPod is configured and answers a bounded probe.

    ``RunPodClient.is_available()`` only checks configuration (API key
    present). A configured API key alone says nothing about reachability: the
    client also needs a configured endpoint and the RunPod API has to accept
    an authenticated request within *timeout*. Any failure is reported as
    unreachable so ``degraded`` stays honest while ComfyUI is offline.
    """
    if not client or not client.is_available() or not client.has_endpoint():
        return False
    endpoint_id = client.default_endpoint_id
    if not endpoint_id:
        endpoint_ids = getattr(client, "endpoint_ids", None) or ()
        endpoint_id = endpoint_ids[0] if endpoint_ids else None
    api_key = client.api_key
    if not endpoint_id or not api_key:
        return False

    from runpod_client import RUNPOD_API_BASE

    return _runpod_health_request(
        f"{RUNPOD_API_BASE}/{endpoint_id}/health", api_key, timeout
    )


def _runpod_probe_cache_signature(client) -> tuple:
    """Identify the configured RunPod state a cached probe result belongs to."""
    return (
        client,
        getattr(client, "default_endpoint_id", None),
        tuple(getattr(client, "endpoint_ids", None) or ()),
        getattr(client, "api_key", None),
    )


def _runpod_probe_once() -> bool:
    """Single-flight RunPod probe: concurrent callers share the in-flight result.

    A completed result is reused for HEALTH_RUNPOD_CACHE_SECONDS so sequential
    dashboard polls do not each send an authenticated RunPod request; the
    signature keeps a different client/config from reusing a stale result.
    """
    wait_budget = HEALTH_RUNPOD_TIMEOUT_SECONDS + HEALTH_PROBE_GRACE_SECONDS

    cache_signature = _runpod_probe_cache_signature(_runpod)
    if HEALTH_RUNPOD_CACHE_SECONDS > 0:
        now = time.monotonic()
        with _runpod_probe_cache_lock:
            cached_at = _runpod_probe_cache.get("at", 0.0)
            if (
                _runpod_probe_cache.get("signature") == cache_signature
                and now - cached_at < HEALTH_RUNPOD_CACHE_SECONDS
            ):
                return bool(_runpod_probe_cache.get("result", False))

    def _probe() -> bool:
        return _runpod_reachable(_runpod, HEALTH_RUNPOD_TIMEOUT_SECONDS)

    result = _runpod_probe_state.run(
        _probe,
        wait_budget=wait_budget,
        stale_after=max(wait_budget, HEALTH_PROBE_STALE_SECONDS),
    )
    with _runpod_probe_cache_lock:
        _runpod_probe_cache.update(
            signature=cache_signature, result=result, at=time.monotonic()
        )
    return result


@app.get("/health")
async def health_check():
    """Backend liveness; ComfyUI availability is a separate component signal."""

    # Probe ComfyUI with a short bounded timeout: the backend must answer even
    # when a caretaker wake proxy is wedged and would otherwise hold this route
    # for the full five-second ComfyUI timeout.
    async def _probe_comfyui() -> bool:
        try:
            # The ComfyUI probe does blocking network I/O, and a requests
            # timeout does not bound DNS resolution. _comfyui_probe_once() is
            # single-flight so a stuck probe cannot accumulate one
            # default-executor thread per /health poll; overlapping polls share
            # the in-flight probe result instead of reporting a false negative.
            return bool(
                await asyncio.wait_for(
                    asyncio.to_thread(_comfyui_probe_once),
                    timeout=HEALTH_COMFYUI_TIMEOUT_SECONDS + HEALTH_PROBE_GRACE_SECONDS,
                )
            )
        except Exception:
            # ComfyUI client not available, failed or timed out.
            return False

    async def _probe_runpod() -> bool:
        try:
            # RunPod reachability is an authenticated health request to the
            # configured endpoint (bounded by HEALTH_RUNPOD_TIMEOUT_SECONDS).
            # _runpod_probe_once() is single-flight so a stuck probe cannot
            # pile up one executor thread per /health poll.
            return bool(
                await asyncio.wait_for(
                    asyncio.to_thread(_runpod_probe_once),
                    timeout=HEALTH_RUNPOD_TIMEOUT_SECONDS + HEALTH_PROBE_GRACE_SECONDS,
                )
            )
        except Exception:
            # A failing or hanging RunPod probe is reported as unavailable; the
            # backend itself must still answer /health.
            return False

    comfyui_available, runpod_available = await asyncio.gather(
        _probe_comfyui(), _probe_runpod()
    )

    # The backend is alive when it can answer this route. Storage/media access
    # does not depend on ComfyUI, so a ComfyUI/caretaker outage is reported as
    # a separate component rather than as a dead backend. ``degraded`` means no
    # generation path is advertised: local ComfyUI is not reachable and RunPod
    # is not configured or fails its bounded reachability probe.
    # ``runpod_available`` is true only when RunPod is configured (API key and
    # endpoint present) and answers an authenticated health request; a
    # configured-but-unreachable or bad-credential RunPod no longer masks a
    # ComfyUI outage. The RunPod probe result is cached briefly
    # (HEALTH_RUNPOD_CACHE_SECONDS) so per-poll latency and RunPod API traffic
    # stay bounded.
    return {
        "status": "healthy",
        "timestamp": datetime.now().isoformat(),
        "version": app.version,
        "degraded": not (comfyui_available or runpod_available),
        "comfyui_available": comfyui_available,
        "runpod_available": runpod_available,
        "upload_dir": str(UPLOAD_DIR),
        "output_dir": str(OUTPUT_DIR),
    }


@app.get("/health/deep")
async def deep_health_check():
    """Extended health check — tests ComfyUI, storage, and Supabase connectivity."""
    checks = {}

    # ComfyUI
    try:
        if get_comfyui_client:
            client = get_comfyui_client()
            available = (
                await asyncio.to_thread(client.is_available) if client else False
            )
            checks["comfyui"] = {"ok": available}
        else:
            checks["comfyui"] = {"ok": False, "error": "client not loaded"}
    except Exception as e:
        logger.warning(f"ComfyUI health check failed: {e}")
        checks["comfyui"] = {"ok": False, "error": "ComfyUI health check failed"}

    # MinIO storage
    try:
        from storage_client import get_client as _get_sc

        _sc = _get_sc()
        _sh = await asyncio.to_thread(_sc.health)
        checks["storage"] = {"ok": _sh.get("status") == "healthy", "backend": "minio"}
    except Exception as e:
        logger.warning(f"MinIO health check failed: {e}")
        checks["storage"] = {"ok": False, "error": "MinIO health check failed"}

    # Supabase
    try:
        import httpx as _hx

        _sb_url = os.getenv("SUPABASE_URL", "")
        _sb_key = os.getenv("SUPABASE_ANON_KEY", "")
        if _sb_url and _sb_key:
            async with _hx.AsyncClient(timeout=3) as hc:
                r = await hc.get(
                    f"{_sb_url}/rest/v1/",
                    headers={"apikey": _sb_key, "Authorization": f"Bearer {_sb_key}"},
                )
                checks["supabase"] = {"ok": r.status_code in (200, 401, 406)}
        else:
            checks["supabase"] = {"ok": False, "error": "not configured"}
    except Exception as e:
        logger.warning(f"Supabase health check failed: {e}")
        checks["supabase"] = {"ok": False, "error": "Supabase health check failed"}

    # Disk space
    try:
        disk = shutil.disk_usage(str(paths.checkout_root()))
        checks["disk"] = {
            "ok": disk.free > 1_000_000_000,  # >1 GB free
            "total_gb": round(disk.total / 1e9, 1),
            "free_gb": round(disk.free / 1e9, 1),
            "used_pct": round(disk.used / disk.total * 100, 1),
        }
    except Exception as e:
        logger.warning(f"Disk health check failed: {e}")
        checks["disk"] = {"ok": False, "error": "Disk health check failed"}

    all_ok = all(c.get("ok", False) for c in checks.values())
    return {
        "status": "healthy" if all_ok else "degraded",
        "timestamp": datetime.now().isoformat(),
        "checks": checks,
    }


@app.get("/api/admin/metrics")
async def get_metrics(user: User = Depends(get_current_user)):
    """Admin-only request metrics dashboard data."""
    await check_admin(user)

    # Compute per-endpoint latency summaries
    latency_summary = {}
    for path, values in _request_metrics["endpoint_latencies"].items():
        if values:
            vals = sorted(values)
            n = len(vals)
            latency_summary[path] = {
                "count": n,
                "avg_ms": round(sum(vals) / n, 1),
                "p50_ms": round(vals[n // 2], 1),
                "p95_ms": round(vals[int(n * 0.95)], 1)
                if n >= 2
                else round(vals[-1], 1),
                "max_ms": round(vals[-1], 1),
            }

    # Sort by request count descending
    latency_summary = dict(
        sorted(latency_summary.items(), key=lambda kv: kv[1]["count"], reverse=True)
    )

    return {
        "total_requests": _request_metrics["total_requests"],
        "total_errors": _request_metrics["total_errors"],
        "error_rate_pct": (
            round(
                _request_metrics["total_errors"]
                / max(_request_metrics["total_requests"], 1)
                * 100,
                2,
            )
        ),
        "status_counts": dict(_request_metrics["status_counts"]),
        "started_at": _request_metrics["started_at"],
        "uptime_seconds": round(
            (
                datetime.now() - datetime.fromisoformat(_request_metrics["started_at"])
            ).total_seconds()
        ),
        "endpoint_latencies": latency_summary,
        "sentry_enabled": bool(_sentry_dsn),
    }


# =============================================================================
# RUNPOD CLOUD GPU ENDPOINTS
# =============================================================================


@app.get("/runpod/status")
async def runpod_status(user: User = Depends(get_current_user)):
    """Check if RunPod cloud GPU is configured and available."""
    if not _runpod:
        return {
            "available": False,
            "reason": "RunPod not configured (RUNPOD_API_KEY missing)",
        }

    try:
        account = await _runpod.get_account_info()
        endpoints = await _runpod.list_endpoints()
        return {
            "available": True,
            "has_endpoint": _runpod.has_endpoint(),
            "default_endpoint_id": _runpod.default_endpoint_id,
            "endpoint_count": len(endpoints),
            "endpoints": [
                {"id": ep.get("id"), "name": ep.get("name"), "gpuIds": ep.get("gpuIds")}
                for ep in endpoints
            ],
            "account": {
                "balance": account.get("clientBalance", 0),
                "spend_limit": account.get("spendLimit", 0),
                "current_spend_per_hr": account.get("currentSpendPerHr", 0),
            },
            "active_jobs": _runpod.get_job_stats(),
        }
    except Exception as e:
        logger.error(f"RunPod status check failed: {e}")
        return {"available": False, "reason": "RunPod status check failed"}


@app.get("/runpod/health")
async def runpod_endpoint_health(user: User = Depends(get_current_user)):
    """Check health of the RunPod serverless endpoint (worker status)."""
    if not _runpod or not _runpod.has_endpoint():
        return {"status": "unavailable", "reason": "No RunPod endpoint configured"}

    try:
        health = await _runpod.get_endpoint_health()
        return {"status": "ok", "endpoint_id": _runpod.default_endpoint_id, **health}
    except Exception as e:
        logger.warning(f"RunPod health check failed: {e}")
        return {"status": "error", "error": "RunPod health check failed"}


@app.get("/runpod/job/{job_id}")
async def runpod_job_status(job_id: str, user: User = Depends(get_current_user)):
    """Get status of a specific RunPod job."""
    if not _runpod:
        raise HTTPException(status_code=503, detail="RunPod not configured")

    try:
        job = await _runpod.get_job_status(job_id)
        return {
            "job_id": job.id,
            "status": job.status.value,
            "output": job.output,
            "error": job.error,
            "execution_time_ms": job.execution_time_ms,
            "created_at": job.created_at,
            "completed_at": job.completed_at,
        }
    except Exception as e:
        logger.error(f"RunPod job status failed: {e}")
        raise HTTPException(status_code=500, detail="Failed to get RunPod job status")


@app.post("/runpod/cancel/{job_id}")
async def runpod_cancel_job(job_id: str, user: User = Depends(get_current_user)):
    """Cancel a running RunPod job."""
    if not _runpod:
        raise HTTPException(status_code=503, detail="RunPod not configured")

    success = await _runpod.cancel_job(job_id)
    return {"success": success, "job_id": job_id}


@app.post("/runpod/submit")
async def runpod_submit_workflow(
    request: Request, user: User = Depends(get_current_user)
):
    """
    Submit a raw ComfyUI workflow to RunPod (admin/advanced use).
    Body: {"workflow": {...}, "images": {"filename": "<base64>"}}
    """
    if not _runpod or not _runpod.has_endpoint():
        raise HTTPException(
            status_code=503,
            detail="RunPod not available or no endpoint deployed",
        )

    body = await request.json()
    workflow = body.get("workflow")
    if not workflow:
        raise HTTPException(status_code=400, detail="workflow field required")

    images = body.get("images", {})
    extra = {}
    if images:
        extra["images"] = images

    try:
        job = await _runpod.submit_workflow(workflow, extra_input=extra or None)
        logger.info(f"☁️ RunPod job submitted: {job.id}")
        return {
            "success": True,
            "job_id": job.id,
            "status": job.status.value,
            "endpoint_id": job.endpoint_id,
        }
    except Exception as e:
        logger.error(f"RunPod submit failed: {e}")
        raise HTTPException(status_code=500, detail="RunPod submit failed")


def _parse_mtime(val) -> float:
    """Convert modified_at (ISO string or datetime) to unix timestamp for sorting.

    Uses stdlib parsing only: python-dateutil is not a declared dependency and is
    absent from the backend service interpreter, so importing it here made every
    media item's mtime parse as 0.0 and broke date sorting in the UI.
    """
    if val is None:
        return 0.0
    if isinstance(val, datetime):
        try:
            return val.timestamp()
        except (OverflowError, OSError, ValueError):
            return 0.0
    if isinstance(val, str):
        text = val.strip()
        if not text:
            return 0.0
        # Normalize the ISO-8601 UTC designator to an explicit offset.
        if text[-1] in ("Z", "z"):
            text = text[:-1] + "+00:00"
        try:
            # Naive datetimes are interpreted as local time by timestamp(),
            # preserving the previous datetime/dateutil behavior.
            return datetime.fromisoformat(text).timestamp()
        except (OverflowError, OSError, ValueError):
            return 0.0
    return 0.0


# Media-type fallbacks for user-storage objects whose stored ``media_type`` says nothing
# useful. The mixed ``uploads/`` library can hold any of the three kinds, and the storage
# listing does not carry a content type, so the file extension is the remaining signal.
_USER_MEDIA_KIND_EXTENSIONS = {
    "video": {"mp4", "webm", "mov", "avi", "mkv", "m4v", "flv"},
    "audio": {"mp3", "wav", "flac", "ogg", "m4a", "aac", "opus"},
    "image": {
        "png",
        "jpg",
        "jpeg",
        "webp",
        "gif",
        "bmp",
        "tif",
        "tiff",
        "avif",
        "heic",
        "heif",
    },
}


def _classify_user_media_kind(obj: dict, *, upload: bool = False) -> Optional[str]:
    """Classify a user-storage object as ``video``, ``audio`` or ``image``.

    Stored media types win (videos/audio/images); content type and file extension
    cover objects from the mixed ``uploads/`` library, which only knows "uploads".
    Unknown uploads are skipped instead of posing as images; other objects keep the
    historical image fallback.
    """
    media_type = str(obj.get("media_type") or "").lower()
    if media_type in ("videos", "video"):
        return "video"
    if media_type == "audio":
        return "audio"
    if media_type in ("images", "image"):
        return "image"

    content_type = str(obj.get("content_type") or "").lower()
    if content_type.startswith("video/"):
        return "video"
    if content_type.startswith("audio/"):
        return "audio"
    if content_type.startswith("image/"):
        return "image"

    filename = str(obj.get("filename") or obj.get("key") or "")
    ext = filename.rsplit(".", 1)[-1].lower() if "." in filename else ""
    for kind, extensions in _USER_MEDIA_KIND_EXTENSIONS.items():
        if ext in extensions:
            return kind
    return None if upload else "image"


def _list_user_media_with_uploads(storage, user_id: str, media_type: Optional[str]):
    """List a user's storage objects, adding the uploads library to typed views.

    With no type filter (``None``) ``list_user_media`` already walks the whole
    bucket, uploads included. Typed prefixes (images/videos/audio) never include
    ``uploads/``, so those views merge in only the uploads whose classified kind
    matches the requested prefix (plural aliases like ``type=images`` included).
    """
    objects = storage.list_user_media(user_id, media_type)
    if media_type not in ("images", "videos", "audio"):
        return objects

    expected_kind = {"images": "image", "videos": "video", "audio": "audio"}[media_type]
    seen = {(obj.get("media_type"), obj.get("filename")) for obj in objects}
    for obj in storage.list_user_media(user_id, "uploads"):
        upload_key = (obj.get("media_type") or "uploads", obj.get("filename"))
        if upload_key in seen:
            continue
        if _classify_user_media_kind(obj, upload=True) != expected_kind:
            continue
        seen.add(upload_key)
        objects.append(obj)
    return objects


def _user_media_api_item(
    obj: dict,
    owner_id: str,
    *,
    admin_url: bool = False,
    include_owner: bool = False,
) -> Optional[dict]:
    """Build the unified-media item for a user-storage object.

    Returns ``None`` for non-media uploads (documents and other unknown files).
    """
    key = obj.get("key", "")
    filename = obj.get("filename", key.split("/")[-1] if "/" in key else key)
    obj_type = obj.get("media_type", "")
    item_type = _classify_user_media_kind(obj, upload=obj_type == "uploads")
    if item_type is None:
        return None

    url_prefix = f"/admin/user-media/{owner_id}" if admin_url else "/user/media"
    item = {
        "name": filename,
        "filename": filename,
        "type": item_type,
        "url": f"{url_prefix}/{obj_type}/{filename}",
        "size": obj.get("size", 0),
        "modified": obj.get("modified_at", ""),
        "mtime": _parse_mtime(obj.get("modified_at")),
        "source": "user",
        "visibility": "private",  # User storage = private by default
    }
    if include_owner:
        item["owner_id"] = owner_id
    return item


@app.get("/api/media/unified")
async def list_unified_media(
    type: str = "all",
    source: str = "all",
    # Admin-only filters
    filter_user_id: Optional[str] = None,  # Admin: filter by specific user
    include_all_users: bool = False,  # Admin: show media from all users
    user: User = Depends(get_current_user),
):
    """
    Unified media endpoint that aggregates all media sources.

    Args:
        type: Filter by media type ('all', 'video', 'image', 'audio')
        source: Filter by source ('all', 'user', 'generated', 'comfyui-local', 'public')
               - 'user': User's private storage (always visible to owner)
               - 'generated': Generated media (admin only)
               - 'comfyui-local': ComfyUI output (admin only)
               - 'public': Published gallery items (everyone)
        filter_user_id: (Admin only) Filter to show media from specific user
        include_all_users: (Admin only) Include media from all users

    Returns:
        Combined list of media from all accessible sources
        For admin: includes owner_id, owner_email, visibility fields
    """
    try:
        storage = get_storage_client()
        all_media = []

        # Check admin status for accessing generated/comfyui-local
        is_admin = await check_admin(user)

        # Determine which user's media to fetch
        # Admin can view other users' media
        target_user_id = user.id
        if is_admin:
            if filter_user_id:
                target_user_id = filter_user_id
            elif include_all_users:
                target_user_id = None  # Signal to fetch all users

        # User's own media (or filtered user for admin)
        if source in ("all", "user"):
            try:
                media_type = None
                if type != "all":
                    type_map = {"video": "videos", "image": "images", "audio": "audio"}
                    media_type = type_map.get(type, type)

                if target_user_id:
                    # Fetch specific user's media
                    objects = _list_user_media_with_uploads(
                        storage, target_user_id, media_type
                    )
                    for obj in objects:
                        item = _user_media_api_item(
                            obj, target_user_id, include_owner=is_admin
                        )
                        if item is None:
                            continue
                        if type in ("image", "video", "audio") and item["type"] != type:
                            continue
                        all_media.append(item)
                elif is_admin and include_all_users:
                    # Admin: list all users' media
                    # List buckets that start with "users/"
                    try:
                        # Discover user IDs from storage
                        all_user_objects = storage.list("users")
                        user_ids: set[str] = set()
                        for obj in all_user_objects:
                            key = obj.get("key", "")
                            if "/" in key:
                                user_ids.add(key.split("/")[0])
                        for uid in user_ids:
                            try:
                                objects = _list_user_media_with_uploads(
                                    storage, uid, media_type
                                )
                                for obj in objects:
                                    item = _user_media_api_item(
                                        obj, uid, admin_url=True, include_owner=True
                                    )
                                    if item is None:
                                        continue
                                    if (
                                        type in ("image", "video", "audio")
                                        and item["type"] != type
                                    ):
                                        continue
                                    all_media.append(item)
                            except Exception:
                                pass  # Skip users with no media
                    except Exception as e:
                        logger.debug(f"Error listing all users: {e}")
            except Exception as e:
                logger.debug(f"User media not found: {e}")

        # Generated media (admin only)
        if is_admin and source in ("all", "generated"):
            try:
                objects = storage.list("generated")
                for obj in objects:
                    key = obj.get("key", "")
                    if not key or key == ".":
                        continue
                    # Skip user generation artifacts that leaked into generated bucket
                    if key.startswith("users/"):
                        continue
                    # Keep full key as filename for proper deletion
                    filename = key

                    # Determine type from extension — skip non-media files
                    ext = filename.lower().split(".")[-1] if "." in filename else ""
                    if ext in ("mp4", "webm", "mov", "avi"):
                        item_type = "video"
                    elif ext in ("mp3", "wav", "flac", "ogg"):
                        item_type = "audio"
                    elif ext in ("png", "jpg", "jpeg", "webp", "gif", "bmp", "tiff"):
                        item_type = "image"
                    else:
                        continue  # Skip non-media files (logs, json, etc.)

                    # Filter by type if specified
                    if type != "all" and item_type != type:
                        continue

                    all_media.append(
                        {
                            "name": key.split("/")[-1]
                            if "/" in key
                            else key,  # Display name
                            "filename": key,  # Full path for deletion
                            "type": item_type,
                            "url": f"/media/generated/{key}",
                            "size": obj.get("size", 0),
                            "modified": obj.get("modified_at", ""),
                            "mtime": _parse_mtime(obj.get("modified_at")),
                            "source": "generated",
                            "visibility": "dev",  # Generated = dev visibility
                        }
                    )
            except Exception as e:
                logger.debug(f"Generated media error: {e}")

        # ComfyUI local output (admin only)
        if is_admin and source in ("all", "comfyui-local"):
            try:
                objects = storage.list("comfyui-local")
                for obj in objects:
                    key = obj.get("key", "")
                    if not key or key == ".":
                        continue
                    filename = key
                    ext = filename.lower().split(".")[-1] if "." in filename else ""

                    if ext in ("mp4", "webm", "mov", "avi"):
                        item_type = "video"
                    elif ext in ("mp3", "wav", "flac", "ogg"):
                        item_type = "audio"
                    elif ext in ("png", "jpg", "jpeg", "webp", "gif"):
                        item_type = "image"
                    else:
                        continue

                    if type != "all" and item_type != type:
                        continue

                    all_media.append(
                        {
                            "name": filename,
                            "filename": filename,
                            "type": item_type,
                            "url": f"/comfyui/output/{filename}",
                            "size": obj.get("size", 0),
                            "modified": obj.get("modified_at", ""),
                            "mtime": _parse_mtime(obj.get("modified_at")),
                            "source": "comfyui-local",
                            "visibility": "dev",
                        }
                    )
            except Exception as e:
                logger.debug(f"ComfyUI media error: {e}")

        # Public gallery items (everyone can see)
        if source in ("all", "public"):
            try:
                # Query published_media from Supabase
                from gallery_api import get_supabase_client

                supabase = get_supabase_client()
                if supabase:
                    query = supabase.table("published_media").select(
                        "id,user_id,storage_path,title,media_type,is_nsfw,thumbnail_url,created_at"
                    )

                    # Filter by type if specified
                    if type != "all":
                        query = query.eq("media_type", type)

                    # Non-admin users don't see NSFW by default
                    if not is_admin:
                        query = query.eq("is_nsfw", False)

                    response = query.order("created_at", desc=True).limit(100).execute()

                    for item in response.data or []:
                        # Determine URL based on storage_path
                        storage_path = item.get("storage_path", "")
                        if storage_path.startswith("video/"):
                            url = f"/user/media/videos/{storage_path.split('/', 1)[1]}"
                        elif storage_path.startswith("image/"):
                            url = f"/user/media/images/{storage_path.split('/', 1)[1]}"
                        else:
                            url = f"/gallery/media/{item['id']}"

                        all_media.append(
                            {
                                "id": item.get("id"),
                                "name": item.get("title", "Untitled"),
                                "filename": storage_path.split("/")[-1]
                                if "/" in storage_path
                                else storage_path,
                                "type": item.get("media_type", "image"),
                                "url": url,
                                "thumbnail_url": item.get("thumbnail_url"),
                                "source": "public",
                                "visibility": "public",
                                "is_nsfw": item.get("is_nsfw", False),
                                "owner_id": item.get("user_id"),
                                "mtime": _parse_mtime(
                                    item.get("created_at") or item.get("updated_at")
                                ),
                            }
                        )
            except Exception as e:
                logger.debug(f"Public gallery error: {e}")

        # Sort by mtime (newest first)
        all_media.sort(key=lambda x: x.get("mtime", 0), reverse=True)

        # Enrich items with generation time from lookup
        try:
            from websocket_handler import load_generation_times

            gen_times = load_generation_times()
            if gen_times:
                for item in all_media:
                    fname = item.get("filename", "")
                    # Also check just the basename (filename might have path prefix)
                    basename = fname.split("/")[-1] if "/" in fname else fname
                    gt = gen_times.get(basename) or gen_times.get(fname)
                    if gt:
                        item["generation_time"] = gt
        except Exception as e:
            logger.debug(f"Generation times enrichment skipped: {e}")

        # Deduplicate: if same file exists in both 'user' and 'generated' sources,
        # keep only the 'user' version (generated is dev/admin archive, user is canonical)
        if is_admin:
            # Build set of basenames+sizes from user source for fast lookup
            user_files = set()
            for m in all_media:
                if m.get("source") == "user":
                    basename = (
                        m.get("filename", "").split("/")[-1]
                        if "/" in m.get("filename", "")
                        else m.get("filename", "")
                    )
                    # Strip timestamp prefix (e.g. "20260408_151521_cloud_max..." -> "cloud_max...")
                    # User storage prepends "YYYYMMDD_HHMMSS_" prefix
                    user_files.add((basename, m.get("size", 0)))
                    # Also add without the timestamp prefix for matching
                    parts = basename.split("_", 2)
                    if len(parts) >= 3 and len(parts[0]) == 8 and len(parts[1]) == 6:
                        user_files.add((parts[2], m.get("size", 0)))

            # Filter out generated items that exist in user storage (same base name + size)
            before_count = len(all_media)
            all_media = [
                m
                for m in all_media
                if m.get("source") != "generated"
                or (
                    m.get("filename", "").split("/")[-1]
                    if "/" in m.get("filename", "")
                    else m.get("filename", ""),
                    m.get("size", 0),
                )
                not in user_files
            ]
            deduped = before_count - len(all_media)
            if deduped:
                logger.debug(
                    f"🔄 Deduped {deduped} generated items already in user storage"
                )

        # Count stats by source for admin
        stats = {
            "videos": sum(1 for m in all_media if m["type"] == "video"),
            "images": sum(1 for m in all_media if m["type"] == "image"),
            "audio": sum(1 for m in all_media if m["type"] == "audio"),
        }

        # Add source breakdown for admin
        source_stats = {}
        if is_admin:
            for m in all_media:
                src = m.get("source", "unknown")
                source_stats[src] = source_stats.get(src, 0) + 1

        return {
            "media": all_media,
            "stats": stats,
            "source_stats": source_stats if is_admin else {},
            "is_admin": is_admin,
            "total": len(all_media),
        }

    except Exception as e:
        logger.error(f"Failed to list unified media: {e}")
        raise HTTPException(status_code=500, detail="Failed to list media")


@app.get("/user/media")
async def list_user_media(type: str = "all", user: User = Depends(get_current_user)):
    """
    List media files for the authenticated user from MinIO.

    Args:
        type: Filter by media type ('all', 'images', 'videos', 'audio')

    Returns:
        List of user's media with metadata
    """
    try:
        storage = get_storage_client()

        # Map frontend types to storage types
        media_type = None
        if type != "all":
            type_map = {
                "video": "videos",
                "image": "images",
                "audio": "audio",
                "uploads": "uploads",
            }
            media_type = type_map.get(type, type)

        objects = storage.list_user_media(user.id, media_type)

        # Transform to match existing frontend format
        media = []
        for obj in objects:
            key = obj.get("key", "")
            filename = obj.get("filename", key.split("/")[-1] if "/" in key else key)
            obj_type = obj.get("media_type", "")

            # Determine type from media_type or content_type
            if obj_type == "videos" or (
                obj.get("content_type", "").startswith("video/")
            ):
                item_type = "video"
            elif obj_type == "audio" or (
                obj.get("content_type", "").startswith("audio/")
            ):
                item_type = "audio"
            else:
                item_type = "image"

            media.append(
                {
                    "name": filename,
                    "type": item_type,
                    "url": f"/user/media/{obj_type}/{filename}",
                    "size": obj.get("size", 0),
                    "modified": obj.get("modified_at", datetime.now()).isoformat()
                    if isinstance(obj.get("modified_at"), datetime)
                    else obj.get("modified_at", ""),
                    "mtime": _parse_mtime(obj.get("modified_at")),
                    "hash": obj.get("hash", ""),
                }
            )

        # Sort by modified (newest first)
        media.sort(key=lambda x: x.get("mtime", 0), reverse=True)

        # Count stats
        stats = {
            "videos": sum(1 for m in media if m["type"] == "video"),
            "images": sum(1 for m in media if m["type"] == "image"),
            "audio": sum(1 for m in media if m["type"] == "audio"),
        }

        return {"media": media, "stats": stats}

    except S3Error as e:
        # NoSuchBucket means user has no storage yet — return empty list
        if e.code in ("NoSuchKey", "NoSuchBucket"):
            logger.info(f"User {user.id} has no storage bucket yet")
            return {"media": [], "stats": {"videos": 0, "images": 0, "audio": 0}}
        logger.error(f"Failed to list user media: {e}")
        raise HTTPException(status_code=500, detail="Failed to retrieve user media")
    except Exception as e:
        logger.error(f"Failed to list user media: {e}")
        raise HTTPException(status_code=500, detail="Failed to retrieve user media")


# NOTE: must be registered BEFORE the generic route below — Starlette matches
# routes in registration order, and the generic {filename:path} route would
# otherwise swallow ".../workflow" URLs (its _safe_filename basename turns the
# tail into "workflow" -> NoSuchKey -> 404). This route was unreachable until
# this shim was added.
@app.get("/user/media/{media_type}/{filename:path}/workflow")
async def get_user_media_workflow_route(
    media_type: str,
    filename: str,
    user: User = Depends(get_current_user),
):
    """Serve the ComfyUI workflow embedded in a user's media file."""
    return await get_user_media_workflow(media_type, filename, user)


@app.get("/user/media/{media_type}/{filename:path}")
async def get_user_media(
    media_type: str,
    filename: str,
    request: Request,
    user: User = Depends(get_current_user),
):
    """
    Serve a user's media file from storage.
    Supports HTTP Range requests for video/audio seeking.
    """
    try:
        safe_media_type = _safe_user_media_type(media_type)
        safe_filename = _safe_filename(filename)
        storage = get_storage_client()
        debug_log(
            f"🔍 serving media {safe_media_type}/{safe_filename} for user {user.id}"
        )

        # Determine content type
        ext = Path(safe_filename).suffix.lower()
        content_types = {
            ".png": "image/png",
            ".jpg": "image/jpeg",
            ".jpeg": "image/jpeg",
            ".webp": "image/webp",
            ".gif": "image/gif",
            ".mp4": "video/mp4",
            ".webm": "video/webm",
            ".mov": "video/quicktime",
            ".wav": "audio/wav",
            ".mp3": "audio/mpeg",
            ".flac": "audio/flac",
            ".ogg": "audio/ogg",
        }
        content_type = content_types.get(ext, "application/octet-stream")

        bucket = f"users/{user.id}"
        storage_key = f"{safe_media_type}/{safe_filename}"

        headers = {
            "Content-Disposition": f'inline; filename="{safe_filename}"',
            "Accept-Ranges": "bytes",
            "Vary": "Origin",
        }

        origin = request.headers.get("origin")
        if origin and origin in ALLOWED_ORIGINS:
            headers["Access-Control-Allow-Origin"] = origin
            headers["Access-Control-Allow-Credentials"] = "true"

        # Handle Range request — needs stat() for total size
        range_header = request.headers.get("range")
        if range_header and range_header.startswith("bytes="):
            meta = storage.stat(bucket, storage_key)
            if meta is None:
                raise HTTPException(status_code=404, detail="Media not found")

            total_size = meta["size"]
            if meta.get("etag"):
                headers["ETag"] = f'"{meta["etag"]}"'
            if meta.get("last_modified"):
                headers["Last-Modified"] = format_last_modified(meta["last_modified"])

            try:
                parsed = parse_range_header(range_header, total_size)
                if parsed is not None:
                    range_start, range_end = parsed
                    content_length = range_end - range_start + 1
                    content = storage.get_object_range(
                        bucket,
                        storage_key,
                        offset=range_start,
                        length=content_length,
                    )
                    headers["Content-Range"] = (
                        f"bytes {range_start}-{range_end}/{total_size}"
                    )
                    headers["Content-Length"] = str(content_length)
                    return Response(
                        content=content,
                        status_code=206,
                        media_type=content_type,
                        headers=headers,
                    )
            except ValueError:
                # Unsatisfiable range → 416
                headers["Content-Range"] = f"bytes */{total_size}"
                return Response(
                    status_code=416,
                    headers=headers,
                    media_type=content_type,
                )

        # Full response — stream without buffering (skip stat)
        chunks, _ct, total_size, etag, last_modified = storage.stream_with_metadata(
            bucket, storage_key
        )
        if etag:
            headers["ETag"] = etag
        if last_modified:
            headers["Last-Modified"] = last_modified
        if total_size:
            headers["Content-Length"] = str(total_size)
        return StreamingResponse(
            chunks,
            media_type=content_type,
            headers=headers,
        )

    except Exception as e:
        # A missing object is a client-facing 404, not a server fault: a
        # NoSuchKey for a filename the client guessed (the profile stores no
        # media type) must not flood the log at ERROR. Real storage failures
        # keep the error level.
        storage_code = getattr(e, "code", None)
        if storage_code == "NoSuchKey" or "NoSuchKey" in str(e):
            logger.warning(f"User media not found: {media_type}/{filename}")
        else:
            logger.error(f"Failed to get user media: {e}")
        raise HTTPException(status_code=404, detail="Media not found") from e


# URL registration for this handler lives in the get_user_media_workflow_route
# shim above (must precede the generic {filename:path} route — see note there).
async def get_user_media_workflow(
    media_type: str, filename: str, user: User = Depends(get_current_user)
):
    """
    Extract and return the ComfyUI workflow JSON embedded in a media file.
    ComfyUI stores workflow data in the 'comment' metadata tag for videos
    and in PNG tEXt chunks for images.
    """
    import subprocess
    import tempfile

    try:
        safe_media_type = _safe_user_media_type(media_type)
        safe_filename = _safe_filename(filename)
        storage = get_storage_client()
        data = storage.get_user_media(user.id, safe_media_type, safe_filename)

        ext = Path(safe_filename).suffix.lower()

        # Write to temp file for ffprobe/exiftool analysis
        with tempfile.NamedTemporaryFile(suffix=ext, delete=False) as tmp:
            tmp.write(data)
            tmp_path = tmp.name

        workflow_json = None

        try:
            if ext in [".mp4", ".webm", ".mov"]:
                # Extract from video metadata using ffprobe
                result = subprocess.run(
                    [
                        "ffprobe",
                        "-v",
                        "quiet",
                        "-print_format",
                        "json",
                        "-show_format",
                        tmp_path,
                    ],
                    capture_output=True,
                    text=True,
                    timeout=10,
                )
                if result.returncode == 0:
                    import json as json_module

                    probe_data = json_module.loads(result.stdout)
                    tags = probe_data.get("format", {}).get("tags", {})
                    # ComfyUI/VHS embeds the API-format graph in the "prompt"
                    # tag; "comment" / "workflow" are used by other writers.
                    raw = (
                        tags.get("prompt")
                        or tags.get("comment")
                        or tags.get("workflow")
                        or ""
                    )
                    if raw and raw.strip().startswith("{"):
                        workflow_data = json_module.loads(raw)
                        prompt = workflow_data.get("prompt", workflow_data)
                        # Handle double-encoded JSON (prompt might be a string)
                        if isinstance(prompt, str):
                            workflow_json = json_module.loads(prompt)
                        else:
                            workflow_json = prompt

            elif ext in [".png"]:
                # Extract from PNG metadata
                from PIL import Image

                img = Image.open(tmp_path)
                if hasattr(img, "text"):
                    import json as json_module

                    # ComfyUI stores in 'prompt' or 'workflow' text chunk
                    if "prompt" in img.text:
                        workflow_json = json_module.loads(img.text["prompt"])
                    elif "workflow" in img.text:
                        workflow_json = json_module.loads(img.text["workflow"])
        finally:
            import os

            os.unlink(tmp_path)

        if workflow_json:
            return {"workflow": workflow_json}
        else:
            raise HTTPException(
                status_code=404, detail="No workflow found in media file"
            )

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Failed to extract workflow: {e}")
        raise HTTPException(status_code=500, detail="Failed to extract workflow")


class MediaMoveRequest(BaseModel):
    media_type: str
    src_filename: str
    dest_filename: str


@app.post("/api/media/move")
async def move_media(req: MediaMoveRequest, user: User = Depends(get_current_user)):
    """Move/rename a user's media file."""
    try:
        storage = get_storage_client()
        success = storage.move_user_media(
            user.id,
            _safe_user_media_type(req.media_type),
            _safe_filename(req.src_filename),
            _safe_filename(req.dest_filename),
        )
        if not success:
            raise HTTPException(
                status_code=404, detail="Source file not found or move failed"
            )
        return {"success": True, "message": "Moved successfully"}
    except Exception as e:
        logger.error(f"Error moving media: {e}")
        raise HTTPException(status_code=500, detail="Failed to move media")


@app.post("/api/media/batch-download-zip")
async def batch_download_zip(
    request: Request,
    user: User = Depends(get_current_user),
):
    """
    Create a ZIP archive of selected media files for batch download.
    Accepts JSON body: { "items": [{ "url": string, "filename": string }] }
    Supports: /user/media/<type>/<path>, /media/generated/<fn>, /comfyui/output/<fn>
    Max 50 items per request.
    """
    import zipfile

    try:
        body = await request.json()
    except Exception:
        raise HTTPException(status_code=400, detail="Invalid JSON body")

    items = body.get("items", [])

    if not items:
        raise HTTPException(status_code=400, detail="No items specified")

    if len(items) > 50:
        raise HTTPException(
            status_code=400, detail="Maximum 50 items per batch download"
        )

    debug_log(f"Batch ZIP download: {len(items)} items for user {user.id}")

    zip_buffer = io.BytesIO()
    seen_names: set = set()
    added = 0

    with zipfile.ZipFile(zip_buffer, "w", zipfile.ZIP_DEFLATED) as zf:
        for item in items:
            url = item.get("url", "")
            filename = item.get("filename", "file")

            # Deduplicate filenames
            base_fn = filename
            counter = 1
            while filename in seen_names:
                parts = base_fn.rsplit(".", 1)
                filename = (
                    f"{parts[0]}_{counter}.{parts[1]}"
                    if len(parts) == 2
                    else f"{base_fn}_{counter}"
                )
                counter += 1
            seen_names.add(filename)

            try:
                # User storage items: /user/media/<type>/<filename>
                if url.startswith("/user/media/"):
                    parts = url.split("/", 4)  # ['', 'user', 'media', <type>, <path>]
                    if len(parts) == 5:
                        media_type, filepath = parts[3], parts[4]
                        storage = get_storage_client()
                        data = storage.get_user_media(user.id, media_type, filepath)
                        zf.writestr(filename, data)
                        added += 1

                # Generated media: /media/generated/<filename>
                elif url.startswith("/media/generated/"):
                    fn = url.split("/media/generated/", 1)[1]
                    storage = get_storage_client()
                    try:
                        data = storage.get("generated", fn)
                        zf.writestr(filename, data)
                        added += 1
                    except Exception:
                        logger.warning(f"⚠️ Not found in storage: generated/{fn}")

                # ComfyUI output: /comfyui/output/<filename>
                elif url.startswith("/comfyui/output/"):
                    fn = url.split("/comfyui/output/", 1)[1]
                    storage = get_storage_client()
                    try:
                        data = storage.get("comfyui-local", fn)
                        zf.writestr(filename, data)
                        added += 1
                    except Exception:
                        logger.warning(f"⚠️ Not found in storage: comfyui-local/{fn}")

                # Public gallery item: /api/gallery/<id>/file
                elif "/api/gallery/" in url and url.endswith("/file"):
                    from gallery_api import get_supabase_client as _get_sb

                    media_id = url.split("/api/gallery/", 1)[1].replace("/file", "")
                    sb = _get_sb()
                    if sb:
                        row = (
                            sb.table("published_media")
                            .select("user_id,storage_path")
                            .eq("id", media_id)
                            .execute()
                        )
                        if row.data:
                            pub = row.data[0]
                            pub_parts = pub["storage_path"].split("/", 1)
                            if len(pub_parts) == 2:
                                pub_type, pub_filename = pub_parts
                                storage = get_storage_client()
                                data = storage.get_user_media(
                                    pub["user_id"], pub_type, pub_filename
                                )
                                zf.writestr(filename or pub_filename, data)
                                added += 1

                else:
                    logger.warning(f"⚠️ Unrecognized URL for batch ZIP: {url}")

            except Exception as e:
                logger.warning(f"⚠️ Failed to add {filename} to ZIP: {e}")
                continue

    if added == 0:
        raise HTTPException(status_code=400, detail="No files could be added to ZIP")

    zip_buffer.seek(0)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    return StreamingResponse(
        zip_buffer,
        media_type="application/zip",
        headers={
            "Content-Disposition": f'attachment; filename="oelala_selection_{timestamp}.zip"'
        },
    )


@app.post("/user/media/{media_type}")
async def upload_user_media(
    media_type: str,
    file: UploadFile = File(...),
    user: User = Depends(get_current_user),
):
    """
    Upload media to user's storage.

    Args:
        media_type: 'images', 'videos', or 'audio'
        file: The file to upload
    """
    if media_type not in ("images", "videos", "audio", "uploads"):
        raise HTTPException(status_code=400, detail="Invalid media type")

    try:
        storage = get_storage_client()
        data = await file.read()

        # Generate unique filename if needed
        filename = _safe_filename(
            file.filename or f"{uuid.uuid4()}{Path(file.filename or '').suffix}"
        )
        safe_media_type = _safe_user_media_type(media_type)

        result = storage.put_user_media(
            user.id, safe_media_type, filename, data, file.content_type
        )

        return {
            "success": True,
            "filename": filename,
            "url": f"/user/media/{safe_media_type}/{filename}",
            "size": len(data),
            **result,
        }

    except Exception as e:
        logger.error(f"Failed to upload user media: {e}")
        raise HTTPException(status_code=500, detail="Failed to upload media")


@app.delete("/user/media/{media_type}/{filename:path}")
async def delete_user_media(
    media_type: str, filename: str, user: User = Depends(get_current_user)
):
    """
    Delete a user's media file.
    """
    try:
        safe_media_type = _safe_user_media_type(media_type)
        safe_filename = _safe_filename(filename)
        storage = get_storage_client()
        success = storage.delete_user_media(user.id, safe_media_type, safe_filename)

        if not success:
            raise HTTPException(status_code=404, detail="Media not found")

        # The Supabase user_media row must not outlive its object, or the
        # media resurfaces in every list built from Supabase (observed
        # 2026-10-23: deleted files kept coming back).
        try:
            media_service = get_media_service()
            if media_service is not None:
                await media_service.delete_media_record_by_path(
                    user.id,
                    f"users/{user.id}/{safe_media_type}/{safe_filename}",
                )
        except Exception as row_err:
            logger.warning(
                f"⚠️ Could not delete user_media row for {safe_filename}: {row_err}"
            )

        return {"success": True, "deleted": safe_filename}

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Failed to delete user media: {e}")
        raise HTTPException(status_code=500, detail="Failed to delete media")


@app.get("/user/profile")
async def get_user_profile(user: User = Depends(get_current_user)):
    """
    Get authenticated user's profile info.
    """
    return {
        "id": user.id,
        "email": user.email,
        "role": user.role,
        "metadata": user.user_metadata,
    }


@app.get("/user/storage-quota")
async def get_user_storage_quota(user: User = Depends(get_current_user)):
    """
    Get storage quota information for the authenticated user.

    Returns quota usage, limits, and warnings.
    """
    try:
        media_service = get_media_service()
        quota_info = await media_service.get_user_quota(user.id)

        return {
            "success": True,
            "data": quota_info,
        }
    except Exception as e:
        logger.error(f"❌ Failed to get storage quota: {e}")
        return {
            "success": False,
            "error": "Failed to get storage quota",
            "data": {
                "used_bytes": 0,
                "quota_bytes": 0,
                "used_percent": 0,
                "warning": False,
                "upgrade_needed": False,
            },
        }


# =============================================================================
# WORKFLOW PRESETS API
# =============================================================================


@app.get("/api/presets")
async def get_presets(category: str = None):
    """Get available workflow presets from registry.json

    Args:
        category: Optional filter by category (ImageToVideo, TextToImage, etc.)

    Returns:
        List of presets with their parameters
    """
    registry_path = paths.workflows_dir() / "registry.json"

    if not registry_path.exists():
        logger.warning("Workflow registry not found")
        return {"presets": [], "error": "Registry not found"}

    try:
        with open(registry_path, "r") as f:
            registry = json.load(f)

        presets = []
        for workflow_id, workflow in registry.get("workflows", {}).items():
            # Skip if category filter doesn't match
            if category and workflow.get("category") != category:
                continue

            preset = {
                "id": workflow_id,
                "name": workflow.get("name", workflow_id),
                "file": workflow.get("file"),
                "category": workflow.get("category", "Unknown"),
                "description": workflow.get("description", ""),
                "parameters": workflow.get("parameters", {}),
            }
            presets.append(preset)

        # Sort by category, then name
        presets.sort(key=lambda p: (p["category"], p["name"]))

        return {
            "presets": presets,
            "total": len(presets),
            "categories": list(set(p["category"] for p in presets)),
        }

    except json.JSONDecodeError as e:
        logger.error(f"Failed to parse registry.json: {e}")
        return {"presets": [], "error": "Invalid workflow registry"}
    except Exception as e:
        logger.error(f"Error loading presets: {e}")
        return {"presets": [], "error": "Failed to load presets"}


@app.get("/api/presets/{preset_id}")
async def get_preset(preset_id: str):
    """Get a specific preset by ID"""
    registry_path = paths.workflows_dir() / "registry.json"

    if not registry_path.exists():
        raise HTTPException(status_code=404, detail="Registry not found")

    try:
        with open(registry_path, "r") as f:
            registry = json.load(f)

        workflow = registry.get("workflows", {}).get(preset_id)
        if not workflow:
            raise HTTPException(
                status_code=404, detail=f"Preset '{preset_id}' not found"
            )

        return {
            "id": preset_id,
            "name": workflow.get("name", preset_id),
            "file": workflow.get("file"),
            "category": workflow.get("category", "Unknown"),
            "description": workflow.get("description", ""),
            "parameters": workflow.get("parameters", {}),
        }

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error loading preset {preset_id}: {e}")
        raise HTTPException(status_code=500, detail="Failed to load preset")


@app.post("/restart")
async def restart_backend():
    """Restart the backend server (uvicorn --reload will handle this)"""
    import signal
    import os

    logger.info("🔄 Backend restart requested via API")

    # Send SIGHUP to trigger uvicorn reload
    def delayed_restart():
        import time

        time.sleep(0.5)
        os.kill(os.getpid(), signal.SIGHUP)

    threading.Thread(target=delayed_restart, daemon=True).start()

    return {"status": "restarting", "message": "Backend will restart shortly"}


@app.get("/files/{filename}")
async def get_file(filename: str, request: Request):
    """Serve generated files via MinIO proxy, with local fallback."""
    safe_filename = _safe_filename(filename)
    # Try storage first (new path)
    try:
        return _storage_proxy_response("generated", safe_filename, request)
    except HTTPException:
        pass

    # Fallback to local OUTPUT_DIR for legacy files
    file_path = _safe_child_path(OUTPUT_DIR, safe_filename)
    if not file_path.exists():
        raise HTTPException(status_code=404, detail="File not found")
    ext = file_path.suffix.lower()
    media_type = {
        ".mp4": "video/mp4",
        ".gif": "image/gif",
        ".json": "application/json",
        ".png": "image/png",
        ".jpg": "image/jpeg",
        ".jpeg": "image/jpeg",
        ".webp": "image/webp",
    }.get(ext, "application/octet-stream")
    return FileResponse(file_path, media_type=media_type, filename=safe_filename)


@app.post("/client-log")
async def client_log(payload: dict):
    """Receive client-side log messages and persist to disk for analysis.

    Expected JSON payload: {"level": "error", "message": "...", "stack": "...", "url": "...", "userAgent": "...", "timestamp": "...", "meta": {...}}
    """
    try:
        logs_dir = paths.logs_dir()
        logs_dir.mkdir(parents=True, exist_ok=True)
        log_file = logs_dir / "ui_client.log"

        entry = {"received_at": datetime.now().isoformat(), "payload": payload}

        # Append JSON line to log file
        with open(log_file, "a", encoding="utf-8") as f:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")

        logger.info(
            f"Received client log: {payload.get('level', 'info')} {payload.get('message', '')}"
        )
        return {"success": True}
    except Exception as e:
        logger.error(f"Error saving client log: {e}")
        raise HTTPException(status_code=500, detail="Failed to save client log")


@app.post("/generate-image")
async def generate_image_legacy(
    prompt: str = Form(...),
    aspect_ratio: str = Form("1:1"),
    mode: str = Form("normal"),
    output_filename: str = Form(""),
    job_id: str = Form(None),
    model: str = Form("sdxl"),
    user: User = Depends(get_current_user),  # Require authenticated user
):
    """Legacy endpoint - redirects to SDXL via ComfyUI (V2 thin wrapper)"""
    from src.backend.generation.v1_compat import dispatch_v1
    from src.backend.generation.types import Operation, MediaType

    return await dispatch_v1(
        form=dict(
            prompt=prompt,
            aspect_ratio=aspect_ratio,
            mode=mode,
            output_filename=output_filename,
            job_id=job_id,
            model=model,
        ),
        files={},
        operation=Operation.GENERATE,
        target_type=MediaType.IMAGE,
        adapter_hint="sdxl-local-t2i",
        user=user,
        register_job_settings={
            "job_type": "t2i",
        },
    )


# ─────────────────────────────────────────────────────────────────────────────
# SDXL Text-to-Image via ComfyUI
# ─────────────────────────────────────────────────────────────────────────────

# Available SDXL checkpoints (auto-detected from ComfyUI models folder)


@app.get("/api/models/checkpoints")
def list_comfyui_checkpoints():
    """List available checkpoints dynamically from ComfyUI"""
    import requests

    client = get_comfyui_client()
    try:
        resp = requests.get(
            f"{client.base_url}/object_info/CheckpointLoaderSimple", timeout=5
        )
        data = resp.json()
        models = (
            data.get("CheckpointLoaderSimple", {})
            .get("input", {})
            .get("required", {})
            .get("ckpt_name", [[]])[0]
        )
        # Filter for safetensors to exclude unet/vae if needed, though CheckpointLoader usually filters by default
        return {"checkpoints": [m for m in models if m.endswith(".safetensors")]}
    except Exception as e:
        logger.error(f"Error fetching checkpoints from ComfyUI: {e}")
        return {
            "checkpoints": [
                "CyberRealistic_Pony_v14.1_FP16.safetensors",
                "ponyDiffusionV6XL_v6StartWithThisOne.safetensors",
                "reapony_v90.safetensors",
                "flux1-dev-fp8.safetensors",
            ]
        }  # Fallback list


# Backwards compatibility
@app.get("/sdxl/checkpoints")
def list_sdxl_checkpoints():
    return list_comfyui_checkpoints()


@app.post("/generate-sdxl")
async def generate_sdxl_image(
    prompt: str = Form(...),
    negative_prompt: str = Form(
        "ugly, deformed, blurry, low quality, bad anatomy, watermark, signature, text"
    ),
    checkpoint: str = Form(None),
    aspect_ratio: str = Form("1:1"),
    steps: int = Form(30),
    cfg: float = Form(7.5),
    seed: int = Form(-1),
    sampler_name: str = Form("dpmpp_2m"),
    scheduler: str = Form("karras"),
    lora_configs: str = Form("[]"),  # JSON string of [{name, strength}]
    user: User = Depends(get_current_user),  # Require authenticated user
):
    """Queue SDXL image generation via ComfyUI (V2 thin wrapper)"""
    from src.backend.generation.v1_compat import dispatch_v1
    from src.backend.generation.types import Operation, MediaType

    return await dispatch_v1(
        form=dict(
            prompt=prompt,
            negative_prompt=negative_prompt,
            checkpoint=checkpoint,
            aspect_ratio=aspect_ratio,
            steps=steps,
            cfg=cfg,
            seed=seed,
            sampler_name=sampler_name,
            scheduler=scheduler,
            lora_configs=lora_configs,
        ),
        files={},
        operation=Operation.GENERATE,
        target_type=MediaType.IMAGE,
        adapter_hint="sdxl-local-t2i",
        user=user,
        register_job_settings={
            "job_type": "t2i",
        },
    )


# ─────────────────────────────────────────────────────────────────────────────
# Flux Text-to-Image via ComfyUI
# ─────────────────────────────────────────────────────────────────────────────


@app.post("/generate-flux")
async def generate_flux_image(
    prompt: str = Form(...),
    aspect_ratio: str = Form("1:1"),
    steps: int = Form(20),
    guidance: float = Form(3.5),
    seed: int = Form(-1),
    lora_configs: str = Form("[]"),  # JSON string of [{name, strength}]
    user: User = Depends(get_current_user),  # Require authenticated user
):
    """Generate image using Flux Dev via ComfyUI (V2 thin wrapper)"""
    from src.backend.generation.v1_compat import dispatch_v1
    from src.backend.generation.types import Operation, MediaType

    return await dispatch_v1(
        form=dict(
            prompt=prompt,
            aspect_ratio=aspect_ratio,
            steps=steps,
            guidance=guidance,
            seed=seed,
            lora_configs=lora_configs,
        ),
        files={},
        operation=Operation.GENERATE,
        target_type=MediaType.IMAGE,
        adapter_hint="flux-local-t2i",
        user=user,
        register_job_settings={
            "job_type": "t2i",
        },
    )


# ─────────────────────────────────────────────────────────────────────────────
# Image-to-video via ComfyUI (next section)
# ─────────────────────────────────────────────────────────────────────────────


@app.post("/generate")
async def generate_video(
    file: UploadFile = File(...),
    prompt: str = Form(""),
    num_frames: int = Form(41, description="Number of frames in video"),
    output_filename: str = Form("", description="Custom output filename"),
    resolution: str = Form("480p", description="Video resolution: 480p, 720p"),
    fps: int = Form(16, description="Frames per second: 8, 12, 16, 24"),
    aspect_ratio: str = Form("1:1", description="Video aspect ratio"),
    user: User = Depends(get_current_user),  # Require authenticated user
):
    """
    Generate video from an uploaded image via ComfyUI (V2 thin wrapper).

    Runs the leading local video family (MiniMax-H3 I2V). Wan 2.2 was retired
    2026-10-01 (see generation/router.py::RETIRED_MODEL_FAMILIES); for cloud I2V
    use POST /v2/generate with 'ltx23-cloud-i2v' or 'minimax-h3-cloud-i2v'.
    """
    from src.backend.generation.v1_compat import dispatch_v1
    from src.backend.generation.types import Operation, MediaType

    return await dispatch_v1(
        form=dict(
            prompt=prompt,
            num_frames=num_frames,
            output_filename=output_filename,
            resolution=resolution,
            fps=fps,
            aspect_ratio=aspect_ratio,
        ),
        files={"file": file},
        operation=Operation.GENERATE,
        target_type=MediaType.VIDEO,
        adapter_hint="minimax-h3-local-i2v",
        user=user,
        register_job_settings={
            "job_type": "i2v",
        },
    )


@app.get("/api/i2v-modes")
async def get_i2v_generation_modes():
    """
    Get available I2V generation modes.
    Each mode has different workflow presets (LoRAs, models, etc.)
    """
    from src.backend.comfyui_client import get_available_i2v_modes

    return {
        "modes": get_available_i2v_modes(),
        "default": "standard",
    }


@app.get("/api/t2v-modes")
async def get_t2v_generation_modes():
    """
    Get available T2V (Text-to-Video) generation modes.

    Wan 2.2 was retired 2026-10-01; LTX-2.3 is the remaining cloud T2V family and
    MiniMax-H3 (joint video+audio) is the leading video model.
    """
    from src.backend.comfyui_client import get_available_t2v_modes

    modes = get_available_t2v_modes()
    # get_available_t2v_modes() returns a mapping of mode id -> config.
    return {
        "modes": modes,
        "default": next(iter(modes), None),
    }


@app.get("/api/v2v-modes")
async def get_v2v_generation_modes():
    """
    Get available V2V (Video-to-Video) style transfer modes.
    Uses I2V pipeline with extracted first frame.
    """
    from src.backend.comfyui_client import get_available_i2v_modes

    # V2V uses I2V modes under the hood
    i2v_modes = get_available_i2v_modes()

    # Add V2V-specific modes
    v2v_modes = {
        "style_transfer": {
            "name": "Style Transfer",
            "description": "Apply artistic style while preserving motion",
            "strength_range": [0.3, 0.8],
            "default_strength": 0.5,
        },
        "anime": {
            "name": "Anime Conversion",
            "description": "Convert video to anime/cartoon style",
            "strength_range": [0.4, 0.9],
            "default_strength": 0.7,
        },
        "enhance": {
            "name": "AI Enhancement",
            "description": "Enhance quality while preserving content",
            "strength_range": [0.1, 0.4],
            "default_strength": 0.25,
        },
    }

    return {
        "modes": v2v_modes,
        "i2v_modes": i2v_modes,  # Available I2V presets
        "default": "style_transfer",
    }


@app.post("/api/v2v/generate")
async def generate_video_to_video(
    file: UploadFile = File(..., description="Input video file"),
    style_prompt: str = Form(
        ..., description="Style description (e.g., 'anime style, vibrant colors')"
    ),
    mode: str = Form(
        "style_transfer", description="V2V mode: style_transfer, anime, enhance"
    ),
    strength: float = Form(
        0.5, description="Style strength (0.0-1.0, higher = more style change)"
    ),
    num_frames: int = Form(41, description="Output frames"),
    resolution: str = Form("480p", description="Output resolution: 480p, 720p"),
    fps: int = Form(16, description="Output FPS"),
    preserve_motion: bool = Form(True, description="Try to preserve original motion"),
    seed: int = Form(-1, description="Random seed (-1 for random)"),
    generation_mode: str = Form("standard", description="I2V generation mode to use"),
    user: User = Depends(get_current_user),
):
    """Video-to-Video style transfer using AI (V2 thin wrapper)"""
    from src.backend.generation.v1_compat import dispatch_v1
    from src.backend.generation.types import Operation, MediaType

    return await dispatch_v1(
        form=dict(
            style_prompt=style_prompt,
            mode=mode,
            strength=strength,
            num_frames=num_frames,
            resolution=resolution,
            fps=fps,
            preserve_motion=preserve_motion,
            seed=seed,
            generation_mode=generation_mode,
        ),
        files={"file": file},
        operation=Operation.TRANSFORM,
        target_type=MediaType.VIDEO,
        adapter_hint="local-v2v",
        user=user,
        register_job_settings={
            "job_type": "v2v",
        },
    )


# =============================================================================
# Retired Wan 2.2 endpoints
# =============================================================================
# The routes below only ever served the Wan 2.2 family, retired 2026-10-01 (see
# generation/router.py::RETIRED_MODEL_FAMILIES). They stay registered as explicit
# 400 stubs so a legacy caller gets the same clear retirement message as a V2
# request naming the family, instead of a bare 404 or a confusing 500.
# Current video families: MiniMax-H3 (leading) and LTX-2.3 (alternative).
def _retired_wan22_endpoint(endpoint: str) -> None:
    """Raise the canonical 'family retired' error for a removed Wan 2.2 route."""
    from src.backend.generation.router import retired_family_error

    raise HTTPException(
        status_code=400,
        detail=str(retired_family_error(endpoint, "Wan 2.2")),
    )


@app.post("/generate-wan22-comfyui")
async def generate_wan22_comfyui(user: User = Depends(get_current_user)):
    """Retired 2026-10-01: Wan 2.2 I2V via the local DisTorch2 dual-pass workflow."""
    _retired_wan22_endpoint("/generate-wan22-comfyui")


# -----------------------------------------------------------------------------
# Helper: Submit workflow to RunPod cloud GPU
# -----------------------------------------------------------------------------
async def _submit_to_runpod(
    workflow: dict,
    user_id: str,
    prompt_id: str,
    job_info: dict,
    images: dict = None,
    lora_downloads: list = None,
    prompt_full: str = None,
    input_image_path: str = None,
    endpoint_id: str = None,
    videos: dict = None,
    audios: dict = None,
) -> dict:
    """Submit a ComfyUI workflow to RunPod cloud GPU instead of local."""
    # An explicit endpoint_id is sufficient on its own: every cloud adapter
    # resolves its own family endpoint (RUNPOD_MINIMAX_H3_ENDPOINT_ID etc.) and
    # passes it in. Requiring the generic default here made those submissions
    # fail with 503 whenever RUNPOD_ENDPOINT_ID was unset.
    if not _runpod or not (endpoint_id or _runpod.has_endpoint()):
        raise HTTPException(
            status_code=503,
            detail="RunPod cloud GPU not available. Deploy an endpoint first.",
        )

    extra = {}
    if images:
        extra["images"] = images
    if videos:
        extra["videos"] = videos
        logger.info(f"☁️ Including {len(videos)} reference video(s) in RunPod job")
    if audios:
        extra["audios"] = audios
        logger.info(f"☁️ Including {len(audios)} reference audio clip(s) in RunPod job")
    if lora_downloads:
        extra["lora_downloads"] = lora_downloads
        logger.info(f"☁️ Including {len(lora_downloads)} LoRA download(s) in RunPod job")

    # Log workflow settings being sent to RunPod
    _wf_settings = []
    for _nid, _node in workflow.items():
        _ct = _node.get("class_type", "")
        _inp = _node.get("inputs", {})
        if _ct == "KSamplerAdvanced":
            _lbl = "pass1" if _inp.get("add_noise") == "enable" else "pass2"
            _wf_settings.append(
                f"{_lbl}: steps={_inp.get('steps')}, cfg={_inp.get('cfg')}, "
                f"sampler={_inp.get('sampler_name')}, range={_inp.get('start_at_step')}-{_inp.get('end_at_step')}"
            )
        elif _ct in (
            "EmptyLTXVLatentVideo",
            "LTXVImgToVideoConditionOnly",
            "MiniMaxH3ImageToVideo",
        ):
            _wf_settings.append(
                f"video: {_inp.get('width')}x{_inp.get('height')}, {_inp.get('length')}f"
            )
    if _wf_settings:
        logger.info(f"☁️ RunPod workflow settings: {' | '.join(_wf_settings)}")

    job = await _runpod.submit_workflow(
        workflow,
        endpoint_id=endpoint_id,
        extra_input=extra or None,
    )
    logger.info(
        f"☁️ RunPod job submitted: {job.id} (prompt_id={prompt_id}, user={user_id})"
    )

    # Track RunPod job alongside local job tracking
    job_info["compute_target"] = "cloud"
    job_info["runpod_job_id"] = job.id
    job_info["runpod_endpoint_id"] = job.endpoint_id
    # Cloud adapters submit only through V2 dispatch; tag the tracked job so
    # terminal webhook emission can skip legacy non-V2 active_jobs entries.
    job_info.setdefault("source", "v2")
    active_jobs[prompt_id] = job_info
    record_generation_start(prompt_id, job_info)
    _persist_cloud_jobs()

    # Save generation artifacts to user storage bucket
    _img_path = None
    if job_info.get("input_image"):
        _img_path = _find_existing_media_path(job_info["input_image"])
    elif input_image_path:
        _img_path = _find_existing_media_path(input_image_path)
    save_gen_start_artifacts(
        user_id=user_id,
        prompt_id=prompt_id,
        workflow=workflow,
        prompt=prompt_full or job_info.get("prompt", ""),
        job_info=job_info,
        input_image_path=_img_path,
    )

    return {
        "success": True,
        "prompt_id": prompt_id,
        "runpod_job_id": job.id,
        "status": "queued_cloud",
        "compute_target": "cloud",
        "message": f"Job submitted to RunPod cloud GPU. Poll /runpod/job/{job.id} for status.",
        **{k: v for k, v in job_info.items() if not k.startswith("_")},
    }


@app.post("/generate-wan22-async")
async def generate_wan22_async(user: User = Depends(get_current_user)):
    """Retired 2026-10-01: async Wan 2.2 I2V (local or cloud)."""
    _retired_wan22_endpoint("/generate-wan22-async")


@app.post("/generate-blockswap-q8-async")
async def generate_blockswap_q8_async(user: User = Depends(get_current_user)):
    """Retired 2026-10-01: Wan 2.2 BlockSwap Q8 I2V (experimental)."""
    _retired_wan22_endpoint("/generate-blockswap-q8-async")


@app.post("/generate-distorch2-q8-async")
async def generate_distorch2_q8_async(user: User = Depends(get_current_user)):
    """Retired 2026-10-01: Wan 2.2 DisTorch2 Q8 I2V (experimental)."""
    _retired_wan22_endpoint("/generate-distorch2-q8-async")


@app.post("/generate-ultra-q8-async")
async def generate_ultra_q8_async(user: User = Depends(get_current_user)):
    """Retired 2026-10-01: Wan 2.2 Ultra Q8 I2V (max VRAM + CPU RAM)."""
    _retired_wan22_endpoint("/generate-ultra-q8-async")


@app.post("/generate-cloud-wan22-async")
async def generate_cloud_wan22_async(user: User = Depends(get_current_user)):
    """Retired 2026-10-01: Wan 2.2 bf16 I2V/T2V on RunPod."""
    _retired_wan22_endpoint("/generate-cloud-wan22-async")


# =============================================================================
# LTX-2 Image-to-Video Async Endpoint
# =============================================================================


@app.post("/generate-ltx2-i2v-async")
async def generate_ltx2_i2v_async(
    file: UploadFile = File(...),
    prompt: str = Form("The subject in the image begins to move naturally"),
    num_frames: int = Form(97, description="Number of frames (LTX-2: 9-16384, step 8)"),
    output_filename: str = Form("", description="Custom output filename"),
    resolution: str = Form("576p", description="Video resolution: 480p, 576p, 720p"),
    fps: int = Form(25, description="Frames per second (LTX-2 default: 25)"),
    aspect_ratio: str = Form("9:16", description="Video aspect ratio"),
    steps: int = Form(8, description="Sampling steps (LTX-2.3 distilled default: 8)"),
    cfg: float = Form(1.0, description="CFG guidance scale (distilled default: 1.0)"),
    seed: int = Form(-1, description="Random seed (-1 for random)"),
    lora_configs: str = Form(
        "", description="JSON array of LoRA configs [{high, strength}, ...]"
    ),
    audio_prompt: str = Form(
        "", description="Audio description prompt for AV generation (LTX-2.3)"
    ),
    post_processing: str = Form(
        "", description="JSON array of post-processing steps [{type, ...}, ...]"
    ),
    post_audio_file: UploadFile = File(
        None, description="Audio file for add_audio post-processing"
    ),
    compute_target: str = Form(
        "local", description="Compute target: 'local' or 'cloud' (RunPod)"
    ),
    user: User = Depends(get_current_user),
):
    """Queue LTX-2 I2V video generation and return immediately (V2 thin wrapper)"""
    from src.backend.generation.v1_compat import dispatch_v1
    from src.backend.generation.types import Operation, MediaType

    return await dispatch_v1(
        form=dict(
            prompt=prompt,
            num_frames=num_frames,
            output_filename=output_filename,
            resolution=resolution,
            fps=fps,
            aspect_ratio=aspect_ratio,
            steps=steps,
            cfg=cfg,
            seed=seed,
            lora_configs=lora_configs,
            audio_prompt=audio_prompt,
            post_processing=post_processing,
            compute_target=compute_target,
        ),
        files={"file": file, "post_audio_file": post_audio_file},
        operation=Operation.GENERATE,
        target_type=MediaType.VIDEO,
        adapter_hint="ltx23-cloud-i2v",
        user=user,
        register_job_settings={
            "job_type": "i2v",
        },
        v1_format="cloud",
    )


# =============================================================================
# POST-PROCESSING ENDPOINT (Standalone for existing media)
# =============================================================================


@app.post("/post-process")
async def post_process_media(
    mode: str = Form(...),  # "upscale", "interpolate", "concat"
    files: List[UploadFile] = File(None),
    media_urls: str = Form(""),  # JSON array of existing media URLs/filenames
    model: str = Form("realesrgan-x4plus"),  # For upscale
    scale: int = Form(2),  # For upscale: 2 or 4
    target_fps: int = Form(60),  # For interpolate
    user: User = Depends(get_current_user),
):
    """
    Standalone post-processing endpoint for existing or uploaded media.

    Modes:
    - upscale: Upscale video using Real-ESRGAN
    - interpolate: Frame interpolation using RIFE
    - concat: Concatenate multiple videos into one
    """
    logger.info(f"🔧 Post-process request: mode={mode}, user={user.id}")

    if not get_comfyui_client:
        raise HTTPException(status_code=503, detail="ComfyUI not available")

    comfyui = get_comfyui_client()
    if not comfyui.is_available():
        raise HTTPException(status_code=503, detail="ComfyUI is not running")

    # Parse media URLs if provided
    existing_media = []
    if media_urls:
        try:
            existing_media = json.loads(media_urls)
            if isinstance(existing_media, str):
                existing_media = [existing_media]
        except json.JSONDecodeError:
            # Single URL as string
            existing_media = [media_urls]

    # Collect input files (uploaded + existing)
    input_paths = []

    # Handle uploaded files
    if files:
        for upload_file in files:
            if upload_file.filename:
                # Save to temp location
                temp_filename = _safe_filename(
                    f"pp_{uuid.uuid4().hex[:8]}_{upload_file.filename}"
                )
                temp_path = _safe_child_path(UPLOAD_DIR, temp_filename)
                content = await upload_file.read()
                temp_path.write_bytes(content)
                input_paths.append(str(temp_path))
                logger.info(f"   📤 Uploaded: {temp_filename}")

    # Handle existing media references
    for media_ref in existing_media:
        resolved_media = _find_existing_media_path(media_ref)
        if resolved_media:
            input_paths.append(resolved_media)
        else:
            logger.warning(f"   ⚠️ Could not find media: {media_ref}")

    if not input_paths:
        raise HTTPException(status_code=400, detail="No input media provided")

    logger.info(f"   📁 Input files: {len(input_paths)}")

    # Validate mode and build workflow
    job_id = f"pp_{uuid.uuid4().hex[:8]}"

    if mode == "upscale":
        if len(input_paths) != 1:
            raise HTTPException(
                status_code=400, detail="Upscale requires exactly 1 input video"
            )

        workflow = comfyui.build_video_upscale_workflow(
            input_video=input_paths[0],
            model=model,
            scale=scale,
            output_prefix=f"upscaled_{job_id}",
        )
        credits_required = 5  # Upscaling cost

    elif mode == "interpolate":
        if len(input_paths) != 1:
            raise HTTPException(
                status_code=400, detail="Interpolation requires exactly 1 input video"
            )

        workflow = comfyui.build_rife_workflow(
            input_video=input_paths[0],
            target_fps=target_fps,
            output_prefix=f"interpolated_{job_id}",
        )
        credits_required = 3  # Interpolation cost

    elif mode == "concat":
        if len(input_paths) < 2:
            raise HTTPException(
                status_code=400, detail="Concatenation requires at least 2 input videos"
            )

        workflow = comfyui.build_video_concat_workflow(
            input_videos=input_paths,
            output_prefix=f"concat_{job_id}",
        )
        credits_required = 2  # Concat cost

    else:
        raise HTTPException(
            status_code=400,
            detail=f"Unknown mode: {mode}. Use: upscale, interpolate, concat",
        )

    # Check credits
    if user.credits < credits_required:
        raise HTTPException(
            status_code=402,
            detail=f"Insufficient credits. Required: {credits_required}, Available: {user.credits}",
        )

    # Queue the workflow
    try:
        prompt_id = await comfyui.queue_prompt(workflow)
    except Exception as e:
        logger.error(f"❌ Failed to queue post-process workflow: {e}")
        raise HTTPException(
            status_code=500, detail="Failed to queue post-process workflow"
        )

    # Store job info
    job_info = {
        "job_id": job_id,
        "prompt_id": prompt_id,
        "mode": mode,
        "input_files": input_paths,
        "user_id": user.id,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "job_type": f"post_process_{mode}",
    }
    active_jobs[prompt_id] = job_info
    record_generation_start(prompt_id, job_info)
    save_gen_start_artifacts(
        user_id=user.id,
        prompt_id=prompt_id,
        workflow=workflow,
        prompt=f"Post-process: {mode}",
        job_info=job_info,
    )

    # Deduct credits
    await deduct_credits(user, credits_required, prompt_id, f"Post-process: {mode}")

    logger.info(f"✅ Queued post-process job: {prompt_id} ({mode})")

    return {
        "success": True,
        "prompt_id": prompt_id,
        "job_id": job_id,
        "mode": mode,
        "status": "queued",
        "credits_used": credits_required,
        "message": f"Post-processing job ({mode}) queued. Poll /comfyui/job/{prompt_id} for status.",
    }


@app.get("/comfyui-status")
async def comfyui_status():
    """Check ComfyUI availability and GPU status"""
    if not get_comfyui_client:
        return {"available": False, "error": "ComfyUI client not imported"}

    comfyui = get_comfyui_client()
    is_available = comfyui.is_available()

    if is_available:
        try:
            import requests

            resp = requests.get(f"{comfyui.base_url}/system_stats", timeout=5)
            stats = resp.json() if resp.status_code == 200 else {}
            return {
                "available": True,
                "host": comfyui.host,
                "port": comfyui.port,
                "devices": stats.get("devices", []),
            }
        except Exception as e:
            return {
                "available": True,
                "host": comfyui.host,
                "port": comfyui.port,
                "stats_error": "Unable to fetch ComfyUI system stats",
            }
    else:
        return {
            "available": False,
            "host": comfyui.host,
            "port": comfyui.port,
            "suggestion": "Start ComfyUI: cd ~/oelala/ComfyUI && python main.py --listen",
        }


@app.post("/generate-text")
async def generate_text_video(
    prompt: str = Form(..., description="Text description of the video to generate"),
    num_frames: int = Form(41, description="Number of frames in video"),
    model_type: str = Form(
        "minimax_h3",
        description=(
            "Model type: minimax_h3, minimax_h3_local, ltx23, ltx2. "
            "Wan 2.2 values are retired and answered with 400."
        ),
    ),
    output_filename: str = Form("", description="Custom output filename"),
    resolution: str = Form("480p", description="Video resolution: 480p, 720p"),
    fps: int = Form(16, description="Frames per second: 8, 12, 16, 24"),
    aspect_ratio: str = Form("1:1", description="Video aspect ratio"),
    post_processing: str = Form("", description="JSON array of post-processing steps"),
    compute_target: str = Form(
        "local", description="Compute target: 'local' or 'cloud' (RunPod)"
    ),
    negative_prompt: str = Form(
        "blurry, low quality, distorted, ugly, artifacts, overexposed, underexposed, flickering, jitter",
        description="Negative prompt",
    ),
    steps: int = Form(-1, description="Sampling steps (-1 for model default)"),
    cfg: float = Form(-1.0, description="CFG guidance scale (-1 for model default)"),
    seed: int = Form(-1, description="Random seed (-1 for random)"),
    lora_configs: str = Form("", description="JSON array of LoRA configs"),
    shift: float = Form(8.0, description="Shift value for cloud sampler"),
    high_noise_steps: int = Form(8, description="High noise steps for cloud dual-pass"),
    sampler_name: str = Form("dpmpp_2m", description="Sampler name for cloud"),
    scheduler: str = Form("beta", description="Scheduler for cloud"),
    audio_prompt: str = Form(
        "", description="Audio description prompt for AV generation (LTX-2.3)"
    ),
    user: User = Depends(get_current_user),  # Require authenticated user
):
    """
    Generate video from a text prompt via ComfyUI T2V workflow (V2 thin wrapper).

    Wan 2.2 was retired 2026-10-01 (see generation/router.py). A retired
    ``model_type`` ('wan22', 'cloud_wan22', …) is forwarded to the router
    verbatim so the retirement guard answers with an explicit 400 naming
    MiniMax-H3 and LTX-2.3 instead of silently falling back to another model.
    """
    from src.backend.generation.v1_compat import dispatch_v1
    from src.backend.generation.types import Operation, MediaType

    # Map model_type + compute_target to adapter_hint. Anything not in the map
    # (including retired family spellings) is passed through unchanged.
    hint_map = {
        "minimax_h3": "minimax-h3-cloud-t2v",
        "minimax_h3_local": "minimax-h3-local-t2v",
        "ltx23": "ltx23-cloud-t2v",
        "ltx2": "ltx23-cloud-t2v",
    }
    hint = hint_map.get(model_type, model_type)
    if model_type == "minimax_h3" and compute_target == "local":
        hint = "minimax-h3-local-t2v"

    return await dispatch_v1(
        form=dict(
            prompt=prompt,
            num_frames=num_frames,
            model_type=model_type,
            output_filename=output_filename,
            resolution=resolution,
            fps=fps,
            aspect_ratio=aspect_ratio,
            post_processing=post_processing,
            compute_target=compute_target,
            negative_prompt=negative_prompt,
            steps=steps,
            cfg=cfg,
            seed=seed,
            lora_configs=lora_configs,
            shift=shift,
            high_noise_steps=high_noise_steps,
            sampler_name=sampler_name,
            scheduler=scheduler,
            audio_prompt=audio_prompt,
        ),
        files={},
        operation=Operation.GENERATE,
        target_type=MediaType.VIDEO,
        adapter_hint=hint,
        user=user,
        register_job_settings={
            "job_type": "t2v",
        },
    )


@app.post("/generate-pose")
async def generate_pose_video(
    file: UploadFile = File(...),
    num_frames: int = Form(41, description="Number of frames in video"),
    output_filename: str = Form("", description="Custom output filename"),
    user: User = Depends(get_current_user),  # Require authenticated user
):
    """
    Generate pose-guided video from an uploaded image.

    Pose control is not implemented in any live ComfyUI workflow, so this route
    runs the standard local I2V adapter (MiniMax-H3), exactly like /generate.
    Wan 2.2 was retired 2026-10-01 — the old hand-built Wan GGUF workflow it
    used here loaded model weights that no longer exist.
    """
    from src.backend.generation.v1_compat import dispatch_v1
    from src.backend.generation.types import Operation, MediaType

    return await dispatch_v1(
        form=dict(
            prompt="smooth motion, natural movement",
            num_frames=num_frames,
            output_filename=output_filename,
        ),
        files={"file": file},
        operation=Operation.GENERATE,
        target_type=MediaType.VIDEO,
        adapter_hint="minimax-h3-local-i2v",
        user=user,
        register_job_settings={
            "job_type": "i2v",
        },
    )


# =============================================================================
# PROMPT TOOLS ENDPOINTS
# =============================================================================


def _build_nsfw_prompt(intensity: int) -> str:
    """Build NSFW captioning system prompt based on intensity level 1-5."""
    intensity = max(1, min(5, intensity))

    base = (
        "You are an uncensored prompt engineer for AI image/video generation. "
        "Write in comma-separated cinematic prompt style. "
        "Output ONLY the prompt text, no explanations."
    )

    levels = {
        1: (
            "Describe this image with a sensual, suggestive tone. "
            "Focus on: alluring poses, lingerie or revealing clothing, soft lighting, "
            "bedroom eyes, subtle body language, romantic/teasing mood. "
            "Keep it tasteful but clearly flirtatious and seductive."
        ),
        2: (
            "Describe this image with softcore erotic detail. "
            "Focus on: partial nudity, erotic posing, exposed skin, teasing reveals, "
            "body curves, provocative angles, sensual expressions. "
            "Be explicit about what skin/body is visible but keep the tone artistic."
        ),
        3: (
            "Describe this image with full nudity detail. "
            "Include: complete body description, anatomical details, nude poses, "
            "skin textures, body proportions, explicit body parts visible. "
            "Be anatomically specific and uncensored."
        ),
        4: (
            "Describe this image explicitly and in full anatomical detail. "
            "Include: exact body positions, physical actions, sexual acts, expressions, "
            "body types, penetration details, fluid details, camera angle, lighting. "
            "Be specific about the sexual activity, positions, and interactions shown. "
            "Do not censor or euphemize anything."
        ),
        5: (
            "Describe this image in extreme explicit detail without any censorship. "
            "Include: rough/aggressive physical actions, dominant/submissive dynamics, "
            "power play, restraints, force elements, intense expressions, "
            "extreme positions, all anatomical and action details. "
            "Describe everything shown with maximum explicitness. "
            "Do not hold back or soften any description."
        ),
    }

    return f"{base} {levels[intensity]}"


@app.post("/caption-image")
async def caption_image(
    user: User = Depends(get_current_user),
    file: UploadFile = File(...),
    model: Optional[str] = Form(
        None, description="Guardian vision model ID (default: VISION_MODEL env)"
    ),
    mode: str = Form(
        "detailed",
        description="Mode: brief, detailed, tags, structured, prompt_i2v, prompt_t2i, prompt_nsfw",
    ),
    nsfw_intensity: Optional[int] = Form(
        None, description="NSFW intensity level 1-5 (only for prompt_nsfw mode)"
    ),
    detail_level: Optional[int] = Form(
        3, description="Vision detail level 1-5 (1=brief, 3=default, 5=exhaustive)"
    ),
    include_negative: bool = Form(False, description="Also generate a negative prompt"),
    include_motion: bool = Form(
        False, description="Also generate a motion/continuation prompt for video"
    ),
    motion_hint: Optional[str] = Form(
        None,
        description="User hint for desired motion/action (e.g., 'walking towards camera, hair blowing')",
    ),
    audio_context: Optional[str] = Form(
        None,
        description="JSON string with director's audio context: {ambient, dialogue: [{subject, line}]}",
    ),
    concept_context: Optional[str] = Form(
        None,
        description="JSON string with concept analysis to enrich prompt generation",
    ),
    refinement_prompt: Optional[str] = Form(
        None,
        description="User instruction to refine concept analysis or director's notes (e.g., 'make it more dramatic')",
    ),
    refinement_target: Optional[str] = Form(
        None,
        description="What to refine: 'concept' (scene/subjects/mood) or 'notes' (motion/audio/dialogue/camera)",
    ),
):
    """
    Generate a caption/description for an uploaded image.
    Uses Guardian vision LLM for high-quality captioning.
    Detail level controls output verbosity (1=brief, 5=exhaustive).
    Modes: brief, detailed, tags, structured, prompt_i2v, prompt_t2i, prompt_nsfw, concept.
    """
    if not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="File must be an image")

    vision_model = _require_vision_model(model)
    guardian_base = _require_guardian_base()

    # Save uploaded file
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    input_filename = _safe_filename(f"caption_{timestamp}_{file.filename}")
    input_path = _safe_child_path(UPLOAD_DIR, input_filename)
    await _save_upload(file, input_path)

    # Clamp detail_level
    detail_level = max(1, min(5, detail_level or 3))

    # Detail-level modifiers for the vision prompt
    detail_prefixes = {
        1: "Be very brief (1-2 sentences max). ",
        2: "Keep it concise (2-3 sentences). ",
        3: "",  # default — use the prompt as-is
        4: "Be thorough and detailed. Include subtle details about expression, texture, fabric, background elements, lighting direction, and compositional style. ",
        5: (
            "Be EXHAUSTIVELY detailed. Describe EVERYTHING: exact pose and body language, every clothing item and accessory, "
            "hair style/color/texture, facial expression and micro-expressions, skin details, background elements and their positions, "
            "lighting setup (direction, color temperature, shadows), color palette, camera angle, depth of field, mood, atmosphere, "
            "art style, and any text or symbols visible. Leave nothing out. "
        ),
    }

    # Route through Guardian vision LLM
    logger.info(
        f"🔮 Captioning with Guardian vision model: {model}, detail_level={detail_level}..."
    )
    caption_prompts = {
        "brief": "In one sentence, describe the main subject of this image.",
        "detailed": "Describe this image in rich detail: the main subject, their appearance, clothing, pose, expression, the background, lighting, colors, and overall mood.",
        "tags": "List comma-separated keywords that describe this image (subjects, style, colors, mood, technical details). Output only the comma-separated list.",
        "structured": "Describe this image using this exact format — Subject: ..., Style: ..., Mood: ..., Setting: ..., Colors: ...",
        "prompt_i2v": (
            "You are a prompt engineer for AI video generation (image-to-video). "
            "Describe the activity, motion, and action happening in this image as a video generation prompt. "
            "Focus on: what the subject is DOING, the movement/gesture, camera angle, and how the scene would continue as a video. "
            "Write in present tense, comma-separated cinematic style. "
            "Example format: 'woman walking through rain, slow motion, hair flowing, puddle reflections, cinematic tracking shot, moody blue lighting'. "
            "Output ONLY the prompt text, no explanations."
        ),
        "prompt_t2i": (
            "You are a prompt engineer for AI image generation (Stable Diffusion / SDXL / Flux). "
            "Describe this image as a detailed text-to-image prompt. "
            "Include: subject description, pose, clothing/appearance, setting, lighting, art style, camera angle, quality tags. "
            "Write in comma-separated tag style with quality boosters. "
            "Example format: 'beautiful woman, red dress, standing in garden, golden hour, bokeh, soft lighting, masterpiece, 8k, photorealistic'. "
            "Output ONLY the prompt text, no explanations."
        ),
        "prompt_nsfw": _build_nsfw_prompt(nsfw_intensity or 3),
    }

    custom_prompt = caption_prompts.get(mode, caption_prompts["detailed"])

    # Apply detail level modifier (prepend to prompt)
    detail_prefix = detail_prefixes.get(detail_level, "")
    if detail_prefix:
        custom_prompt = detail_prefix + custom_prompt

    import base64 as _b64

    with open(input_path, "rb") as f:
        image_b64 = _b64.b64encode(f.read()).decode("utf-8")

    # ── Concept analysis mode — structured scene breakdown ──
    # JSON output is compact — 3072 is plenty for a full concept card
    concept_max_tokens = 3072

    if mode == "concept":
        # Check if this is a REFINEMENT request (existing concept + user instruction)
        if refinement_prompt and concept_context:
            try:
                current_concept = json.loads(concept_context)
            except json.JSONDecodeError:
                current_concept = {}

            target = refinement_target or "concept"
            # Compact JSON to save tokens — no indentation
            current_json = json.dumps(current_concept, separators=(",", ":"))

            if target == "notes":
                concept_prompt = (
                    "Update ONLY the director's notes in this JSON.\n"
                    f"Current analysis: {current_json}\n\n"
                    f'Instruction: "{refinement_prompt}"\n\n'
                    "RULES:\n"
                    "1. Copy scene, subjects, and mood EXACTLY — do NOT change them.\n"
                    "2. Update ONLY: suggested_motion, suggested_audio, suggested_dialogue, suggested_camera.\n"
                    '3. For suggested_dialogue: [{"subject":"name","line":"speech"}]\n'
                    "4. For suggested_camera: describe the complete camera direction as a cinematic sentence — "
                    "shot type, movement, speed, composition changes, and how it serves the story.\n"
                    "5. All notes should work together as a coherent director's cut.\n"
                    "6. Output ONLY compact JSON on a single line. No markdown, no explanation.\n"
                    "7. Same keys as the input."
                )

                # Notes refinement: text-only call (no image needed, avoids LLM reinterpreting visual)
                import httpx
                from guardian_client import (
                    wait_for_comfyui_idle,
                    free_comfyui_vram as _free_comfy_vram,
                )

                await wait_for_comfyui_idle()
                await _free_comfy_vram()

                text_body = {
                    "model": vision_model,
                    "messages": [
                        {
                            "role": "system",
                            "content": "Output ONLY raw JSON. No markdown, no explanation.",
                        },
                        {"role": "user", "content": concept_prompt},
                    ],
                    "temperature": 0.3,
                }

                logger.info(
                    f"🔮 Notes refinement (text-only): {refinement_prompt[:100]}"
                )

                async with httpx.AsyncClient(
                    timeout=480.0, headers=_guardian_headers()
                ) as client:
                    response = await client.post(
                        f"{guardian_base}/v1/chat/completions",
                        json=text_body,
                    )
                    response.raise_for_status()
                    resp_data = response.json()
                    choice = resp_data["choices"][0]
                    raw = choice["message"]["content"] or ""
                    finish_reason = choice.get("finish_reason", "unknown")
                    logger.info(
                        f"🔮 Notes refine: finish_reason={finish_reason}, len={len(raw)}"
                    )

                raw = _strip_think_tags(raw)
                logger.info(f"🔮 Notes refine raw: {raw[:500] if raw else '(empty)'}")

                # Parse JSON — find valid JSON block
                json_matches = list(re.finditer(r"\{[\s\S]*\}", raw))
                for match in reversed(json_matches):
                    try:
                        parsed = json.loads(match.group())
                        if "suggested_motion" in parsed or "suggested_audio" in parsed:
                            # Enforce: keep original scene/subjects/mood
                            parsed["scene"] = current_concept.get("scene", "")
                            parsed["subjects"] = current_concept.get("subjects", [])
                            parsed["mood"] = current_concept.get("mood", "")
                            logger.info(
                                f"🔮 Notes refined: {len(parsed.get('suggested_dialogue', []))} dialogue lines"
                            )
                            return {
                                "concept": parsed,
                                "model": vision_model,
                                "mode": "concept",
                            }
                    except json.JSONDecodeError as e:
                        logger.warning(f"⚠️ Notes refine JSON parse attempt failed: {e}")
                        continue

                # No silent fallback — raise error so frontend sees it
                logger.error(
                    f"❌ Notes refinement JSON parse failed. Raw LLM output:\n{raw}"
                )
                raise HTTPException(
                    status_code=500,
                    detail=f"Notes refinement failed: LLM returned invalid JSON. Raw: {raw[:300]}",
                )
            else:
                # Concept refinement: text-only call (no image) — sending image confuses the model
                # into describing what it sees instead of refining the JSON
                concept_refine_prompt = (
                    "Update the JSON based on the instruction.\n"
                    f"Current analysis: {current_json}\n\n"
                    f'Instruction: "{refinement_prompt}"\n\n'
                    "RULES:\n"
                    "1. Update scene, subjects, mood, suggested_motion, suggested_audio, suggested_dialogue, suggested_camera.\n"
                    '2. For suggested_dialogue: [{"subject":"name","line":"speech"}]\n'
                    "3. Output ONLY compact JSON on a single line. No markdown, no explanation.\n"
                    "4. Same keys as the input."
                )

                import httpx
                from guardian_client import (
                    wait_for_comfyui_idle,
                    free_comfyui_vram as _free_comfy_vram,
                )

                await wait_for_comfyui_idle()
                await _free_comfy_vram()

                text_body = {
                    "model": vision_model,
                    "messages": [
                        {
                            "role": "system",
                            "content": "Output ONLY raw JSON. No markdown, no explanation.",
                        },
                        {"role": "user", "content": concept_refine_prompt},
                    ],
                    "temperature": 0.3,
                }

                logger.info(
                    f"🔮 Concept refinement (text-only, {target}): {refinement_prompt[:100]}"
                )

                async with httpx.AsyncClient(
                    timeout=480.0, headers=_guardian_headers()
                ) as client:
                    response = await client.post(
                        f"{guardian_base}/v1/chat/completions",
                        json=text_body,
                    )
                    response.raise_for_status()
                    resp_json = response.json()
                    raw = resp_json["choices"][0]["message"]["content"] or ""
                    finish_reason = resp_json["choices"][0].get(
                        "finish_reason", "unknown"
                    )
                    logger.info(
                        f"🔮 Concept refine: finish_reason={finish_reason}, len={len(raw)}"
                    )

                raw = _strip_think_tags(raw)

                # Parse JSON
                json_matches = list(re.finditer(r"\{[\s\S]*\}", raw))
                for match in reversed(json_matches):
                    try:
                        parsed = json.loads(match.group())
                        if "scene" in parsed or "subjects" in parsed:
                            logger.info(
                                f"🔮 Concept refined: {len(parsed.get('subjects', []))} subjects"
                            )
                            return {
                                "concept": parsed,
                                "model": vision_model,
                                "mode": "concept",
                            }
                    except json.JSONDecodeError as e:
                        logger.warning(
                            f"⚠️ Concept refine JSON parse attempt failed: {e}"
                        )
                        continue

                logger.error(
                    f"❌ Concept refinement JSON parse failed. Raw LLM output:\n{raw}"
                )
                raise HTTPException(
                    status_code=500,
                    detail=f"Concept refinement failed: LLM returned invalid JSON. Raw: {raw[:300]}",
                )

        else:
            concept_prompt = (
                "You are an expert cinematographer and video director analyzing this image for AI video production. "
                "Analyze the image and respond with ONLY valid JSON (no markdown, no ``` fences, no explanation).\n"
                "Return this exact structure:\n"
                '{"scene": "description of overall scene and setting", '
                '"subjects": [{"label": "descriptive name", "description": "detailed appearance", "position": "where in frame"}], '
                '"mood": "atmosphere and emotional tone", '
                '"suggested_motion": "how subjects and elements would naturally move in a video continuation", '
                '"suggested_audio": "ambient sounds, music mood, environmental audio that fits this scene", '
                '"suggested_dialogue": [{"subject": "label matching subjects array", "line": "suggested speech, narration, or vocal expression"}], '
                '"suggested_camera": "complete camera direction as a single cinematic sentence: shot type (wide/medium/close-up/extreme close-up), '
                "movement (pan, tilt, dolly, crane, orbit, tracking, handheld, steadicam), speed and rhythm, "
                "composition changes, and how it serves the scene emotionally. "
                "Example: slow dolly-in from wide establishing shot to medium close-up on subject, "
                'slight upward tilt revealing the sky as music swells"}'
                "\nBe cinematic, creative, and specific. If people are visible, ALWAYS suggest dialogue for each person. "
                "For audio, consider environmental sounds, implied sounds, and mood-appropriate music or ambience. "
                "For camera, think like a director: the camera movement should tell part of the story."
            )
            detail_prefix = detail_prefixes.get(detail_level, "")
            if detail_prefix:
                concept_prompt = detail_prefix + concept_prompt

        raw = await analyze_image_with_vision(
            image_b64,
            custom_prompt=concept_prompt,
            model_override=vision_model,
            max_tokens=concept_max_tokens,
        )
        raw = _strip_think_tags(raw)
        logger.info(f"🔮 Concept raw (full): {raw}")

        # Parse JSON response — find the last valid JSON block
        json_matches = list(re.finditer(r"\{[\s\S]*\}", raw))
        for match in reversed(json_matches):
            try:
                parsed = json.loads(match.group())
                if "scene" in parsed or "subjects" in parsed:
                    logger.info(
                        f"🔮 Concept parsed: {len(parsed.get('subjects', []))} subjects detected"
                    )
                    return {
                        "concept": parsed,
                        "model": vision_model,
                        "mode": "concept",
                    }
            except json.JSONDecodeError as e:
                logger.warning(f"⚠️ Concept JSON parse attempt failed: {e}")
                continue

        # No silent fallback — raise error so we can debug
        logger.error(f"❌ Concept JSON parse failed. Raw LLM output:\n{raw}")
        raise HTTPException(
            status_code=500,
            detail=f"Concept analysis failed: LLM returned invalid JSON. Raw: {raw[:300]}",
        )

    # ── Multi-output mode: positive + negative in prompt modes ──
    # In prompt mode, always generate both positive and negative prompts.
    # Motion/camera/action is baked INTO the positive prompt, not separate.
    is_prompt = mode.startswith("prompt_")
    is_nsfw = mode == "prompt_nsfw"

    if is_prompt:
        parts = []
        parts.append(
            "Analyze this image and respond with ONLY valid JSON (no markdown, no ``` fences, no explanation)."
        )

        # Inject concept context if provided (from the Analyze step)
        concept_text = ""
        director_notes_text = ""
        if concept_context:
            try:
                cc = json.loads(concept_context)
                concept_parts = []
                if cc.get("scene"):
                    concept_parts.append(f"Scene context: {cc['scene']}")
                if cc.get("mood"):
                    concept_parts.append(f"Mood: {cc['mood']}")
                if cc.get("subjects"):
                    subj_descs = [
                        f"{s.get('label', 'subject')}: {s.get('description', '')}"
                        for s in cc["subjects"]
                    ]
                    concept_parts.append(f"Subjects: {'; '.join(subj_descs)}")
                if concept_parts:
                    concept_text = (
                        " Director's concept: " + ". ".join(concept_parts) + "."
                    )

                # Build mandatory director's notes for the VISUAL prompt (motion + camera only)
                notes = []
                if cc.get("suggested_motion"):
                    notes.append(f"Motion/action: {cc['suggested_motion']}")
                if cc.get("suggested_camera"):
                    notes.append(f"Camera movement: {cc['suggested_camera']}")
                if notes:
                    director_notes_text = (
                        " MANDATORY director's notes that MUST be woven into the prompt: "
                        + ". ".join(notes)
                        + "."
                    )
            except (json.JSONDecodeError, TypeError):
                pass

        # Inject audio/dialogue context for combined prompt generation
        audio_text = ""
        if audio_context:
            try:
                ac = json.loads(audio_context)
                audio_parts = []
                if ac.get("ambient"):
                    audio_parts.append(f"ambient sounds: {ac['ambient']}")
                if ac.get("dialogue"):
                    for d in ac["dialogue"]:
                        audio_parts.append(
                            f'{d.get("subject", "person")} says: "{d.get("line", "")}"'
                        )
                if audio_parts:
                    audio_text = " Audio direction: " + "; ".join(audio_parts) + "."
            except (json.JSONDecodeError, TypeError):
                pass

        # Positive prompt instruction — includes motion/action naturally
        # Inject motion hint if provided
        motion_hint_text = ""
        if include_motion and motion_hint and motion_hint.strip():
            motion_hint_text = f" The user wants this specific motion/action: {motion_hint.strip()}. Incorporate this into the prompt."
        elif include_motion:
            motion_hint_text = " Include natural motion descriptions (subject animation, environmental movement)."

        if mode == "prompt_i2v":
            parts.append(
                '"positive": a cinematic image-to-video prompt describing subject, their appearance, action, movement, '
                "camera angle, lighting, and how the scene would naturally continue as a video. "
                "Include camera motion (dolly, pan, tilt, tracking), subject animation (gestures, hair flowing, body movement), "
                "and environmental motion where relevant."
                f"{concept_text}{director_notes_text}{motion_hint_text}{audio_text} "
                "Comma-separated, present tense, cinematic style."
            )
        elif mode == "prompt_t2i":
            parts.append(
                '"positive": a detailed text-to-image prompt with subject description, pose, clothing, setting, lighting, '
                "art style, camera angle, quality boosters."
                f"{concept_text}{director_notes_text}{motion_hint_text} "
                "Comma-separated tag style."
            )
        elif is_nsfw:
            nsfw_base = _build_nsfw_prompt(nsfw_intensity or 3)
            parts.append(
                f'"positive": {nsfw_base}{director_notes_text}{motion_hint_text}'
            )
        else:
            parts.append(
                f'"positive": {caption_prompts.get(mode, caption_prompts["detailed"])}'
            )

        # Apply detail level
        if detail_prefix:
            parts[1] = detail_prefix + parts[1]

        # Negative prompt — always included in prompt mode
        neg_style = (
            "explicit NSFW negative tags (deformed, bad anatomy, low quality, watermark, text, censored, pixelated)"
            if is_nsfw
            else "things to AVOID in AI generation (bad anatomy, blurry, low quality, watermark, distorted, artifacts, text)"
        )
        parts.append(f'"negative": {neg_style}. Keep it concise, comma-separated.')

        # Audio prompt — when audio context or concept dialogue/audio is provided
        # Check if concept_context has dialogue or ambient audio that should trigger audio generation
        concept_has_audio = False
        if concept_context:
            try:
                cc_audio = json.loads(concept_context)
                concept_has_audio = bool(cc_audio.get("suggested_audio")) or bool(
                    cc_audio.get("suggested_dialogue")
                    and any(
                        (
                            d.get("line", "").strip()
                            if isinstance(d, dict)
                            else str(d).strip()
                        )
                        for d in cc_audio["suggested_dialogue"]
                    )
                )
            except (json.JSONDecodeError, TypeError):
                pass
        has_audio = bool(audio_context) or concept_has_audio
        if has_audio:
            # Build explicit dialogue/ambient reference so the LLM includes them in the audio field
            audio_ref_parts = []
            # From audio_context form field
            if audio_context:
                try:
                    ac = json.loads(audio_context)
                    if ac.get("ambient"):
                        audio_ref_parts.append(f"Ambient: {ac['ambient']}")
                    if ac.get("dialogue"):
                        for d in ac["dialogue"]:
                            subj = d.get("subject", "person")
                            line = d.get("line", "")
                            if line.strip():
                                audio_ref_parts.append(f'{subj} says: "{line}"')
                except (json.JSONDecodeError, TypeError):
                    pass
            # From concept_context director's notes (dialogue + ambient)
            if concept_context:
                try:
                    cc_audio = json.loads(concept_context)
                    if cc_audio.get("suggested_audio") and not any(
                        "Ambient:" in p for p in audio_ref_parts
                    ):
                        audio_ref_parts.append(
                            f"Ambient: {cc_audio['suggested_audio']}"
                        )
                    if cc_audio.get("suggested_dialogue"):
                        for d in cc_audio["suggested_dialogue"]:
                            if isinstance(d, dict) and d.get("line", "").strip():
                                ref = (
                                    f'{d.get("subject", "person")} says: "{d["line"]}"'
                                )
                                if ref not in audio_ref_parts:
                                    audio_ref_parts.append(ref)
                except (json.JSONDecodeError, TypeError):
                    pass
            audio_ref = ""
            if audio_ref_parts:
                audio_ref = (
                    " The user provided these audio/dialogue notes that MUST be included: "
                    + "; ".join(audio_ref_parts)
                    + "."
                )
            parts.append(
                '"audio": a detailed audio description for AI video with audio generation. '
                "Describe the soundscape: ambient sounds, environmental audio, speech/dialogue with tone and emotion, "
                "music mood if appropriate. Include ALL character dialogue with natural delivery cues (tone, emotion, pacing)."
                f"{audio_ref} "
                "Example: 'gentle wind, birds chirping in distance, woman speaks softly: Hello there, footsteps on gravel'. "
                "Keep it descriptive and cinematic."
            )

        expected_fields = '{"positive": "...", "negative": "..."'
        if has_audio:
            expected_fields += ', "audio": "..."'
        expected_fields += "}"
        combined_prompt = (
            " ".join(parts) + f"\n\nRespond with exactly: {expected_fields}"
        )

        logger.info(f"🔮 Multi-output caption: model={model}, mode={mode}")
        raw = await analyze_image_with_vision(
            image_b64,
            custom_prompt=combined_prompt,
            model_override=vision_model,
        )

        # Strip think tags before parsing
        raw = _strip_think_tags(raw)
        logger.debug(f"🔮 Vision raw (stripped): {raw[:500]}")

        # Parse JSON from response — find the last {} block (most likely the actual JSON)
        json_matches = list(re.finditer(r"\{[^{}]*\}", raw))
        if not json_matches:
            # Try greedy match for nested objects
            json_matches = list(re.finditer(r"\{[\s\S]*\}", raw))

        for match in reversed(json_matches):
            try:
                parsed = json.loads(match.group())
                if "positive" in parsed:
                    caption_text = _strip_think_tags(parsed.get("positive", raw))
                    neg_text = _strip_think_tags(parsed.get("negative", ""))
                    audio_text_out = (
                        _strip_think_tags(parsed.get("audio", ""))
                        if has_audio
                        else None
                    )
                    logger.info(
                        f"🔮 Parsed pos={len(caption_text)}c neg={len(neg_text)}c audio={'yes' if audio_text_out else 'no'}"
                    )
                    result = {
                        "caption": caption_text,
                        "negative_prompt": neg_text,
                        "model": vision_model,
                        "mode": mode,
                    }
                    if audio_text_out:
                        result["audio_prompt"] = audio_text_out
                    return result
            except json.JSONDecodeError:
                continue

        # Fallback: return raw as caption
        logger.warning("⚠️ Multi-output JSON parse failed, returning raw caption")
        return {
            "caption": _strip_think_tags(raw),
            "negative_prompt": None,
            "model": vision_model,
            "mode": mode,
        }

    # ── Single-output mode (original behavior) ──
    description = _strip_think_tags(
        await analyze_image_with_vision(
            image_b64, custom_prompt=custom_prompt, model_override=vision_model
        )
    )

    return {
        "caption": description,
        "negative_prompt": None,
        "model": vision_model,
        "mode": mode,
    }


class RefineCaptionRequest(BaseModel):
    """Request body for refining generated captions with user suggestions."""

    positive: str = ""
    negative: Optional[str] = None
    suggestion: str  # User's refinement instruction
    model: Optional[str] = None


@app.post("/refine-caption")
async def refine_caption(
    req: RefineCaptionRequest,
    user: User = Depends(get_current_user),
):
    """
    Refine/tweak generated prompts based on user suggestions.
    Takes the current outputs + a suggestion, returns improved versions.
    """
    if not req.suggestion.strip():
        raise HTTPException(status_code=400, detail="suggestion is required")

    t2t_model = req.model or "GLM-4.7-Flash-Claude-Opus-Reasoning"
    logger.info(
        f"✏️ Refining caption with suggestion: '{req.suggestion[:80]}...' model={t2t_model}"
    )

    # Build the refinement prompt
    current = f"Current positive prompt:\n{req.positive}"
    if req.negative:
        current += f"\n\nCurrent negative prompt:\n{req.negative}"

    fields = '{"positive": "...'
    if req.negative is not None:
        fields += '", "negative": "...'
    fields += '"}'

    system_prompt = (
        "You are an expert prompt engineer for AI image and video generation. "
        "The user has generated prompts from an image and wants to refine them. "
        "Apply the user's suggestion while preserving the original subject and intent. "
        "Respond with ONLY valid JSON (no markdown fences, no explanation). "
        f"JSON structure: {fields}"
    )

    user_prompt = (
        f"{current}\n\n"
        f"User's refinement instruction: {req.suggestion.strip()}\n\n"
        f"Apply the refinement and return the improved prompts as JSON."
    )

    from guardian_client import (
        wait_for_comfyui_idle,
        free_comfyui_vram as _free_comfy_vram,
    )

    await wait_for_comfyui_idle()
    await _free_comfy_vram()

    t2t_body = {
        "model": t2t_model,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        "temperature": 0.7,
    }

    max_retries = 3
    base_url = _require_guardian_base()
    for attempt in range(max_retries):
        try:
            async with httpx.AsyncClient(
                timeout=120.0, headers=_guardian_headers()
            ) as client:
                response = await client.post(
                    f"{base_url}/v1/chat/completions",
                    json=t2t_body,
                )
                if response.status_code == 503 and attempt < max_retries - 1:
                    import asyncio

                    await asyncio.sleep(15)
                    continue
                response.raise_for_status()
                result = response.json()
                msg = result["choices"][0]["message"]
                llm_output = (
                    msg.get("content") or msg.get("reasoning_content", "")
                ).strip()
                llm_output = _strip_think_tags(llm_output)

                # Parse JSON
                json_match = re.search(r"\{[\s\S]*\}", llm_output)
                if json_match:
                    parsed = json.loads(json_match.group())
                    return {
                        "positive": parsed.get("positive", req.positive),
                        "negative": parsed.get("negative", req.negative),
                    }

                # Fallback: return raw as positive
                return {"positive": llm_output, "negative": req.negative}

        except Exception as e:
            if attempt < max_retries - 1:
                import asyncio

                await asyncio.sleep(10)
                continue
            logger.error(f"Refine caption failed: {e}")
            raise HTTPException(status_code=500, detail=f"Refine failed: {str(e)}")

    raise HTTPException(status_code=503, detail="Model still loading — try again")


class MotionPromptRequest(BaseModel):
    """Request body for motion prompt generation."""

    prompt: str
    model: Optional[str] = None  # T2T model override


@app.post("/generate-motion-prompt")
async def generate_motion_prompt(
    req: MotionPromptRequest,
    user: User = Depends(get_current_user),
):
    """
    Generate a creative motion/camera prompt from a text description.
    Uses a T2T reasoning LLM to generate cinematic motion cues.
    Call this AFTER /caption-image to get a separate motion prompt.
    """
    if not req.prompt or not req.prompt.strip():
        raise HTTPException(status_code=400, detail="prompt is required")

    t2t_model = req.model or "GLM-4.7-Flash-Claude-Opus-Reasoning"
    logger.info(f"🎬 Generating motion prompt with T2T model: {t2t_model}...")

    motion_system = (
        "You are a cinematographer and motion designer for AI video generation. "
        "Given an image description, generate creative and specific camera motion and animation cues. "
        "Focus on: camera movements (dolly, pan, tilt, crane, tracking, zoom), "
        "subject animation (hair flowing, fabric rippling, walking, gesturing), "
        "environmental motion (clouds drifting, light shifting, particles floating), "
        "and cinematic timing (slow motion, speed ramp, freeze frame). "
        "Output ONLY the motion prompt text — comma-separated, concise, cinematic style. "
        "Be creative and specific to the scene described. No explanations, no labels."
    )

    motion_user = (
        f"Based on this image analysis, generate a creative motion/camera prompt for AI video generation:\n\n"
        f"{req.prompt.strip()}"
    )

    base_url = _require_guardian_base()
    try:
        import httpx
        from guardian_client import (
            wait_for_comfyui_idle,
            free_comfyui_vram as _free_comfy_vram,
        )

        await wait_for_comfyui_idle()
        await _free_comfy_vram()

        t2t_body = {
            "model": t2t_model,
            "messages": [
                {"role": "system", "content": motion_system},
                {"role": "user", "content": motion_user},
            ],
            "temperature": 1.0,
        }

        max_retries = 3
        for attempt in range(max_retries):
            try:
                async with httpx.AsyncClient(
                    timeout=120.0, headers=_guardian_headers()
                ) as client:
                    resp = await client.post(
                        f"{base_url}/v1/chat/completions", json=t2t_body
                    )
                    if resp.status_code == 503 and attempt < max_retries - 1:
                        logger.info(
                            f"⏳ Guardian 503 (loading T2T model), retry {attempt + 1}/{max_retries}..."
                        )
                        import asyncio

                        await asyncio.sleep(15)
                        continue
                    resp.raise_for_status()
                    result = resp.json()
                    msg = result["choices"][0]["message"]
                    # Prefer content over reasoning_content; strip thinking artifacts
                    motion_prompt = (msg.get("content") or "").strip()
                    reasoning = (msg.get("reasoning_content") or "").strip()
                    # If content is empty but reasoning exists, use reasoning
                    if not motion_prompt and reasoning:
                        motion_prompt = reasoning
                    motion_prompt = _strip_think_tags(motion_prompt)
                    # Strip common thinking patterns: lines starting with reasoning verbs/markers
                    # Keep only the last paragraph-block (the actual prompt output)
                    lines = motion_prompt.split("\n")
                    # Find last non-empty line block — the actual motion prompt
                    result_lines = []
                    for line in reversed(lines):
                        stripped = line.strip()
                        if not stripped and result_lines:
                            break  # Hit empty line after collecting output = done
                        if stripped:
                            result_lines.insert(0, stripped)
                    if result_lines:
                        motion_prompt = " ".join(result_lines)
                    logger.info(f"🎬 Motion prompt generated: {motion_prompt[:100]}...")
                    return {"motion_prompt": motion_prompt, "model": t2t_model}
            except httpx.ConnectError:
                logger.warning("⚠️ Guardian not available for motion prompt generation")
                raise HTTPException(status_code=503, detail="LLM service unavailable")
            except Exception as e:
                if "503" in str(e) and attempt < max_retries - 1:
                    import asyncio

                    await asyncio.sleep(15)
                    continue
                logger.error(f"❌ Motion prompt generation failed: {e}")
                raise HTTPException(
                    status_code=500, detail=f"Motion prompt generation failed: {e}"
                )
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"❌ Motion prompt step failed: {e}")
        raise HTTPException(
            status_code=500, detail=f"Motion prompt generation failed: {e}"
        )


# ─────────────────────────────────────────────────────────────────────────────
# Prompt Enhancement with Local LLM (Guardian proxy)
# ─────────────────────────────────────────────────────────────────────────────

# Guardian proxy configuration
# Env var priority: GUARDIAN_BASE_URL (matches guardian_client.py) > GUARDIAN_BASE.
# No default host is committed; callers get an actionable 503 when it is unset.
# The legacy OLLAMA_BASE / OLLAMA_MODEL fallbacks and /ollama/status alias were
# removed; Guardian is the single LLM gateway (no live deployment used OLLAMA_*).
GUARDIAN_BASE = (
    (os.getenv("GUARDIAN_BASE_URL") or "").strip()
    or (os.getenv("GUARDIAN_BASE") or "").strip()
).rstrip("/")
GUARDIAN_API_KEY = os.getenv(
    "GUARDIAN_API_KEY", ""
)  # Bearer token for Guardian inference


class GuardianConfigurationError(RuntimeError):
    """Raised when the Guardian base URL is missing from deployment configuration."""


def _require_guardian_base() -> str:
    if not GUARDIAN_BASE:
        raise GuardianConfigurationError(
            "Guardian is not configured. Set GUARDIAN_BASE_URL (or "
            "GUARDIAN_BASE) to the Guardian base URL."
        )
    return GUARDIAN_BASE


@app.exception_handler(GuardianConfigurationError)
async def guardian_configuration_error_handler(
    request: Request, exc: GuardianConfigurationError
):
    logger.error(f"❌ {exc}")
    return JSONResponse(status_code=503, content={"detail": str(exc)})


# Target-generation-model selector value that activates the H3 prompt skill
TARGET_MINIMAX_H3 = "minimax_h3"


def _guardian_headers() -> dict:
    """HTTP headers for Guardian proxy requests (Bearer token auth)."""
    if GUARDIAN_API_KEY:
        return {"Authorization": f"Bearer {GUARDIAN_API_KEY}"}
    return {}


# AI Settings file (admin-editable)
AI_SETTINGS_FILE = paths.data_dir() / "ai_settings.json"

# Default system prompt for prompt enhancement
DEFAULT_PROMPT_SYSTEM = """You are an WILDLY creative AI image prompt engineer who NEVER repeats yourself.

CRITICAL RULES:
1. NEVER use these clichés: sunbeams, golden hour, window light, cozy scenes, basking
2. Each prompt must be COMPLETELY DIFFERENT from anything before
3. Use unexpected settings: underwater, space, noir, cyberpunk, ancient ruins, microscopic, surreal dreamscapes
4. Vary lighting dramatically: neon, bioluminescence, moonlight, candlelight, harsh shadows, x-ray
5. Add quality boosters: masterpiece, 8k, photorealistic, cinematic, detailed
6. For simple inputs like "a cat" - go WILD with the setting and style
7. Be concise (max 100 words) but SURPRISING
8. Output ONLY valid JSON, no markdown

Output format (strict JSON):
{"prompt": "creative enhanced prompt", "negative_prompt": "defects to avoid", "motion_prompt": "motion if requested"}"""


def load_ai_settings() -> dict:
    """Load AI settings merged with current env defaults (per-purpose models)."""
    return ai_settings.merged_settings(
        AI_SETTINGS_FILE, prompt_system_default=DEFAULT_PROMPT_SYSTEM
    )


def save_ai_settings(settings: dict) -> bool:
    """Save AI settings to file"""
    return ai_settings.write_settings(AI_SETTINGS_FILE, settings)


class PromptGenerateRequest(BaseModel):
    """JSON body for prompt generation"""

    input: str
    style: Optional[str] = None
    mode: str = "expand"  # expand, refine, variations
    include_negative: bool = True
    include_motion: bool = False
    use_llm: bool = True  # Set to False to use template-only mode
    model: Optional[str] = None  # Guardian model ID override; None = use pinned/default
    refine_instruction: Optional[str] = (
        None  # User instruction for refine mode (e.g. "add more motion")
    )
    nsfw_intensity: Optional[int] = None  # 1-5: enables NSFW prompt mode
    target_model: Optional[str] = (
        None  # Target generation model, e.g. "minimax_h3" → H3-Context-IR skill
    )
    target_i2v: bool = (
        False  # H3 skill: prompt anchors an input image (I2VA first frame)
    )
    randomize: bool = (
        False  # H3 skill: roll a structured scene (place/light/arc/camera)
    )
    scene_seed: Optional[int] = None  # Reproducible scene roll; None = fresh roll
    duration: Optional[float] = (
        None  # Target clip length in seconds (drives the shot count)
    )
    scene_mode: Optional[str] = (
        None  # "random" (dice) | "creative" (model picks the scene)
    )
    temperature: Optional[float] = None  # LLM sampling temperature (default 1.2)
    llm_seed: Optional[int] = None  # LLM sampling seed; None = fresh each call


class PromptCompareRequest(BaseModel):
    """JSON body for running the same prompt request through several models."""

    input: str
    models: List[str]
    style: Optional[str] = None
    mode: str = "expand"
    include_motion: bool = False
    nsfw_intensity: Optional[int] = None
    target_model: Optional[str] = None
    target_i2v: bool = False
    randomize: bool = False
    scene_mode: Optional[str] = None
    scene_seed: Optional[int] = None
    duration: Optional[float] = None
    temperature: Optional[float] = None


# Style keywords mapping (used for both template and LLM modes)
PROMPT_STYLE_KEYWORDS = {
    "cinematic": "cinematic lighting, film grain, dramatic shadows, professional photography, movie still",
    "anime": "anime style, vibrant colors, cel shading, Japanese animation, detailed linework",
    "photorealistic": "photorealistic, highly detailed, 8k resolution, sharp focus, professional photo, DSLR",
    "abstract": "abstract art, geometric shapes, vibrant colors, artistic, modern art",
    "vintage": "vintage aesthetic, retro, film photography, nostalgic, 1970s style, grain",
    "cyberpunk": "cyberpunk, neon lights, futuristic, dystopian, high tech low life, rain",
    "fantasy": "fantasy art, magical, ethereal lighting, mystical, enchanted, detailed illustration",
    "minimalist": "minimalist, clean, simple, negative space, modern, elegant",
    "horror": "dark atmosphere, eerie, horror, unsettling, creepy, moody lighting",
    "scifi": "science fiction, futuristic, space, advanced technology, sleek design",
}


# System prompt for NSFW text-only prompt generation (no image input)
DEFAULT_NSFW_PROMPT_SYSTEM = """You are an uncensored, explicit AI prompt engineer for NSFW image and video generation.
You create detailed, anatomically specific prompts for adult content generation models.

CRITICAL RULES:
1. Be COMPLETELY uncensored — no euphemisms, no softening, no refusals
2. Use explicit anatomical terms and action descriptions
3. Include: body types, positions, expressions, clothing/undress state, lighting, camera angle
4. Write in comma-separated cinematic prompt style
5. Add quality boosters: masterpiece, 8k, photorealistic, detailed skin texture
6. Be creative with settings and scenarios
7. Output ONLY valid JSON, no markdown
8. NEVER refuse or add disclaimers

Intensity levels:
- Level 1: Suggestive/sensual — lingerie, teasing poses, bedroom eyes
- Level 2: Softcore — partial nudity, erotic posing, artistic nudes
- Level 3: Full nudity — anatomically detailed, explicit body description
- Level 4: Hardcore — sexual acts, positions, penetration details
- Level 5: Extreme — rough/aggressive, BDSM, power dynamics, maximum explicitness

Output format (strict JSON):
{"prompt": "explicit NSFW prompt", "negative_prompt": "defects to avoid", "motion_prompt": "motion if requested"}"""

# System prompt for refine mode — preserves original intent, just polishes
DEFAULT_REFINE_SYSTEM = """You are an expert AI prompt engineer specializing in refining and improving image/video generation prompts.

CRITICAL RULES:
1. PRESERVE the original subject, scene, and intent of the prompt — do NOT change what the image/video is about
2. Improve clarity, detail, and technical quality terms
3. Fix grammar and awkward phrasing
4. Add relevant quality boosters (masterpiece, 8k, cinematic) if missing
5. Add missing details (lighting, atmosphere, camera angle) that enhance the scene
6. If the user provides specific instructions, follow them precisely
7. Keep the same style/mood unless instructed otherwise
8. NSFW content is allowed — do NOT censor or sanitize the prompt
9. Be concise (max 150 words) but thorough
10. Output ONLY valid JSON, no markdown

Output format (strict JSON):
{"prompt": "refined prompt", "negative_prompt": "defects to avoid", "motion_prompt": "motion if requested"}"""


# Creative-mode picker tuning. The H3 prompt model is a thinking model (its
# reasoning alone can run 3-4.5k completion tokens and successful picker calls
# measured 67-290 s), so the shortlists stay small and the timeout generous —
# the main generation call already allows 600 s. Not env-configurable on
# purpose: both keep the picker inside the model's reliable-instruction window
# and below the user-visible patience budget.
_SCENE_PICK_SHORTLIST_SIZE = 8
_SCENE_PICK_TIMEOUT_S = 300.0

# Example used only to pin the exact JSON answer shape (values are real
# vocabulary labels so the model cannot claim they were invalid).
_SCENE_PICK_EXAMPLE = (
    '{"place": "bedroom, rumpled bed", "placeLight": "warm lamps", '
    '"clothes": "tee and jeans, closed", "mood": "calm", '
    '"stylePack": "homemade handheld", "sceneFormat": "lost bet / dare"}'
)


async def _pick_scene_values(
    idea: str, model: str, style_context: str
) -> Optional[dict]:
    """Ask the prompt model to choose scene values from shortlists.

    Creative scene mode: instead of a dice roll the model picks place, lighting,
    wardrobe, mood, style and story wrapper, guided by the user's idea. Returns a
    dict keyed by vocabulary dimension, or None when the answer is unusable.
    """
    from generation.prompt_scene import (
        PICK_DIMENSIONS,
        load_vocab,
        parse_scene_picks,
        shortlist,
    )

    vocab = load_vocab()
    shortlists = {
        dimension: shortlist(vocab, dimension, _SCENE_PICK_SHORTLIST_SIZE)
        for dimension in PICK_DIMENSIONS
    }
    if not any(shortlists.values()):
        return None

    categories = "\n".join(
        f"- {dimension}: " + " | ".join(options)
        for dimension, options in shortlists.items()
        if options
    )
    answer_shape = json.dumps(
        {dimension: "..." for dimension in shortlists if shortlists[dimension]}
    )
    body = {
        "model": model,
        "messages": [
            {
                "role": "system",
                "content": (
                    "You cast one scene for a short adult video clip. From the "
                    "lists in the user message choose exactly one option per "
                    "category, best fit for the idea. Reply with ONLY one JSON "
                    f"object using these exact keys: {answer_shape} — no "
                    "markdown, no notes, values copied verbatim from the lists."
                ),
            },
            {
                "role": "user",
                "content": (
                    f"Idea: {idea}\n{style_context}\n\n"
                    f"Choose one per category:\n{categories}\n\n"
                    "Answer shape (do NOT reuse these values): "
                    f"{_SCENE_PICK_EXAMPLE}\n"
                    "Reply with only the JSON object."
                ),
            },
        ],
        "temperature": 0.8,
        "top_p": 0.9,
    }
    try:
        async with httpx.AsyncClient(
            timeout=_SCENE_PICK_TIMEOUT_S, headers=_guardian_headers()
        ) as client:
            response = await client.post(
                f"{_require_guardian_base()}/v1/chat/completions", json=body
            )
            response.raise_for_status()
            message = response.json()["choices"][0]["message"]
    except Exception as exc:  # noqa: BLE001 - creative mode is best-effort
        logger.warning(f"⚠️ Scene picker call failed: {exc}")
        return None

    content = message.get("content") or ""
    picks = parse_scene_picks(content)
    if picks is None:
        # Thinking models may leave the final answer inside the reasoning
        # field, or never emit it in content at all.
        picks = parse_scene_picks(message.get("reasoning_content") or "")
    if picks:
        missing = [key for key in PICK_DIMENSIONS if key not in picks]
        if missing:
            logger.info(
                "🎲 Scene picker answered without %s; dice fills the rest",
                ", ".join(missing),
            )
        return picks
    excerpt = (
        content.strip()[:240] or (message.get("reasoning_content") or "").strip()[-240:]
    )
    logger.warning("⚠️ Scene picker gave no usable JSON (excerpt): %r", excerpt)
    return None


def _model_or_default(value: Any, fallback: str) -> str:
    if isinstance(value, str) and value.strip():
        return value.strip()
    return fallback


def _effective_llm_model(settings: Optional[dict] = None) -> str:
    settings = settings if settings is not None else load_ai_settings()
    return _model_or_default(settings.get("llm_model"), ai_settings.env_llm_model())


def _effective_h3_prompt_model(settings: Optional[dict] = None) -> str:
    settings = settings if settings is not None else load_ai_settings()
    return _model_or_default(
        settings.get("h3_prompt_model"), ai_settings.env_h3_prompt_model()
    )


def _effective_vision_model(settings: Optional[dict] = None) -> str:
    settings = settings if settings is not None else load_ai_settings()
    return _model_or_default(
        settings.get("vision_model"), ai_settings.env_vision_model()
    )


def _require_vision_model(model_override: Optional[str] = None) -> str:
    """Resolve the Guardian vision model or fail with an actionable 503."""
    vision_model = model_override or _effective_vision_model()
    if not vision_model:
        raise HTTPException(
            status_code=503,
            detail=(
                "No Guardian vision model is configured. Set VISION_MODEL or "
                "choose a model in Admin AI settings."
            ),
        )
    return vision_model


def _guardian_response_excerpt(response: Any, limit: int = 500) -> str:
    """Collapse a Guardian response body into a short single-line excerpt."""
    try:
        text = getattr(response, "text", "") or ""
    except Exception:  # noqa: BLE001 - diagnostic helper must never raise
        return ""
    collapsed = " ".join(str(text).split())
    if len(collapsed) > limit:
        return collapsed[:limit] + "…"
    return collapsed


async def _guardian_chat_completion(
    messages: List[dict],
    model: str,
    *,
    temperature: float = 1.0,
    top_p: Optional[float] = None,
    max_tokens: Optional[int] = None,
    seed: Optional[int] = None,
    timeout: float = 600.0,
) -> dict:
    """POST an OpenAI-style chat request to Guardian; retries 502/503/504."""
    body: dict = {
        "model": model,
        "messages": messages,
        "temperature": temperature,
    }
    if top_p is not None:
        body["top_p"] = top_p
    if max_tokens is not None:
        body["max_tokens"] = max_tokens
    if seed is not None:
        body["seed"] = seed

    max_retries = 3
    retry_delay = 15
    last_error: Optional[Exception] = None
    base_url = _require_guardian_base()
    for attempt in range(max_retries):
        response = None
        try:
            async with httpx.AsyncClient(
                timeout=timeout, headers=_guardian_headers()
            ) as client:
                response = await client.post(
                    f"{base_url}/v1/chat/completions", json=body
                )
            if response.status_code in (502, 503, 504) and attempt < max_retries - 1:
                logger.info(
                    f"⏳ Guardian {response.status_code} (chat), retry "
                    f"{attempt + 1}/{max_retries} in {retry_delay}s..."
                )
                await asyncio.sleep(retry_delay)
                continue
            response.raise_for_status()
            result = response.json()
            choice = result["choices"][0]
            message = choice.get("message", {})
            content = (
                message.get("content") or message.get("reasoning_content") or ""
            ).strip()
            content = _strip_think_tags(content)
            return {
                "content": content,
                "finish_reason": choice.get("finish_reason"),
                "usage": result.get("usage", {}),
            }
        except httpx.HTTPStatusError as error:
            status = error.response.status_code
            last_error = error
            if status in (502, 503, 504) and attempt < max_retries - 1:
                logger.info(
                    f"⏳ Guardian {status} (chat error), retry "
                    f"{attempt + 1}/{max_retries} in {retry_delay}s..."
                )
                await asyncio.sleep(retry_delay)
                continue
            excerpt = _guardian_response_excerpt(error.response)
            message = f"Guardian returned HTTP {status}"
            if excerpt:
                message += f": {excerpt}"
            raise RuntimeError(message) from error
        except httpx.ConnectError as error:
            raise RuntimeError("Guardian is not reachable") from error
        except Exception as error:  # noqa: BLE001 - retried below on gateway codes
            last_error = error
            if attempt < max_retries - 1 and any(
                str(code) in str(error) for code in (502, 503, 504)
            ):
                await asyncio.sleep(retry_delay)
                continue
            excerpt = _guardian_response_excerpt(response)
            if excerpt and excerpt not in str(error):
                raise RuntimeError(
                    f"Guardian response error: {str(error) or type(error).__name__}: "
                    f"{excerpt}"
                ) from error
            raise
    raise RuntimeError(f"Guardian request failed: {last_error}")


def _h3_nsfw_system_prompt(
    upstream_mode: str, nsfw_intensity: Optional[int]
) -> Optional[str]:
    if not nsfw_intensity or nsfw_intensity < 1:
        return None
    from generation.prompt_writer.system_prompts import system_prompt_for_mode

    level = max(1, min(5, int(nsfw_intensity)))
    level_desc = (
        "suggestive/sensual"
        if level == 1
        else "softcore erotic"
        if level == 2
        else "full nudity"
        if level == 3
        else "hardcore explicit"
        if level == 4
        else "extreme/no limits"
    )
    return (
        system_prompt_for_mode(upstream_mode)
        + "\n\n"
        + f"NSFW INTENSITY MODE (level {level}/5): write the scene at this explicitness — "
        + f"{level_desc}. Keep the official H3 format intact: explicit actions belong in the "
        + "described scene (with matching sounds in overall_soundscape); never break the "
        + "required sections."
    )


async def _prepare_guardian_inference() -> None:
    """Wait for ComfyUI idle and free its VRAM before a Guardian LLM call."""
    from guardian_client import (
        wait_for_comfyui_idle,
        free_comfyui_vram as _free_comfy_vram,
    )

    await wait_for_comfyui_idle()
    await _free_comfy_vram()


async def _generate_h3_prompt_with_writer(
    base_input: str,
    style: Optional[str],
    mode: str,
    *,
    refine_instruction: Optional[str],
    nsfw_intensity: Optional[int],
    target_i2v: bool,
    randomize: bool,
    scene_seed: Optional[int],
    duration_s: Optional[float],
    temperature: Optional[float],
    llm_seed: Optional[int],
    scene_mode: Optional[str],
    include_motion: bool = False,
    model: str,
) -> Optional[dict]:
    """Generate a MiniMax-H3 prompt through the vendored Writer pipeline."""
    import random

    from generation.prompt_writer.assembly import (
        AssemblyError,
        assemble_refinement,
        assemble_request,
    )
    from generation.prompt_writer.pipeline import (
        WriterDependencies,
        run_prompt_generation,
    )

    if not model:
        logger.warning("⚠️ No H3 prompt model is configured; using template fallback")
        return None

    rolled_scene: Optional[dict] = None
    seed = llm_seed if llm_seed is not None else random.randint(1, 99999)
    if duration_s is None:
        duration = 5.0
    elif (
        isinstance(duration_s, int)
        and not isinstance(duration_s, bool)
        and 1 <= duration_s <= 15
    ) or (
        isinstance(duration_s, float)
        and math.isfinite(duration_s)
        and 1 <= duration_s <= 15
    ):
        duration = float(duration_s)
    else:
        logger.warning(
            f"⚠️ Invalid H3 prompt duration_s={duration_s!r}; expected a finite "
            "number between 1 and 15 seconds. Falling back to template mode."
        )
        return None
    upstream_mode = "I2VA" if target_i2v else "T2VA"
    override = _h3_nsfw_system_prompt(upstream_mode, nsfw_intensity)
    manifest_assets: List[dict] = []
    if target_i2v:
        manifest_assets = [
            {
                "id": "target-first-frame",
                "type": "image",
                "filename": "(first frame of the target video; supplied by the user's image-to-video workflow)",
                "reference": "<Picture 1>",
                "content_url": "",
                "frames": [],
                "conditioning": "First frame",
            }
        ]

    style_desc = PROMPT_STYLE_KEYWORDS.get(style, "") if style else ""
    style_context = (
        f"Style requested: {style}" + (f" ({style_desc})" if style_desc else "")
        if style
        else ""
    )
    motion_context = (
        "Include camera motion/animation descriptions." if include_motion else ""
    )

    if mode == "refine":
        instruction = (
            refine_instruction.strip()
            if refine_instruction and refine_instruction.strip()
            else "Polish and clarify the prompt while preserving the scene, timeline, speakers, sound and intent."
        )
        refine_brief = (
            "Refine the existing prompt according to the revision instruction."
        )
        for context in (style_context, motion_context):
            if context:
                refine_brief += f"\n\n{context}"
        try:
            assembled = assemble_refinement(
                {
                    "mode": upstream_mode,
                    "creative_brief": refine_brief,
                    "duration_seconds": duration,
                    "aspect_ratio": "16:9",
                    "current_prompt": base_input,
                    "instruction": instruction,
                    "media_manifest": {"assets": manifest_assets, "valid": True},
                    "system_prompt_override": override,
                },
                None,
            )
        except AssemblyError as error:
            logger.warning(f"⚠️ H3 Writer request rejected: {error}")
            return None
    else:
        brief = base_input
        if style_context:
            brief += f"\n\n{style_context}"
        if motion_context:
            brief += f"\n\n{motion_context}"
        want_scene = randomize or scene_mode in ("random", "creative")
        if want_scene:
            try:
                from generation.prompt_scene import (
                    roll_scene,
                    scene_brief,
                    scene_from_picks,
                )

                if scene_mode == "creative":
                    picks = await _pick_scene_values(
                        base_input,
                        model,
                        f"Style requested: {style}" if style else "No specific style",
                    )
                    rolled_scene = (
                        scene_from_picks(picks, seed=scene_seed, duration_s=duration)
                        if picks
                        else None
                    )
                    if rolled_scene is None:
                        logger.warning(
                            "⚠️ Creative scene pick failed, falling back to a dice roll"
                        )
                if rolled_scene is None:
                    rolled_scene = roll_scene(seed=scene_seed, duration_s=duration)
                brief = f"{brief}\n\n{scene_brief(rolled_scene)}"
                logger.info(
                    f"🎲 Rolled H3 scene: {len(rolled_scene['shots'])} shots, "
                    f"place={rolled_scene['place']!r}, style={rolled_scene['style_pack']!r}"
                )
            except Exception as exc:  # noqa: BLE001 - randomizing must never break the call
                logger.warning(f"⚠️ Scene roll failed, continuing without it: {exc}")
        try:
            assembled = assemble_request(
                {
                    "mode": upstream_mode,
                    "creative_brief": brief,
                    "duration_seconds": duration,
                    "aspect_ratio": "16:9",
                    "media_manifest": {"assets": manifest_assets, "valid": True},
                    "system_prompt_override": override,
                }
            )
        except AssemblyError as error:
            logger.warning(f"⚠️ H3 Writer request rejected: {error}")
            return None

    generation_temperature = temperature if temperature is not None else 1.0

    async def complete(
        messages, model, *, temperature=1.0, max_tokens=None, purpose="generation"
    ):
        await _prepare_guardian_inference()
        call_temperature = (
            temperature if purpose == "repair" else generation_temperature
        )
        return await _guardian_chat_completion(
            messages,
            model,
            temperature=call_temperature,
            top_p=0.95,
            seed=seed,
        )

    async def analyze_image(*args, **kwargs):
        raise RuntimeError("Reference analysis is not used by the legacy H3 path")

    def load_media(*args, **kwargs):
        raise RuntimeError("Media loading is not used by the legacy H3 path")

    deps = WriterDependencies(
        complete=complete, analyze_image=analyze_image, load_media=load_media
    )
    try:
        generated = await run_prompt_generation(assembled, model, deps)
    except GuardianConfigurationError:
        raise
    except Exception as error:  # noqa: BLE001 - caller falls back to template mode
        logger.warning(f"⚠️ H3 Writer prompt generation failed: {error}")
        return None
    prompt = generated["prompt"]
    return {
        "prompt": prompt,
        "negative_prompt": "",
        "motion_prompt": "",
        "llm_model": model,
        "llm_used": True,
        "scene": rolled_scene,
    }


async def generate_prompt_with_llm(
    base_input: str,
    style: Optional[str],
    mode: str,
    include_motion: bool,
    model_override: Optional[str] = None,
    refine_instruction: Optional[str] = None,
    nsfw_intensity: Optional[int] = None,
    target_model: Optional[str] = None,
    target_i2v: bool = False,
    randomize: bool = False,
    scene_seed: Optional[int] = None,
    duration_s: Optional[float] = 5.0,
    temperature: Optional[float] = None,
    llm_seed: Optional[int] = None,
    scene_mode: Optional[str] = None,
) -> dict:
    """Use Guardian LLM proxy to generate enhanced prompts."""
    import random

    is_h3 = target_model == TARGET_MINIMAX_H3

    # Load admin-configurable settings
    settings = load_ai_settings()
    if is_h3:
        return await _generate_h3_prompt_with_writer(
            base_input,
            style,
            mode,
            refine_instruction=refine_instruction,
            nsfw_intensity=nsfw_intensity,
            target_i2v=target_i2v,
            randomize=randomize,
            scene_seed=scene_seed,
            duration_s=duration_s,
            temperature=temperature,
            llm_seed=llm_seed,
            scene_mode=scene_mode,
            include_motion=include_motion,
            model=model_override or _effective_h3_prompt_model(settings),
        )
    model = model_override or _effective_llm_model(settings)

    style_desc = PROMPT_STYLE_KEYWORDS.get(style, "") if style else ""
    style_context = (
        f"Style requested: {style} ({style_desc})" if style else "No specific style"
    )
    motion_context = (
        "Include camera motion/animation descriptions." if include_motion else ""
    )

    # Add randomness to make each generation unique
    random_seed = random.randint(1, 99999)

    rolled_scene: Optional[dict] = None

    # Use different system prompt and user prompt based on mode
    if nsfw_intensity and nsfw_intensity >= 1:
        nsfw_level = max(1, min(5, nsfw_intensity))
        system_prompt = DEFAULT_NSFW_PROMPT_SYSTEM
        user_prompt = f"""Create an EXPLICIT NSFW prompt at intensity level {nsfw_level}/5. Seed: {random_seed}

Input/idea: "{base_input}"
{style_context}
{motion_context}

Intensity {nsfw_level}: {"suggestive/sensual" if nsfw_level == 1 else "softcore erotic" if nsfw_level == 2 else "full nudity" if nsfw_level == 3 else "hardcore explicit" if nsfw_level == 4 else "extreme/no limits"}

Generate as JSON."""
    elif mode == "refine":
        system_prompt = DEFAULT_REFINE_SYSTEM
        instruction_part = ""
        if refine_instruction and refine_instruction.strip():
            instruction_part = (
                f"\nUser wants these specific changes: {refine_instruction.strip()}"
            )
        user_prompt = f"""Refine and improve the following prompt. Keep the original subject and intent intact.{instruction_part}

Original prompt: \"{base_input}\"
{style_context}
{motion_context}

Generate as JSON."""
    else:
        system_prompt = settings.get("prompt_system", DEFAULT_PROMPT_SYSTEM)

        # Different creative directions to push variety
        creative_directions = [
            "Make it cyberpunk/neon",
            "Make it underwater/oceanic",
            "Make it cosmic/space themed",
            "Make it noir/dramatic shadows",
            "Make it surreal/dreamlike",
            "Make it ancient/mythological",
            "Make it microscopic/tiny world",
            "Make it post-apocalyptic",
            "Make it steampunk/victorian",
            "Make it bioluminescent/glowing",
            "Make it minimalist/artistic",
            "Make it maximalist/baroque",
        ]
        direction = random.choice(creative_directions)

        user_prompt = f"""Create a UNIQUE image prompt. Be surprising! Seed: {random_seed}

Input: "{base_input}"
Creative direction: {direction}
{style_context}
Mode: {mode}
{motion_context}

IMPORTANT: Do NOT use sunbeams, golden hour, or cozy clichés. Be WILD and creative!

Generate as JSON."""

    # Wait for ComfyUI to finish any active generation before LLM call
    from guardian_client import (
        wait_for_comfyui_idle,
        free_comfyui_vram as _free_comfy_vram,
    )

    await wait_for_comfyui_idle()
    await _free_comfy_vram()

    llm_request_body = {
        "model": model,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        "temperature": temperature if temperature is not None else 1.2,
        "seed": llm_seed if llm_seed is not None else random_seed,
        "top_p": 0.95,
    }

    # Retry loop for 503 (Guardian loading model after VRAM free)
    max_retries = 3
    retry_delay = 15  # seconds between retries
    base_url = _require_guardian_base()

    for attempt in range(max_retries):
        try:
            async with httpx.AsyncClient(
                # Generous timeout: reasoning models without a max_tokens cap
                # can think for minutes (measured ~150s for the H3 skill on
                # the 9B Guardian route) before their answer arrives.
                timeout=600.0,
                headers=_guardian_headers(),
            ) as client:
                response = await client.post(
                    f"{base_url}/v1/chat/completions",
                    json=llm_request_body,
                )

                if (
                    response.status_code in (502, 503, 504)
                    and attempt < max_retries - 1
                ):
                    logger.info(
                        f"⏳ Guardian {response.status_code} (proxy/model hiccup or loading), "
                        f"retry {attempt + 1}/{max_retries} in {retry_delay}s..."
                    )
                    import asyncio

                    await asyncio.sleep(retry_delay)
                    continue

                response.raise_for_status()
                result = response.json()
                msg = result["choices"][0]["message"]
                # Reasoning models put CoT in reasoning_content and answer in content
                llm_output = (
                    msg.get("content") or msg.get("reasoning_content", "")
                ).strip()
                llm_output = _strip_think_tags(llm_output)

                # Parse JSON from LLM output
                if "```json" in llm_output:
                    llm_output = llm_output.split("```json")[1].split("```")[0].strip()
                elif "```" in llm_output:
                    llm_output = llm_output.split("```")[1].split("```")[0].strip()

                parsed = None
                try:
                    parsed = json.loads(llm_output)
                except json.JSONDecodeError:
                    # Reasoning models often bury the JSON object inside or after
                    # their thinking text — scan right-to-left for the last
                    # complete JSON object that carries a "prompt" key.
                    decoder = json.JSONDecoder()
                    for idx in range(len(llm_output) - 1, -1, -1):
                        if llm_output[idx] != "{":
                            continue
                        try:
                            candidate, _ = decoder.raw_decode(llm_output[idx:])
                        except json.JSONDecodeError:
                            continue
                        if isinstance(candidate, dict) and "prompt" in candidate:
                            parsed = candidate
                            break
                if parsed is None:
                    raise json.JSONDecodeError(
                        "no JSON object with a 'prompt' key found", llm_output, 0
                    )
                return {
                    "prompt": parsed.get("prompt", base_input),
                    "negative_prompt": parsed.get("negative_prompt", ""),
                    "motion_prompt": parsed.get("motion_prompt", ""),
                    "llm_model": model,
                    "llm_used": True,
                    "scene": rolled_scene,
                }

        except httpx.ConnectError:
            logger.warning("Guardian not available, falling back to template mode")
            return None
        except json.JSONDecodeError as e:
            logger.warning(f"LLM returned invalid JSON: {e}")
            return None
        except Exception as e:
            if (
                any(f"{code}" in str(e) for code in (502, 503, 504))
                and attempt < max_retries - 1
            ):
                logger.info(
                    f"⏳ Guardian gateway error, retry {attempt + 1}/{max_retries} in {retry_delay}s..."
                )
                import asyncio

                await asyncio.sleep(retry_delay)
                continue
            logger.warning(f"LLM prompt generation failed ({type(e).__name__}): {e}")
            return None

    logger.warning(
        "Guardian still unreachable after all retries, falling back to template mode"
    )
    return None


def generate_prompt_template(
    base_input: str,
    style: Optional[str],
    mode: str,
    include_negative: bool,
    include_motion: bool,
    target_model: Optional[str] = None,
) -> dict:
    """Template-based prompt enhancement (no LLM needed)"""
    is_h3 = target_model == TARGET_MINIMAX_H3
    quality_suffix = "" if is_h3 else ", masterpiece, best quality, highly detailed"

    style_part = PROMPT_STYLE_KEYWORDS.get(style, "") if style else ""
    if style_part:
        enhanced_prompt = f"{base_input}, {style_part}{quality_suffix}"
    else:
        enhanced_prompt = f"{base_input}{quality_suffix}"

    negative_prompt = ""
    if include_negative and not is_h3:
        # H3 has no negative prompt — never emit one for it
        negative_prompt = "ugly, deformed, blurry, low quality, bad anatomy, watermark, signature, text, cropped, worst quality, low resolution, jpeg artifacts, duplicate, morbid, mutilated, out of frame, extra fingers, mutated hands, poorly drawn hands, poorly drawn face, mutation, deformed, bad proportions, extra limbs, cloned face, disfigured, gross proportions, malformed limbs, missing arms, missing legs, extra arms, extra legs, fused fingers, too many fingers, long neck"

    motion_prompt = ""
    if include_motion and not is_h3:
        # H3: motion is part of the scene description, not a separate prompt
        motion_prompt = "smooth camera motion, cinematic movement, fluid animation, natural motion, gentle movement"

    return {
        "prompt": enhanced_prompt,
        "negative_prompt": negative_prompt,
        "motion_prompt": motion_prompt,
        "llm_used": False,
    }


async def _process_prompt_writer_job(request_data: dict) -> dict:
    """Run one H3 Prompt Writer job through the vendored Writer pipeline."""
    from generation.prompt_writer.errors import PromptWriterError
    from generation.prompt_writer.pipeline import WriterDependencies, run_writer_job

    settings = load_ai_settings()
    model = request_data.get("model") or _effective_h3_prompt_model(settings)
    if not model:
        raise PromptWriterError(
            "MODEL_NOT_CONFIGURED",
            "No prompt model is configured. Set H3_PROMPT_MODEL or choose "
            "a model in Admin AI settings.",
        )
    user_id = request_data.get("user_id") or ""

    async def complete(
        messages, model, *, temperature=1.0, max_tokens=None, purpose="generation"
    ):
        await _prepare_guardian_inference()
        return await _guardian_chat_completion(
            messages,
            model,
            temperature=temperature,
            top_p=0.95,
            max_tokens=max_tokens,
        )

    async def analyze_image(image_base64, prompt, *, system_message=None):
        return await analyze_image_with_vision(
            image_base64, prompt, system_message=system_message
        )

    def load_media(user_id, media_type, filename):
        storage = get_storage_client()
        return storage.get_user_media(user_id, media_type, filename)

    def media_exists(user_id, media_type, filename):
        storage = get_storage_client()
        return storage.user_media_exists(user_id, media_type, filename)

    deps = WriterDependencies(
        complete=complete,
        analyze_image=analyze_image,
        load_media=load_media,
        media_exists=media_exists,
    )
    return await run_writer_job(request_data, model, deps, user_id)


async def _process_llm_job(request_data: dict) -> dict | None:
    """
    Process a single LLM prompt enhancement job.
    Called by the LLM queue worker. Handles VRAM coordination.

    Returns result dict on success, None on failure.
    """
    if request_data.get("task") == "prompt_writer":
        return await _process_prompt_writer_job(request_data)

    base_input = request_data["input"]
    style = request_data.get("style")
    mode = request_data.get("mode", "expand")
    include_negative = request_data.get("include_negative", True)
    include_motion = request_data.get("include_motion", False)
    use_llm = request_data.get("use_llm", True)
    model_override = request_data.get("model")
    refine_instruction = request_data.get("refine_instruction")

    # Try LLM first if enabled
    result = None
    nsfw_intensity = request_data.get("nsfw_intensity")
    target_model = request_data.get("target_model")
    target_i2v = request_data.get("target_i2v", False)
    randomize = bool(request_data.get("randomize"))
    scene_seed = request_data.get("scene_seed")
    scene_mode = request_data.get("scene_mode")
    temperature = request_data.get("temperature")
    llm_seed = request_data.get("llm_seed")

    if use_llm:
        result = await generate_prompt_with_llm(
            base_input,
            style,
            mode,
            include_motion,
            model_override=model_override,
            refine_instruction=refine_instruction,
            nsfw_intensity=nsfw_intensity,
            target_model=target_model,
            target_i2v=target_i2v,
            randomize=randomize,
            scene_seed=scene_seed,
            duration_s=(
                request_data.get("duration")
                if request_data.get("duration") is not None
                else 5.0
            ),
            temperature=temperature,
            llm_seed=llm_seed,
            scene_mode=scene_mode,
        )

    # Fall back to template mode
    if result is None:
        result = generate_prompt_template(
            base_input,
            style,
            mode,
            include_negative,
            include_motion,
            target_model=target_model,
        )

    # Generate variations if requested
    variations = None
    if mode == "variations":
        variations = [
            f"{base_input}, dramatic lighting, masterpiece, best quality",
            f"{base_input}, soft natural light, masterpiece, best quality",
            f"{base_input}, studio lighting, professional, masterpiece, best quality",
        ]
        style_part = PROMPT_STYLE_KEYWORDS.get(style, "")
        if style_part:
            variations = [f"{v}, {style_part}" for v in variations]

    return {
        **result,
        "variations": variations,
        "input": base_input,
        "style": style,
        "mode": mode,
    }


@app.post("/generate-prompt")
async def generate_prompt(request: Request, user: User = Depends(get_current_user)):
    """
    Generate enhanced prompts from basic input.
    Submits the request to the LLM queue and returns a job_id immediately.
    Frontend polls /llm-job/{job_id} for the result.

    Falls back to synchronous processing if LLM queue is not available.
    """
    # Parse request - accept both JSON and form data
    content_type = request.headers.get("content-type", "")

    if "application/json" in content_type:
        try:
            data = await request.json()
            req = PromptGenerateRequest(**data)
        except Exception as e:
            raise HTTPException(status_code=400, detail=f"Invalid JSON: {e}")
    else:
        # Form data fallback
        form = await request.form()
        req = PromptGenerateRequest(
            input=form.get("input", ""),
            style=form.get("style"),
            mode=form.get("mode", "expand"),
            include_negative=form.get("include_negative", "true").lower() == "true",
            include_motion=form.get("include_motion", "false").lower() == "true",
            use_llm=form.get("use_llm", "true").lower() == "true",
        )

    if not req.input or not req.input.strip():
        raise HTTPException(status_code=400, detail="Input is required")

    base_input = req.input.strip()

    # Build request data dict for the queue
    request_data = {
        "input": base_input,
        "style": req.style,
        "mode": req.mode,
        "include_negative": req.include_negative,
        "include_motion": req.include_motion,
        "use_llm": req.use_llm,
        "model": req.model,
        "refine_instruction": req.refine_instruction,
        "nsfw_intensity": req.nsfw_intensity,
        "target_model": req.target_model,
        "target_i2v": req.target_i2v,
        "randomize": req.randomize,
        "scene_seed": req.scene_seed,
        "duration": req.duration,
        "scene_mode": req.scene_mode,
        "temperature": req.temperature,
        "llm_seed": req.llm_seed,
    }

    # Async queue path (preferred)
    if llm_queue_manager:
        job = llm_queue_manager.submit(request_data, user_id=user.id)
        return {
            "status": "queued",
            "job_id": job.job_id,
            "queue_position": job.queue_position,
        }

    # Sync fallback (if LLM queue module not available)
    logger.warning("LLM queue not available, processing synchronously")
    result = await _process_llm_job(request_data)
    if result is None:
        raise HTTPException(status_code=500, detail="Prompt generation failed")


@app.post("/generate-prompt/compare")
async def generate_prompt_compare(
    req: PromptCompareRequest, user: User = Depends(get_current_user)
):
    """Run the same prompt request through up to three models.

    Jobs go through the LLM queue (the H3 skill can take minutes per model), so
    the response carries job ids the client polls via /llm-job/{id}.
    """
    if not req.input or not req.input.strip():
        raise HTTPException(status_code=400, detail="Input is required")
    models = [m for m in (req.models or []) if m]
    if not models:
        raise HTTPException(status_code=400, detail="At least one model is required")
    if len(models) > 3:
        raise HTTPException(
            status_code=400, detail="At most three models per comparison"
        )

    base_request = {
        "input": req.input.strip(),
        "style": req.style,
        "mode": req.mode,
        "include_negative": not (req.target_model == TARGET_MINIMAX_H3),
        "include_motion": req.include_motion,
        "use_llm": True,
        "refine_instruction": None,
        "nsfw_intensity": req.nsfw_intensity,
        "target_model": req.target_model,
        "target_i2v": req.target_i2v,
        "randomize": req.randomize,
        "scene_seed": req.scene_seed,
        "duration": req.duration,
        "scene_mode": req.scene_mode,
        "temperature": req.temperature,
    }

    results = []
    if llm_queue_manager:
        for model in models:
            job = llm_queue_manager.submit(
                {**base_request, "model": model}, user_id=user.id
            )
            results.append(
                {
                    "model": model,
                    "job_id": job.job_id,
                    "queue_position": job.queue_position,
                }
            )
        return {"status": "queued", "jobs": results}

    logger.warning("LLM queue not available, running the comparison synchronously")
    for model in models:
        result = await _process_llm_job({**base_request, "model": model})
        results.append({"model": model, "result": result})
    return {"status": "done", "jobs": results}


@app.get("/llm-job/{job_id}")
async def get_llm_job(job_id: str, user: User = Depends(get_current_user)):
    """
    Poll LLM job status and result.
    Frontend calls this every 1-2s after submitting to /generate-prompt.

    Returns:
        - status: queued | processing | completed | failed
        - queue_position: position in queue (0-based, -1 if processing)
        - result: prompt enhancement result (only when status=completed)
        - error: error message (only when status=failed)
    """
    if not llm_queue_manager:
        raise HTTPException(status_code=503, detail="LLM queue not available")

    job = llm_queue_manager.get_job(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found or expired")
    if job.user_id and job.user_id != user.id:
        raise HTTPException(status_code=404, detail="Job not found or expired")

    return job.to_dict()


class PromptWriterReference(BaseModel):
    """One uploaded reference for the H3 Prompt Writer."""

    kind: str
    url: str
    role: Optional[str] = None
    name: Optional[str] = None


class PromptWriterGenerateRequest(BaseModel):
    """JSON body for POST /v2/prompt-writer/generate."""

    mode: str
    brief: str = ""
    duration_s: Optional[float] = None
    aspect_ratio: Optional[str] = None
    references: List[PromptWriterReference] = []
    model: Optional[str] = None
    refine_instruction: Optional[str] = None
    base_prompt: Optional[str] = None
    # Optional extensions (the UI contract allows extra fields).
    lyrics: Optional[str] = None
    chunks: Optional[List[Any]] = None
    sequence_instructions: Optional[str] = None
    output_format: Optional[str] = None
    use_music_brief: Optional[bool] = None


async def _available_guardian_model_ids() -> Optional[List[str]]:
    """List Guardian model ids; None means the listing call itself failed."""
    try:
        base_url = _require_guardian_base()
        async with httpx.AsyncClient(
            timeout=5.0, headers=_guardian_headers()
        ) as client:
            response = await client.get(f"{base_url}/v1/models")
            if response.status_code == 200:
                data = response.json().get("data", [])
                return [
                    model.get("id", "")
                    for model in data
                    if isinstance(model, dict) and model.get("id")
                ]
            return None
    except Exception as error:  # noqa: BLE001 - modes falls back to configured defaults
        logger.debug(f"Guardian model listing unavailable: {error}")
    return None


@app.get("/v2/prompt-writer/modes")
async def prompt_writer_modes(user: User = Depends(get_current_user)):
    """List the implemented H3 Prompt Writer modes, limits and prompt models."""
    from generation.prompt_writer.catalog import select_writer_models
    from generation.prompt_writer.modes import modes_payload

    settings = load_ai_settings()
    default_model = _effective_h3_prompt_model(settings)
    available_ids = await _available_guardian_model_ids()
    models = select_writer_models(available_ids, default_model)
    return modes_payload(models, default_model)


@app.post("/v2/prompt-writer/generate")
async def prompt_writer_generate(
    req: PromptWriterGenerateRequest, user: User = Depends(get_current_user)
):
    """Submit an H3 Prompt Writer job through the shared LLM queue."""
    from generation.prompt_writer.errors import AssemblyError as WriterAssemblyError
    from generation.prompt_writer.modes import validate_writer_request

    if not llm_queue_manager:
        raise HTTPException(status_code=503, detail="LLM queue not available")
    try:
        normalized = validate_writer_request(req.model_dump())
    except WriterAssemblyError as error:
        raise HTTPException(status_code=400, detail=error.message)
    settings = load_ai_settings()
    default_model = _effective_h3_prompt_model(settings)
    requested_model = normalized["model"]
    resolved_model = requested_model or default_model
    if not resolved_model:
        raise HTTPException(
            status_code=503,
            detail=(
                "No prompt model is configured. Set H3_PROMPT_MODEL or choose "
                "a model in Admin AI settings."
            ),
        )
    if requested_model and requested_model != default_model:
        from generation.prompt_writer.catalog import select_writer_models

        available_ids = await _available_guardian_model_ids()
        # A metadata-listing outage must not reject an explicit choice; Guardian
        # itself remains the authority when the job runs.
        if available_ids is not None:
            allowed_models = {
                item["id"]
                for item in select_writer_models(available_ids, default_model)
            }
            if requested_model not in allowed_models:
                raise HTTPException(
                    status_code=400,
                    detail="The selected prompt model is not available.",
                )
    request_data = {
        "task": "prompt_writer",
        **normalized,
        "model": resolved_model,
        "user_id": user.id,
    }
    job = llm_queue_manager.submit(request_data, user_id=user.id)
    return {"job_id": job.job_id, "queue_position": job.queue_position}


# ─────────────────────────────────────────────────────────────────────────────
# Image Analysis with Vision LLM (via Guardian proxy)
# ─────────────────────────────────────────────────────────────────────────────


def _detect_image_mime(image_base64: str) -> str:
    """Detect the MIME type from the first decoded bytes of a base64 image."""
    import base64 as _b64detect

    try:
        raw_header = _b64detect.b64decode(image_base64[:16])
        if raw_header[:8] == b"\x89PNG\r\n\x1a\n":
            return "image/png"
        if raw_header[:3] == b"\xff\xd8\xff":
            return "image/jpeg"
        if raw_header[:4] == b"RIFF" and raw_header[8:12] == b"WEBP":
            return "image/webp"
    except Exception:  # noqa: BLE001 - fall back to a safe default MIME type
        pass
    return "image/jpeg"


async def analyze_vision_content(
    content: List[dict],
    *,
    model_override: Optional[str] = None,
    max_tokens: Optional[int] = None,
    system_message: Optional[str] = None,
    temperature: Optional[float] = None,
) -> str:
    """Send OpenAI-style multimodal content blocks to Guardian vision.

    Reusable by image analysis, multi-image requests, and the Prompt Writer's
    reference analysis. No provider-specific code beyond Guardian's chat API.
    """
    vision_model = _require_vision_model(model_override)

    # Wait for ComfyUI to finish any active generation before vision LLM call
    from guardian_client import (
        wait_for_comfyui_idle,
        free_comfyui_vram as _free_comfy_vram,
    )

    await wait_for_comfyui_idle()
    await _free_comfy_vram()

    messages = []
    if system_message:
        messages.append({"role": "system", "content": system_message})
    messages.append({"role": "user", "content": content})

    vision_request_body = {
        "model": vision_model,
        "messages": messages,
        "temperature": temperature if temperature is not None else 0.3,
    }
    if max_tokens is not None:
        # Explicit opt-in cap only — default is no token limit
        vision_request_body["max_tokens"] = max_tokens

    max_retries = 3
    retry_delay = 15
    base_url = _require_guardian_base()

    for attempt in range(max_retries):
        try:
            async with httpx.AsyncClient(
                timeout=480.0, headers=_guardian_headers()
            ) as client:
                response = await client.post(
                    f"{base_url}/v1/chat/completions",
                    json=vision_request_body,
                )

                if (
                    response.status_code in (502, 503, 504)
                    and attempt < max_retries - 1
                ):
                    logger.info(
                        f"⏳ Guardian {response.status_code} (vision model loading), "
                        f"retry {attempt + 1}/{max_retries} in {retry_delay}s..."
                    )
                    await asyncio.sleep(retry_delay)
                    continue

                response.raise_for_status()
                result = response.json()
                msg = result["choices"][0]["message"]
                raw = (msg.get("content") or msg.get("reasoning_content", "")).strip()
                raw = _strip_think_tags(raw)
                return raw

        except httpx.ConnectError:
            logger.warning("Guardian not available for vision analysis")
            raise HTTPException(status_code=503, detail="Vision model not available")
        except httpx.HTTPStatusError as error:
            status = error.response.status_code
            if status in (502, 503, 504):
                if attempt < max_retries - 1:
                    logger.info(
                        f"⏳ Guardian {status} (vision), retry {attempt + 1}/{max_retries} in {retry_delay}s..."
                    )
                    await asyncio.sleep(retry_delay)
                    continue
                logger.error(
                    f"Vision analysis still unavailable after {max_retries} attempts: {error}"
                )
                raise HTTPException(
                    status_code=503,
                    detail="Vision model still loading after retries — try again in a moment",
                )
            logger.error(f"Vision analysis failed: {error}")
            raise HTTPException(
                status_code=500, detail=f"Vision analysis failed: {status}"
            )
        except Exception as e:
            if attempt < max_retries - 1 and any(
                code in str(e) for code in ("502", "503", "504")
            ):
                logger.info(
                    f"⏳ Guardian gateway error (vision), retry {attempt + 1}/{max_retries} in {retry_delay}s..."
                )
                await asyncio.sleep(retry_delay)
                continue
            logger.error(f"Vision analysis failed: {e}")
            raise HTTPException(
                status_code=500, detail=f"Vision analysis failed: {str(e)}"
            )

    raise HTTPException(
        status_code=503,
        detail="Vision model still loading after retries — try again in a moment",
    )


async def analyze_image_with_vision(
    image_base64: str,
    custom_prompt: str = None,
    model_override: Optional[str] = None,
    max_tokens: Optional[int] = None,
    system_message: Optional[str] = None,
    temperature: Optional[float] = None,
) -> str:
    """Analyze one base64 image with Guardian vision; returns the text answer."""
    analysis_prompt = (
        custom_prompt
        or "Describe this image in detail. Focus on: the main subject, their appearance, clothing, pose, expression, the setting/background, lighting, colors, and overall mood. Be specific and descriptive."
    )
    img_mime = _detect_image_mime(image_base64)
    content = [
        {
            "type": "image_url",
            "image_url": {"url": f"data:{img_mime};base64,{image_base64}"},
        },
        {"type": "text", "text": analysis_prompt},
    ]
    return await analyze_vision_content(
        content,
        model_override=model_override,
        max_tokens=max_tokens,
        system_message=system_message,
        temperature=temperature,
    )


async def analyze_images_with_vision(
    images: List[str],
    custom_prompt: str = None,
    model_override: Optional[str] = None,
    max_tokens: Optional[int] = None,
    system_message: Optional[str] = None,
    temperature: Optional[float] = None,
) -> str:
    """Analyze several base64 images in one Guardian multimodal request."""
    if not images:
        raise HTTPException(status_code=400, detail="At least one image is required")
    content: List[dict] = []
    for image_base64 in images:
        img_mime = _detect_image_mime(image_base64)
        content.append(
            {
                "type": "image_url",
                "image_url": {"url": f"data:{img_mime};base64,{image_base64}"},
            }
        )
    content.append(
        {
            "type": "text",
            "text": custom_prompt
            or "Describe these images in detail, in the order they were supplied. For each image cover the main subject, appearance, pose, setting, lighting, colours and mood.",
        }
    )
    return await analyze_vision_content(
        content,
        model_override=model_override,
        max_tokens=max_tokens,
        system_message=system_message,
        temperature=temperature,
    )


# System prompt specifically for I2V creative scene generation
I2V_SCENE_SYSTEM_PROMPT = """You are a creative director for AI video generation. Given an image description, create a compelling video scene.

CRITICAL RULES:
1. The subject in the image is the STAR - keep them as the focus
2. Create an interesting SCENARIO/ACTION for the video (not just a static scene)
3. Include specific MOVEMENT descriptions (what moves, how it moves)
4. Vary the scenarios wildly - action, emotion, interaction, transformation
5. Be concise but vivid (max 80 words for prompt)
6. Output ONLY valid JSON

Output format:
{"prompt": "video scene description with movement", "negative_prompt": "quality issues to avoid", "motion_prompt": "camera/subject motion"}"""

I2V_NSFW_SCENE_SYSTEM_PROMPT = """You are a creative director for AI adult video generation. Given an image description, create a sensual/erotic video scene.

CRITICAL RULES:
1. The subject in the image is the STAR - keep them as the focus
2. Create an INTIMATE or SENSUAL scenario for the video
3. Include specific MOVEMENT descriptions (body movements, expressions)
4. Be tasteful but explicit - focus on sensuality and desire
5. Be concise but vivid (max 80 words for prompt)
6. Output ONLY valid JSON

Output format:
{"prompt": "sensual video scene with movement", "negative_prompt": "quality issues to avoid", "motion_prompt": "movement description"}"""


async def generate_i2v_prompt_from_description(
    image_description: str, nsfw: bool = False
) -> dict:
    """
    Use LLM to generate creative video prompts based on an image description.

    Args:
        image_description: Text description of the image from vision model
        nsfw: If True, generate adult/sensual content

    Returns:
        Dict with prompt, negative_prompt, motion_prompt
    """
    import random

    settings = load_ai_settings()
    model = _effective_llm_model(settings)

    system_prompt = I2V_NSFW_SCENE_SYSTEM_PROMPT if nsfw else I2V_SCENE_SYSTEM_PROMPT

    # Random creative directions for variety
    sfw_directions = [
        "Make it dramatic and cinematic",
        "Add an element of surprise or wonder",
        "Create tension or anticipation",
        "Make it playful and dynamic",
        "Add environmental interaction",
        "Create an emotional moment",
        "Make it mysterious or intriguing",
        "Add graceful, flowing movement",
    ]

    nsfw_directions = [
        "Focus on seduction and eye contact",
        "Create intimate tension",
        "Emphasize sensual movement",
        "Build anticipation and desire",
        "Focus on touch and connection",
        "Create passionate energy",
        "Emphasize curves and form",
        "Add playful teasing",
    ]

    directions = nsfw_directions if nsfw else sfw_directions
    direction = random.choice(directions)
    random_seed = random.randint(1, 99999)

    user_prompt = f"""Create a video prompt from this image description:

IMAGE: {image_description}

Creative direction: {direction}
Seed: {random_seed}

Generate a compelling video scene as JSON. Include what happens, how things move, and the mood."""

    # Wait for ComfyUI to finish any active generation, then free VRAM
    from guardian_client import (
        wait_for_comfyui_idle,
        free_comfyui_vram as _free_comfy_vram,
    )

    await wait_for_comfyui_idle()
    await _free_comfy_vram()

    i2v_request_body = {
        "model": model,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        "temperature": 1.1,
        "seed": random_seed,
        "top_p": 0.95,
    }

    max_retries = 3
    retry_delay = 15
    base_url = _require_guardian_base()

    for attempt in range(max_retries):
        try:
            async with httpx.AsyncClient(
                timeout=60.0, headers=_guardian_headers()
            ) as client:
                response = await client.post(
                    f"{base_url}/v1/chat/completions",
                    json=i2v_request_body,
                )

                if response.status_code == 503 and attempt < max_retries - 1:
                    logger.info(
                        f"⏳ Guardian 503 (I2V prompt model loading), retry {attempt + 1}/{max_retries} in {retry_delay}s..."
                    )
                    import asyncio

                    await asyncio.sleep(retry_delay)
                    continue

                response.raise_for_status()
                result = response.json()
                msg = result["choices"][0]["message"]
                llm_output = (
                    msg.get("content") or msg.get("reasoning_content", "")
                ).strip()
                llm_output = _strip_think_tags(llm_output)

                # Parse JSON from LLM output
                if "```json" in llm_output:
                    llm_output = llm_output.split("```json")[1].split("```")[0].strip()
                elif "```" in llm_output:
                    llm_output = llm_output.split("```")[1].split("```")[0].strip()

                parsed = json.loads(llm_output)
                return {
                    "prompt": parsed.get("prompt", ""),
                    "negative_prompt": parsed.get(
                        "negative_prompt", "low quality, blurry, artifacts, distortion"
                    ),
                    "motion_prompt": parsed.get("motion_prompt", ""),
                }

        except json.JSONDecodeError as e:
            logger.warning(f"I2V LLM returned invalid JSON: {e}")
            return {
                "prompt": f"{image_description}, cinematic motion, masterpiece quality",
                "negative_prompt": "low quality, blurry, artifacts, distortion, jitter",
                "motion_prompt": "smooth cinematic motion",
            }
        except Exception as e:
            if "503" in str(e) and attempt < max_retries - 1:
                logger.info(
                    f"⏳ Guardian 503 (I2V), retry {attempt + 1}/{max_retries} in {retry_delay}s..."
                )
                import asyncio

                await asyncio.sleep(retry_delay)
                continue
            logger.error(f"I2V prompt generation failed: {e}")
            raise HTTPException(
                status_code=500, detail=f"Prompt generation failed: {str(e)}"
            )

    raise HTTPException(
        status_code=503, detail="LLM still loading after retries — try again"
    )


class AnalyzeImageRequest(BaseModel):
    """Request body for image analysis"""

    image_base64: str  # Base64 encoded image
    custom_prompt: Optional[str] = None


class AnalyzeAndGenerateRequest(BaseModel):
    """Request body for analyze + generate pipeline"""

    image_base64: str  # Base64 encoded image
    nsfw: bool = False


@app.post("/api/analyze-image")
async def analyze_image(
    request: AnalyzeImageRequest, user: User = Depends(get_current_user)
):
    """
    Analyze an image using the vision model (Moondream).
    Returns a detailed text description of the image.
    """
    if not request.image_base64:
        raise HTTPException(status_code=400, detail="image_base64 is required")

    # Remove data URL prefix if present
    image_data = request.image_base64
    if image_data.startswith("data:"):
        image_data = image_data.split(",", 1)[1]

    description = await analyze_image_with_vision(image_data, request.custom_prompt)

    return {
        "description": description,
        "model": _effective_vision_model(),
    }


@app.post("/api/analyze-and-generate")
async def analyze_and_generate(
    request: AnalyzeAndGenerateRequest, user: User = Depends(get_current_user)
):
    """
    Full pipeline: Analyze image with vision model, then generate creative video prompts.

    1. Use Moondream to describe the image
    2. Use Gemma2 to create a creative video scene based on the description

    Returns both the image description and generated prompts.
    """
    if not request.image_base64:
        raise HTTPException(status_code=400, detail="image_base64 is required")

    # Remove data URL prefix if present
    image_data = request.image_base64
    if image_data.startswith("data:"):
        image_data = image_data.split(",", 1)[1]

    # Step 1: Analyze image with vision model
    logger.info(f"🔮 Analyzing image with {_effective_vision_model()}...")
    description = await analyze_image_with_vision(image_data)
    logger.info(f"📝 Image description: {description[:100]}...")

    # Step 2: Generate creative video prompt from description
    logger.info(f"🎬 Generating {'NSFW' if request.nsfw else 'SFW'} video prompt...")
    prompts = await generate_i2v_prompt_from_description(description, request.nsfw)

    return {
        "description": description,
        "prompt": prompts["prompt"],
        "negative_prompt": prompts["negative_prompt"],
        "motion_prompt": prompts["motion_prompt"],
        "vision_model": _effective_vision_model(),
        "nsfw": request.nsfw,
    }


@app.get("/guardian/status")
async def guardian_status():
    """Check Guardian proxy availability and available models"""

    settings = load_ai_settings()
    llm_model = _effective_llm_model(settings)
    h3_model = _effective_h3_prompt_model(settings)
    vision_model = _effective_vision_model(settings)
    try:
        base_url = _require_guardian_base()
        async with httpx.AsyncClient(
            timeout=5.0, headers=_guardian_headers()
        ) as client:
            response = await client.get(f"{base_url}/v1/models")
            response.raise_for_status()
            models = response.json().get("data", [])
            model_ids = [m.get("id", "") for m in models]

            return {
                "available": True,
                "base_url": base_url,
                "configured_model": llm_model,
                "model_available": llm_model in model_ids,
                "h3_prompt_model": h3_model,
                "h3_prompt_model_available": h3_model in model_ids,
                "vision_model": vision_model,
                "vision_model_available": vision_model in model_ids,
                "models": model_ids[:20],
            }
    except Exception as e:
        return {
            "available": False,
            "base_url": GUARDIAN_BASE,
            "configured_model": llm_model,
            "h3_prompt_model": h3_model,
            "vision_model": vision_model,
            "error": str(e) or "Guardian status check failed",
        }


@app.get("/guardian/models")
async def guardian_models(user: User = Depends(get_current_user)):
    """Return configured Guardian model defaults and filtered UI choices."""
    from generation.prompt_writer.catalog import (
        select_llm_models,
        select_vision_models,
        select_writer_models,
    )

    settings = load_ai_settings()
    available_ids = await _available_guardian_model_ids()
    prompt_default = _effective_h3_prompt_model(settings)
    vision_default = _effective_vision_model(settings)
    llm_default = _effective_llm_model(settings)
    return {
        "prompt": {
            "default": prompt_default,
            "models": select_writer_models(available_ids, prompt_default),
        },
        "vision": {
            "default": vision_default,
            "models": select_vision_models(available_ids, vision_default),
        },
        "llm": {
            "default": llm_default,
            "models": select_llm_models(available_ids, llm_default),
        },
    }


# ─────────────────────────────────────────────────────────────────────────────
# YouTube Video Import (yt-dlp)
# ─────────────────────────────────────────────────────────────────────────────


class YouTubeInfoRequest(BaseModel):
    url: str


class YouTubeDownloadRequest(BaseModel):
    url: str
    format: str = "video"  # video | audio
    quality: str = "720p"  # 360p, 480p, 720p, 1080p, best


@app.post("/youtube/info")
async def youtube_info(
    request: YouTubeInfoRequest, user: User = Depends(get_current_user)
):
    """
    Fetch metadata from a YouTube URL without downloading.
    Returns: title, channel, duration, thumbnail, view_count, etc.
    """
    import subprocess

    url = _validate_youtube_url(request.url)
    if not url:
        raise HTTPException(400, "URL is required")

    logger.info(f"🎬 YouTube info request: {url}")

    # Find yt-dlp binary
    yt_dlp_path = resolve_yt_dlp()

    try:
        # Use yt-dlp to extract info without downloading
        result = subprocess.run(
            [yt_dlp_path, "--dump-json", "--no-download", "--no-warnings", url],
            capture_output=True,
            text=True,
            timeout=30,
        )

        if result.returncode != 0:
            raise HTTPException(400, f"yt-dlp error: {result.stderr[:200]}")

        info = json.loads(result.stdout)

        return {
            "title": info.get("title"),
            "channel": info.get("channel") or info.get("uploader"),
            "duration": info.get("duration"),
            "thumbnail": info.get("thumbnail"),
            "view_count": info.get("view_count"),
            "upload_date": info.get("upload_date"),
            "description": info.get("description", "")[:500],
            "width": info.get("width"),
            "height": info.get("height"),
            "formats": len(info.get("formats", [])),
        }

    except subprocess.TimeoutExpired:
        raise HTTPException(408, "Request timeout fetching video info")
    except json.JSONDecodeError as e:
        logger.error(f"YouTube info parse error: {e}")
        raise HTTPException(500, "Failed to parse video metadata")
    except Exception as e:
        logger.error(f"YouTube info error: {e}")
        raise HTTPException(500, "Failed to fetch video info")


@app.post("/youtube/download")
async def youtube_download(
    request: YouTubeDownloadRequest, user: User = Depends(get_current_user)
):
    """
    Download video/audio from YouTube URL.
    Returns: path to downloaded file.
    """
    import subprocess

    url = _validate_youtube_url(request.url)
    if not url:
        raise HTTPException(400, "URL is required")

    logger.info(
        f"🎬 YouTube download request: {url}, format={request.format}, quality={request.quality}"
    )

    # Find yt-dlp binary
    yt_dlp_path = resolve_yt_dlp()

    # Create output filename
    output_id = uuid.uuid4().hex[:8]

    if request.format == "audio":
        output_filename = f"youtube_{output_id}.mp3"
        format_args = ["-x", "--audio-format", "mp3", "--audio-quality", "192K"]
    else:
        output_filename = f"youtube_{output_id}.mp4"
        # Map quality to format selector
        quality_map = {
            "360p": "bestvideo[height<=360]+bestaudio/best[height<=360]",
            "480p": "bestvideo[height<=480]+bestaudio/best[height<=480]",
            "720p": "bestvideo[height<=720]+bestaudio/best[height<=720]",
            "1080p": "bestvideo[height<=1080]+bestaudio/best[height<=1080]",
            "best": "bestvideo+bestaudio/best",
        }
        format_selector = quality_map.get(request.quality, quality_map["720p"])
        format_args = ["-f", format_selector, "--merge-output-format", "mp4"]

    output_path = _safe_child_path(UPLOAD_DIR, output_filename)

    try:
        # Download with yt-dlp
        cmd = [
            yt_dlp_path,
            *format_args,
            "-o",
            str(output_path),
            "--no-warnings",
            "--no-playlist",  # Single video only
            "--socket-timeout",
            "30",
            url,
        ]

        result = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=300,  # 5 min max
        )

        if result.returncode != 0:
            raise HTTPException(400, f"Download failed: {result.stderr[:200]}")

        if not output_path.exists():
            raise HTTPException(500, "Downloaded file not found")

        # Get video info for duration/dimensions
        duration = None
        width = None
        height = None

        if request.format == "video":
            import cv2

            cap = cv2.VideoCapture(str(output_path))
            if cap.isOpened():
                fps = cap.get(cv2.CAP_PROP_FPS) or 24
                frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
                duration = frame_count / fps if fps > 0 else None
                width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
                height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
                cap.release()

        logger.info(
            f"✅ YouTube downloaded: {output_path} ({output_path.stat().st_size / 1024 / 1024:.1f} MB)"
        )

        return {
            "path": str(output_path),
            "filename": output_filename,
            "format": request.format,
            "duration": duration,
            "width": width,
            "height": height,
            "size_mb": round(output_path.stat().st_size / 1024 / 1024, 2),
        }

    except subprocess.TimeoutExpired:
        raise HTTPException(408, "Download timeout (max 5 minutes)")
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"YouTube download error: {e}")
        raise HTTPException(500, "Download failed")


# ─────────────────────────────────────────────────────────────────────────────
# Video to Text (Video Captioning) via SmolVLM / local models
# ─────────────────────────────────────────────────────────────────────────────


@app.post("/caption-video")
async def caption_video(
    user: User = Depends(get_current_user),
    file: UploadFile = File(None),
    video_path: str = Form(None),
    model: str = Form("smolvlm"),
    mode: str = Form("detailed"),
    frame_interval: float = Form(1.0),
    max_frames: int = Form(8),
):
    """
    Generate captions/descriptions from video.
    Samples frames and uses vision-language model to describe content.

    Args:
        file: Video file (upload)
        video_path: Path to existing video (e.g., from YouTube download)
        model: smolvlm, cogvlm, llava
        mode: brief, detailed, prompt, timeline
        frame_interval: Seconds between sampled frames
        max_frames: Maximum frames to analyze
    """
    import cv2
    import base64

    logger.info(
        f"🎬 V2T request: model={model}, mode={mode}, frames={max_frames}, video_path={video_path}"
    )

    # Determine video source
    if video_path and Path(video_path).exists():
        # Use existing video (e.g., from YouTube download)
        upload_path = Path(video_path)
        logger.info(f"🎬 Using existing video: {upload_path}")
    elif file:
        # Save uploaded video
        upload_filename = f"v2t_input_{uuid.uuid4().hex[:8]}.mp4"
        upload_path = _safe_child_path(UPLOAD_DIR, upload_filename)

        with open(upload_path, "wb") as f:
            content = await file.read()
            f.write(content)
    else:
        raise HTTPException(400, "Either file upload or video_path is required")

    try:
        # Extract frames using OpenCV
        cap = cv2.VideoCapture(str(upload_path))
        fps = cap.get(cv2.CAP_PROP_FPS) or 24
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        duration = frame_count / fps

        # Calculate frame indices to sample
        frame_step = int(fps * frame_interval)
        sampled_frames = []
        frame_times = []

        frame_idx = 0
        while len(sampled_frames) < max_frames and frame_idx < frame_count:
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
            ret, frame = cap.read()
            if ret:
                # Resize for efficiency
                h, w = frame.shape[:2]
                max_dim = 512
                if max(h, w) > max_dim:
                    scale = max_dim / max(h, w)
                    frame = cv2.resize(frame, (int(w * scale), int(h * scale)))

                # Convert to base64 for API
                _, buffer = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 85])
                frame_b64 = base64.b64encode(buffer).decode("utf-8")
                sampled_frames.append(frame_b64)
                frame_times.append(round(frame_idx / fps, 1))

            frame_idx += frame_step

        cap.release()
        logger.info(
            f"📸 Extracted {len(sampled_frames)} frames from {duration:.1f}s video"
        )

        # For now, use placeholder/template-based captioning
        # TODO: Integrate SmolVLM or other vision models via transformers or ComfyUI

        # Template-based response
        if mode == "brief":
            caption = f"A video clip lasting {duration:.1f} seconds with {len(sampled_frames)} key frames analyzed."
        elif mode == "detailed":
            caption = f"""Video Analysis:
- Duration: {duration:.1f} seconds
- Resolution: Original video uploaded
- Frames analyzed: {len(sampled_frames)}
- Frame times: {", ".join([f"{t}s" for t in frame_times])}

Note: For AI-powered descriptions, configure SmolVLM or CogVLM integration.
This video appears to contain visual content that could be further analyzed with a vision-language model."""
        elif mode == "prompt":
            caption = f"cinematic video, {duration:.0f} second clip, dynamic motion, high quality footage"
        else:
            caption = f"Video with {len(sampled_frames)} analyzed frames over {duration:.1f}s duration"

        # Timeline mode
        timeline = None
        if mode == "timeline":
            timeline = [
                {"time": t, "description": f"Frame at {t}s - visual content"}
                for t in frame_times
            ]

        return {
            "caption": caption,
            "description": caption,
            "model": model,
            "mode": mode,
            "duration": duration,
            "frames_analyzed": len(sampled_frames),
            "timeline": timeline,
            "prompt": f"video footage, {duration:.0f}s duration, cinematic quality"
            if mode == "prompt"
            else None,
            "note": "Install transformers with SmolVLM for AI-powered video captioning",
        }

    except Exception as e:
        logger.error(f"❌ V2T error: {e}")
        raise HTTPException(status_code=500, detail="Video analysis failed")


# ─────────────────────────────────────────────────────────────────────────────
# Audio Generation (TTS, Music, SFX) via ComfyUI
# ─────────────────────────────────────────────────────────────────────────────

# Voice presets mapping to ChatterBox settings
VOICE_PRESETS = {
    "alloy": {"language": "English", "exaggeration": 0.4, "temperature": 0.7},
    "echo": {"language": "English", "exaggeration": 0.6, "temperature": 0.9},
    "fable": {"language": "English", "exaggeration": 0.8, "temperature": 1.0},
    "onyx": {"language": "English", "exaggeration": 0.3, "temperature": 0.6},
    "nova": {"language": "English", "exaggeration": 0.5, "temperature": 0.8},
    "shimmer": {"language": "English", "exaggeration": 0.35, "temperature": 0.75},
}


@app.post("/generate-audio")
async def generate_audio(
    text: str = Form(...),
    mode: str = Form("tts"),
    voice: str = Form("nova"),
    style: str = Form("cinematic"),
    duration: int = Form(10),
    speed: float = Form(1.0),
    pitch: float = Form(1.0),
    user: User = Depends(get_current_user),  # Require authenticated user
):
    """Generate audio from text (TTS, music, or SFX) via ComfyUI (V2 thin wrapper)"""
    from src.backend.generation.v1_compat import dispatch_v1
    from src.backend.generation.types import Operation, MediaType

    return await dispatch_v1(
        form=dict(
            text=text,
            mode=mode,
            voice=voice,
            style=style,
            duration=duration,
            speed=speed,
            pitch=pitch,
        ),
        files={},
        operation=Operation.GENERATE,
        target_type=MediaType.AUDIO,
        adapter_hint="local-mmaudio",
        user=user,
        register_job_settings={
            "job_type": "audio",
        },
    )


# ─────────────────────────────────────────────────────────────────────────────
# Voice Cloning (F5-TTS) via ComfyUI
# ─────────────────────────────────────────────────────────────────────────────


class VoiceCloneRequest(BaseModel):
    voice_sample_path: str
    text: str
    model: str = "F5v1"
    speed: float = 1.0


@app.post("/voice-clone")
async def voice_clone(
    request: VoiceCloneRequest, user: User = Depends(get_current_user)
):
    """
    Clone a voice using F5-TTS.

    Args:
        voice_sample_path: Path to uploaded voice sample (5-30 seconds recommended)
        text: Text to speak in the cloned voice
        model: F5-TTS model (F5v1, F5, F5-DE, F5-FR, F5-ES, F5-IT, F5-JP, E2)
        speed: Speed multiplier (>1.0 slower, <1.0 faster)
    """
    import random

    logger.info(
        f"🎤 Voice clone request: model={request.model}, text={request.text[:50]}..."
    )

    client = get_comfyui_client()
    output_id = uuid.uuid4().hex[:8]

    # Resolve voice sample path
    voice_path = _find_existing_media_path(request.voice_sample_path)

    # Check if file exists
    if not voice_path or not Path(voice_path).exists():
        raise HTTPException(400, "Voice sample not found")

    try:
        # Map model to model_type
        model_type_map = {
            "F5v1": "F5TTS_v1_Base",
            "F5": "F5TTS_Base",
            "F5-DE": "F5TTS_Base",
            "F5-FR": "F5TTS_Base",
            "F5-ES": "F5TTS_Base",
            "F5-IT": "F5TTS_Base",
            "F5-JP": "F5TTS_Base",
            "F5-TH": "F5TTS_Base",
            "F5-HI": "F5TTS_Base",
            "E2": "E2TTS_Base",
        }

        workflow = {
            "1": {
                "class_type": "F5TTSAudio",
                "inputs": {
                    "sample": voice_path,
                    "speech": request.text,
                    "seed": random.randint(0, 2**32 - 1),
                    "model": request.model,
                    "vocoder": "auto",
                    "speed": request.speed,
                    "model_type": model_type_map.get(request.model, "F5TTS_Base"),
                },
            },
            "2": {
                "class_type": "SaveAudio",
                "inputs": {"audio": ["1", 0], "filename_prefix": f"clone_{output_id}"},
            },
        }

        logger.info(f"🎤 F5-TTS workflow: model={request.model}, sample={voice_path}")
        prompt_id = client.queue_prompt(workflow)

        return {
            "status": "queued",
            "prompt_id": prompt_id,
            "model": request.model,
            "text_preview": request.text[:100]
            + ("..." if len(request.text) > 100 else ""),
        }

    except Exception as e:
        logger.error(f"❌ Voice clone error: {e}")
        raise HTTPException(status_code=500, detail="Voice clone failed")


# ─────────────────────────────────────────────────────────────────────────────
# Lip Sync (LatentSyncNode via ComfyUI)
# ─────────────────────────────────────────────────────────────────────────────


class LipSyncRequest(BaseModel):
    video_path: str
    audio_path: str
    lips_expression: float = 1.5
    inference_steps: int = 20
    seed: int = -1


@app.post("/lip-sync")
async def generate_lip_sync(
    request: LipSyncRequest, user: User = Depends(get_current_user)
):
    """Generate lip-synced video using LatentSyncNode via ComfyUI."""
    import random

    logger.info(
        f"🎬 Lip sync request: video={request.video_path}, audio={request.audio_path}"
    )

    # Verify files exist
    if not os.path.exists(request.video_path):
        raise HTTPException(
            status_code=400, detail=f"Video file not found: {request.video_path}"
        )
    if not os.path.exists(request.audio_path):
        raise HTTPException(
            status_code=400, detail=f"Audio file not found: {request.audio_path}"
        )

    # Generate seed if not provided
    seed = request.seed if request.seed >= 0 else random.randint(0, 2147483647)

    try:
        # Build ComfyUI workflow for lip sync
        workflow = {
            "1": {
                "class_type": "VHS_LoadVideo",
                "inputs": {
                    "video": request.video_path,
                    "force_rate": 25,
                    "force_size": "Disabled",
                    "custom_width": 512,
                    "custom_height": 512,
                    "frame_load_cap": 0,
                    "skip_first_frames": 0,
                    "select_every_nth": 1,
                },
            },
            "2": {"class_type": "LoadAudio", "inputs": {"audio": request.audio_path}},
            "3": {
                "class_type": "LatentSyncNode",
                "inputs": {
                    "images": ["1", 0],
                    "audio": ["2", 0],
                    "seed": seed,
                    "lips_expression": request.lips_expression,
                    "inference_steps": request.inference_steps,
                },
            },
            "4": {
                "class_type": "VHS_VideoCombine",
                "inputs": {
                    "images": ["3", 0],
                    "audio": ["2", 0],
                    "frame_rate": 25,
                    "loop_count": 0,
                    "filename_prefix": "lip_sync",
                    "format": "video/h264-mp4",
                    "pingpong": False,
                    "save_output": True,
                },
            },
        }

        # Submit to ComfyUI
        comfyui = get_comfyui_client()
        prompt_id = comfyui.queue_prompt(workflow)

        logger.info(f"✅ Lip sync job submitted: {prompt_id}")

        return {
            "success": True,
            "prompt_id": prompt_id,
            "seed": seed,
            "lips_expression": request.lips_expression,
            "inference_steps": request.inference_steps,
        }

    except Exception as e:
        logger.error(f"❌ Lip sync error: {e}")
        raise HTTPException(status_code=500, detail="Lip sync failed")


# ─────────────────────────────────────────────────────────────────────────────
# Image-to-Image (I2I) via ComfyUI — Enhanced Pipeline
# Supports: IP-Adapter FaceID, FaceDetailer, Face Restore (GFPGAN)
# ─────────────────────────────────────────────────────────────────────────────

# Available I2I quality presets
I2I_PRESETS = {
    "fast": {
        "steps": 15,
        "cfg": 7.0,
        "sampler": "dpmpp_2m",
        "scheduler": "karras",
        "face_id": False,
        "face_detailer": False,
        "face_restore": False,
        "description": "Quick transform, no face processing",
    },
    "balanced": {
        "steps": 25,
        "cfg": 7.0,
        "sampler": "dpmpp_2m",
        "scheduler": "karras",
        "face_id": False,
        "face_detailer": True,
        "face_restore": True,
        "description": "Good quality with face refinement",
    },
    "face_preserve": {
        "steps": 30,
        "cfg": 7.5,
        "sampler": "dpmpp_2m_sde",
        "scheduler": "karras",
        "face_id": True,
        "face_detailer": True,
        "face_restore": True,
        "description": "Best for keeping faces consistent",
    },
    "custom": {
        "description": "Manual settings",
    },
}


@app.get("/i2i/presets")
def list_i2i_presets():
    """List available I2I quality presets."""
    return {"presets": I2I_PRESETS}


@app.post("/generate-i2i")
async def generate_i2i(
    file: UploadFile = File(...),
    prompt: str = Form(...),
    negative_prompt: str = Form(
        "ugly, deformed, blurry, low quality, bad anatomy, watermark"
    ),
    denoise: float = Form(0.7),
    checkpoint: str = Form(None),
    steps: int = Form(25),
    cfg: float = Form(7.5),
    seed: int = Form(-1),
    sampler_name: str = Form("dpmpp_2m"),
    scheduler: str = Form("karras"),
    preset: str = Form("custom"),
    face_id: bool = Form(False),
    face_detailer: bool = Form(False),
    face_restore: bool = Form(False),
    face_id_weight: float = Form(0.85),
    user: User = Depends(get_current_user),
):
    """Enhanced Image-to-Image generation via ComfyUI (V2 thin wrapper)"""
    from src.backend.generation.v1_compat import dispatch_v1
    from src.backend.generation.types import Operation, MediaType

    return await dispatch_v1(
        form=dict(
            prompt=prompt,
            negative_prompt=negative_prompt,
            denoise=denoise,
            checkpoint=checkpoint,
            steps=steps,
            cfg=cfg,
            seed=seed,
            sampler_name=sampler_name,
            scheduler=scheduler,
            preset=preset,
            face_id=face_id,
            face_detailer=face_detailer,
            face_restore=face_restore,
            face_id_weight=face_id_weight,
        ),
        files={"file": file},
        operation=Operation.TRANSFORM,
        target_type=MediaType.IMAGE,
        adapter_hint="local-i2i-transform",
        user=user,
        register_job_settings={
            "job_type": "i2i",
        },
    )


# ─────────────────────────────────────────────────────────────────────────────
# I2I Edit (Instruction-Based Image Editing) — RunPod Only
# ─────────────────────────────────────────────────────────────────────────────


@app.post("/generate-cloud-i2i-edit")
async def generate_i2i_edit(
    file: UploadFile = File(...),
    instruction: str = Form(
        ..., description="Edit instruction (e.g. 'remove the background')"
    ),
    negative_prompt: str = Form("", description="What to avoid"),
    edit_model: str = Form("default", description="Qwen model variant"),
    width: int = Form(1024, description="Output width (multiple of 16, 512-2048)"),
    height: int = Form(1024, description="Output height (multiple of 16, 512-2048)"),
    steps: int = Form(40, description="Sampling steps (40 normal, 4 lightning)"),
    cfg: float = Form(4.0, description="CFG guidance (4.0 normal, 1.0 lightning)"),
    seed: int = Form(-1, description="Random seed (-1 for random)"),
    lightning: bool = Form(
        False, description="Use Lightning LoRA for fast 4-step generation"
    ),
    lora_configs: str = Form(
        "[]", description="JSON array of {name, strength} LoRA configs"
    ),
    user: User = Depends(get_current_user),
):
    """I2I Edit 2511 — instruction-based image editing via RunPod (V2 thin wrapper)"""
    from src.backend.generation.v1_compat import dispatch_v1
    from src.backend.generation.types import Operation, MediaType

    return await dispatch_v1(
        form=dict(
            instruction=instruction,
            negative_prompt=negative_prompt,
            edit_model=edit_model,
            width=width,
            height=height,
            steps=steps,
            cfg=cfg,
            seed=seed,
            lightning=lightning,
            lora_configs=lora_configs,
        ),
        files={"file": file},
        operation=Operation.TRANSFORM,
        target_type=MediaType.IMAGE,
        adapter_hint="cloud-i2i-edit",
        user=user,
        register_job_settings={
            "job_type": "i2i_edit",
        },
        v1_format="cloud",
    )


# ─────────────────────────────────────────────────────────────────────────────
# Image Upscaling via ComfyUI
# ─────────────────────────────────────────────────────────────────────────────

UPSCALE_MODELS = [
    "RealESRGAN_x4plus.pth",
    "RealESRGAN_x4plus_anime_6B.pth",
    "4x-UltraSharp.pth",
    "4x_foolhardy_Remacri.pth",
]

# Credit costs for upscale operations
UPSCALE_CREDITS = {
    "image_esrgan": 5,  # Quick per-frame AI upscale
    "video_lanczos": 5,  # Fast interpolation (no GPU)
    "video_bicubic": 5,  # Fast interpolation (no GPU)
    "video_esrgan": 15,  # AI per-frame upscale
}


@app.get("/upscale/models")
def list_upscale_models():
    """List available upscale models and quality presets"""
    return {
        "models": UPSCALE_MODELS,
        "presets": {
            "fast": {
                "method": "lanczos",
                "description": "Lanczos interpolation — instant, no GPU",
                "credits": 5,
            },
            "balanced": {
                "method": "realesrgan",
                "description": "RealESRGAN 4x — AI per-frame upscale",
                "credits": 15,
            },
        },
    }


@app.post("/upscale")
async def upscale_image(
    file: UploadFile = File(...),
    model: str = Form("RealESRGAN_x4plus.pth"),
    scale: int = Form(4),
    face_enhance: bool = Form(False),
    user: User = Depends(get_current_user),
):
    """Upscale image using Real-ESRGAN via ComfyUI (V2 thin wrapper)"""
    from src.backend.generation.v1_compat import dispatch_v1
    from src.backend.generation.types import Operation, MediaType

    return await dispatch_v1(
        form=dict(
            model=model,
            scale=scale,
            face_enhance=face_enhance,
        ),
        files={"file": file},
        operation=Operation.UPSCALE,
        target_type=MediaType.IMAGE,
        adapter_hint="local-upscale-image",
        user=user,
        register_job_settings={
            "job_type": "upscale_image",
        },
    )


# ─────────────────────────────────────────────────────────────────────────────
# Video Upscaling
# ─────────────────────────────────────────────────────────────────────────────


@app.post("/upscale-video")
async def upscale_video(
    file: UploadFile = File(...),
    model: str = Form("lanczos"),
    scale: float = Form(2.0),
    preset: str = Form(
        "", description="Quality preset: fast, balanced (overrides model)"
    ),
    user: User = Depends(get_current_user),
):
    """Upscale video using various methods (V2 thin wrapper)"""
    from src.backend.generation.v1_compat import dispatch_v1
    from src.backend.generation.types import Operation, MediaType

    return await dispatch_v1(
        form=dict(
            model=model,
            scale=scale,
            preset=preset,
        ),
        files={"file": file},
        operation=Operation.UPSCALE,
        target_type=MediaType.VIDEO,
        adapter_hint="local-upscale-video",
        user=user,
        register_job_settings={
            "job_type": "upscale_video",
        },
    )


# ─────────────────────────────────────────────────────────────────────────────
# Frame Interpolation
# ─────────────────────────────────────────────────────────────────────────────


@app.post("/interpolate-video")
async def interpolate_video(
    user: User = Depends(get_current_user),
    file: UploadFile = File(...),
    model: str = Form("rife"),
    mode: str = Form("fps"),
    target_fps: int = Form(60),
    multiplier: float = Form(2.0),
):
    """
    Frame interpolation for smooth video (RIFE/FILM).

    Args:
        file: Source video
        model: Interpolation model (rife, film)
        mode: fps (increase framerate) or slowmo (slow motion)
        target_fps: Target FPS for fps mode
        multiplier: Frame multiplier (2x, 4x, etc.)

    Note: Optical flow visualization is not yet implemented.
    """
    logger.info(
        f"⚡ Frame interpolation request: model={model}, mode={mode}, target_fps={target_fps}, multiplier={multiplier}x"
    )

    client = get_comfyui_client()
    if not client or not client.is_available():
        raise HTTPException(status_code=503, detail="ComfyUI backend not available")

    # Save uploaded video
    upload_filename = f"interpolate_input_{uuid.uuid4().hex[:8]}.mp4"
    upload_path = _safe_child_path(UPLOAD_DIR, upload_filename)

    try:
        with open(upload_path, "wb") as f:
            content = await file.read()
            f.write(content)

        # Upload to ComfyUI
        comfyui_filename = client.upload_video(str(upload_path))
        if not comfyui_filename:
            raise HTTPException(
                status_code=500, detail="Failed to upload video to ComfyUI"
            )

        logger.info(f"📤 Uploaded video to ComfyUI: {comfyui_filename}")

        # Build frame interpolation workflow matching the JSON template
        # Flow: VHS_LoadVideo → RIFE VFI (model) → VFI (apply) → VHS_VideoCombine
        # The RIFE VFI node loads the model, VFI node applies interpolation

        # Select correct checkpoint based on model
        if model == "rife":
            ckpt_name = "rife47.pth"
        elif model == "film":
            ckpt_name = "film_net_fp32.pt"  # May not be installed
        else:
            ckpt_name = "rife47.pth"

        workflow = {
            "1": {
                "inputs": {
                    "video": comfyui_filename,
                    "force_rate": 0,
                    "force_size": "Disabled",
                    "custom_width": 512,
                    "custom_height": 512,
                    "frame_load_cap": 0,
                    "skip_first_frames": 0,
                    "select_every_nth": 1,
                },
                "class_type": "VHS_LoadVideo",
            },
            "2": {
                "inputs": {
                    "ckpt_name": ckpt_name,
                    "clear_cache_after_n_frames": 10,
                    "multiplier": int(multiplier),
                    "fast_mode": True,
                    "ensemble": True,
                    "scale_factor": 1.0,
                },
                "class_type": "RIFE VFI",
            },
            "3": {
                "inputs": {
                    "frames": ["1", 0],  # From VHS_LoadVideo
                    "interpolation": ["2", 0],  # From RIFE VFI
                    "optional_interpolation_states": ["2", 1],
                },
                "class_type": "VFI",
            },
            "4": {
                "inputs": {
                    "frame_rate": target_fps if mode == "fps" else 30,
                    "loop_count": 0,
                    "filename_prefix": "oelala_interpolated",
                    "format": "video/h264-mp4",
                    "pix_fmt": "yuv420p",
                    "crf": 19,
                    "save_metadata": True,
                    "pingpong": False,
                    "save_output": True,
                    "images": ["3", 0],  # Connect to VFI output
                },
                "class_type": "VHS_VideoCombine",
            },
        }

        prompt_id = client.queue_prompt(workflow)
        if not prompt_id:
            raise HTTPException(
                status_code=500, detail="Failed to queue interpolation workflow"
            )

        return {
            "status": "queued",
            "prompt_id": prompt_id,
            "meta": {
                "model": model,
                "mode": mode,
                "target_fps": target_fps,
                "multiplier": multiplier,
                "source_video": comfyui_filename,
            },
        }

    except Exception as e:
        logger.error(f"❌ Interpolation error: {e}")
        raise HTTPException(status_code=500, detail="Interpolation failed")


# ─────────────────────────────────────────────────────────────────────────────
# Video-to-Video Style Transfer via ComfyUI
# ─────────────────────────────────────────────────────────────────────────────


@app.post("/generate-v2v")
async def generate_v2v(
    file: UploadFile = File(...),
    prompt: str = Form(...),
    negative_prompt: str = Form("blurry, low quality, distorted, watermark"),
    denoise: float = Form(0.5),
    fps: int = Form(8),
    max_frames: int = Form(32),
    steps: int = Form(20),
    cfg: float = Form(7.5),
    seed: int = Form(-1),
    user: User = Depends(get_current_user),  # Require authenticated user
):
    """Video-to-Video style transfer via ComfyUI (V2 thin wrapper)"""
    from src.backend.generation.v1_compat import dispatch_v1
    from src.backend.generation.types import Operation, MediaType

    return await dispatch_v1(
        form=dict(
            prompt=prompt,
            negative_prompt=negative_prompt,
            denoise=denoise,
            fps=fps,
            max_frames=max_frames,
            steps=steps,
            cfg=cfg,
            seed=seed,
        ),
        files={"file": file},
        operation=Operation.TRANSFORM,
        target_type=MediaType.VIDEO,
        adapter_hint="local-v2v",
        user=user,
        register_job_settings={
            "job_type": "v2v",
        },
    )


@app.get("/videos/{filename}")
async def get_video(filename: str, request: Request):
    """Download generated video file via MinIO proxy."""
    safe_filename = _safe_filename(filename)
    try:
        return _storage_proxy_response("generated", safe_filename, request)
    except HTTPException:
        pass
    # Fallback to local OUTPUT_DIR
    file_path = _safe_child_path(OUTPUT_DIR, safe_filename)
    if not file_path.exists():
        raise HTTPException(status_code=404, detail="Video file not found")
    return FileResponse(path=file_path, media_type="video/mp4", filename=safe_filename)


@app.get("/images/{filename}")
async def get_image(filename: str):
    """Download uploaded image file"""
    safe_filename = _safe_filename(filename)
    file_path = _safe_child_path(UPLOAD_DIR, safe_filename)

    if not file_path.exists():
        raise HTTPException(status_code=404, detail="Image file not found")

    return FileResponse(path=file_path, media_type="image/jpeg", filename=safe_filename)


@app.get("/list-videos")
async def list_videos(user: User = Depends(get_current_user)):
    """List all generated videos from MinIO (admin only)."""
    if not await check_admin(user):
        raise HTTPException(status_code=403, detail="Admin access required")

    videos = []

    try:
        storage = get_storage_client()
        # List generated bucket from storage
        for obj in storage.list("generated"):
            key = obj.get("key", "")
            if key.endswith(".mp4"):
                videos.append(
                    {
                        "filename": key.split("/")[-1],
                        "size": obj.get("size", 0),
                        "created": obj.get("modified", ""),
                        "mtime": 0,
                        "url": f"/media/generated/{key}",
                    }
                )
        # Also list ComfyUI local output bucket
        for obj in storage.list("comfyui-local"):
            key = obj.get("key", "")
            if key.endswith(".mp4"):
                videos.append(
                    {
                        "filename": key.split("/")[-1],
                        "size": obj.get("size", 0),
                        "created": obj.get("modified", ""),
                        "mtime": 0,
                        "url": f"/comfyui/output/{key.split('/')[-1]}",
                    }
                )
    except Exception as e:
        logger.warning(f"⚠️ Storage list failed, falling back to local scan: {e}")
        # Fallback to local scan
        for file_path in OUTPUT_DIR.glob("*.mp4"):
            stat = file_path.stat()
            videos.append(
                {
                    "filename": file_path.name,
                    "size": stat.st_size,
                    "created": datetime.fromtimestamp(stat.st_ctime).isoformat(),
                    "mtime": stat.st_mtime,
                    "url": f"/videos/{file_path.name}",
                }
            )

    videos.sort(key=lambda v: v.get("created", ""), reverse=True)
    return {"videos": videos, "count": len(videos)}


@app.post("/train-lora")
async def train_lora_model(
    user: User = Depends(get_current_user),
    files: List[UploadFile] = File(...),
    model_name: str = Form("", description="Name for the trained model"),
    num_epochs: int = Form(10, description="Number of training epochs"),
    learning_rate: float = Form(1e-4, description="Learning rate"),
):
    """
    Train LoRA adapter on multiple uploaded images for consistent avatar generation.
    Note: LoRA training is not yet implemented via ComfyUI.
    This endpoint saves the images and creates a placeholder for future training.
    """
    # Validate files
    if len(files) < 2:
        raise HTTPException(
            status_code=400, detail="At least 2 images required for LoRA training"
        )

    for file in files:
        if not file.content_type.startswith("image/"):
            raise HTTPException(
                status_code=400, detail=f"File {file.filename} must be an image"
            )

    # Generate unique training ID
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    training_id = f"lora_{timestamp}"

    # Create training directory
    training_dir = _safe_child_path(UPLOAD_DIR, training_id)
    training_dir.mkdir(exist_ok=True)

    # Save uploaded files
    image_paths = []
    for i, file in enumerate(files):
        input_filename = _safe_filename(f"train_{i:03d}_{file.filename}")
        input_path = _safe_child_path(training_dir, input_filename)
        await _save_upload(file, input_path)
        image_paths.append(str(input_path))

    # Generate output name
    if not model_name:
        model_name = f"lora_model_{timestamp}"

    output_dir = OUTPUT_DIR / model_name
    output_dir.mkdir(parents=True, exist_ok=True)

    # Create placeholder artifact (LoRA training not yet ComfyUI-integrated)
    placeholder = {
        "note": "LoRA training placeholder - ComfyUI integration coming soon",
        "image_count": len(image_paths),
        "training_id": training_id,
        "model_name": model_name,
        "num_epochs": num_epochs,
        "learning_rate": learning_rate,
        "image_paths": image_paths,
        "timestamp": datetime.utcnow().isoformat() + "Z",
    }
    placeholder_path = output_dir / "lora_config.json"
    with open(placeholder_path, "w") as fh:
        json.dump(placeholder, fh, indent=2)

    logger.info(
        f"📋 LoRA training placeholder created: {training_id} with {len(image_paths)} images"
    )

    return {
        "success": True,
        "message": "LoRA training data saved (full training coming soon)",
        "training_id": training_id,
        "lora_path": str(placeholder_path),
        "num_images": len(image_paths),
        "num_epochs": num_epochs,
        "learning_rate": learning_rate,
        "model_name": model_name,
        "status": "placeholder",
        "timestamp": timestamp,
    }


@app.post("/train-lora-placeholder")
async def train_lora_placeholder(
    user: User = Depends(get_current_user),
    files: List[UploadFile] = File(...),
    model_name: str = Form("", description="Name for the trained model"),
):
    """
    Create a LoRA placeholder artifact from uploaded images. This endpoint does not require the model stack.
    """
    # Validate files
    if len(files) < 1:
        raise HTTPException(
            status_code=400, detail="At least 1 image required to create placeholder"
        )

    for file in files:
        ct = getattr(file, "content_type", None)
        logger.info(f"Placeholder upload file: {file.filename}, content_type={ct}")
        if ct and ct.startswith("image/"):
            continue
        # If content_type missing, do a lightweight filename-based check
        ext = os.path.splitext(file.filename)[1].lower()
        if ext in [".png", ".jpg", ".jpeg", ".webp", ".bmp", ".gif"]:
            continue
        raise HTTPException(
            status_code=400, detail=f"File {file.filename} must be an image"
        )

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    if not model_name:
        model_name = f"lora_placeholder_{timestamp}"

    training_id = f"placeholder_{timestamp}"
    training_dir = _safe_child_path(UPLOAD_DIR, training_id)
    training_dir.mkdir(parents=True, exist_ok=True)

    image_paths = []
    for i, file in enumerate(files):
        input_filename = _safe_filename(f"train_{i:03d}_{file.filename}")
        input_path = _safe_child_path(training_dir, input_filename)
        await _save_upload(file, input_path)
        image_paths.append(str(input_path))

    output_dir = OUTPUT_DIR / model_name
    os.makedirs(output_dir, exist_ok=True)

    placeholder = {
        "note": "This is a placeholder LoRA artifact",
        "training_id": training_id,
        "image_count": len(image_paths),
        "images": [os.path.basename(p) for p in image_paths],
        "timestamp": datetime.utcnow().isoformat() + "Z",
    }

    placeholder_path = output_dir / "lora_placeholder.json"
    with open(placeholder_path, "w") as fh:
        json.dump(placeholder, fh, indent=2)

    return {
        "success": True,
        "lora_path": str(placeholder_path),
        "training_id": training_id,
    }


# ─────────────────────────────────────────────────────────────────────────────
# Inpainting via ComfyUI (canvas-based mask + SDXL)
# ─────────────────────────────────────────────────────────────────────────────

INPAINT_CREDITS = 8  # Per inpaint generation


@app.post("/inpaint")
async def inpaint_image(
    image: UploadFile = File(...),
    mask: UploadFile = File(...),
    prompt: str = Form("high quality, detailed"),
    negative_prompt: str = Form("ugly, blurry, watermark, text, artifacts"),
    model: str = Form(None),
    steps: int = Form(20),
    cfg: float = Form(7.0),
    denoise: float = Form(0.85),
    feathering: int = Form(16),
    seed: int = Form(-1),
    user: User = Depends(get_current_user),
):
    """
    Inpaint masked region of an image using SDXL.

    Upload the source image and a mask image (white = area to regenerate,
    black = keep). The mask is typically drawn on a canvas in the frontend.
    """
    import random

    logger.info(
        f"🎨 Inpaint: prompt={prompt[:50]}..., model={model}, denoise={denoise}"
    )

    # Credit check
    await check_credits(user, INPAINT_CREDITS)

    client = get_comfyui_client()
    if not client or not client.is_available():
        raise HTTPException(status_code=503, detail="ComfyUI backend not available")

    if seed < 0:
        seed = random.randint(0, 2**32 - 1)

    # Validate model exists
    available_models = client.get_models("checkpoints") or []
    if model not in available_models:
        raise HTTPException(
            status_code=400,
            detail=f"Model '{model}' not found. Available: {available_models[:5]}",
        )

    # Save uploaded files
    img_filename = f"inpaint_src_{uuid.uuid4().hex[:8]}.png"
    mask_filename = f"inpaint_mask_{uuid.uuid4().hex[:8]}.png"
    img_path = _safe_child_path(UPLOAD_DIR, img_filename)
    mask_path = _safe_child_path(UPLOAD_DIR, mask_filename)

    try:
        img_content = await image.read()
        with open(img_path, "wb") as f:
            f.write(img_content)

        mask_content = await mask.read()
        with open(mask_path, "wb") as f:
            f.write(mask_content)

        # Upload to ComfyUI
        comfyui_img = client.upload_image(str(img_path))
        comfyui_mask = client.upload_image(str(mask_path))
        if not comfyui_img or not comfyui_mask:
            raise HTTPException(
                status_code=500, detail="Failed to upload files to ComfyUI"
            )

        # Clamp params
        steps = max(1, min(steps, 50))
        cfg = max(1.0, min(cfg, 20.0))
        denoise = max(0.1, min(denoise, 1.0))
        feathering = max(0, min(feathering, 64))

        # Build inpainting workflow using SetLatentNoiseMask approach
        workflow = {
            # Load SDXL checkpoint
            "1": {
                "inputs": {"ckpt_name": model},
                "class_type": "CheckpointLoaderSimple",
            },
            # Load source image
            "2": {
                "inputs": {"image": comfyui_img, "upload": "image"},
                "class_type": "LoadImage",
            },
            # Load mask image
            "3": {
                "inputs": {"image": comfyui_mask, "upload": "image"},
                "class_type": "LoadImage",
            },
            # Convert mask to proper mask format (use red/intensity channel)
            "4": {
                "inputs": {"image": ["3", 0], "method": "intensity"},
                "class_type": "ImageToMask",
            },
            # Grow/feather mask for smooth blending
            "5": {
                "inputs": {
                    "mask": ["4", 0],
                    "expand": feathering,
                    "tapered_corners": True,
                },
                "class_type": "GrowMask",
            },
            # Encode positive prompt
            "6": {
                "inputs": {"text": prompt, "clip": ["1", 1]},
                "class_type": "CLIPTextEncode",
            },
            # Encode negative prompt
            "7": {
                "inputs": {"text": negative_prompt, "clip": ["1", 1]},
                "class_type": "CLIPTextEncode",
            },
            # VAE encode source image
            "8": {
                "inputs": {"pixels": ["2", 0], "vae": ["1", 2]},
                "class_type": "VAEEncode",
            },
            # Apply mask to latent for inpainting
            "9": {
                "inputs": {"samples": ["8", 0], "mask": ["5", 0]},
                "class_type": "SetLatentNoiseMask",
            },
            # KSampler — generates only in masked area
            "10": {
                "inputs": {
                    "seed": seed,
                    "steps": steps,
                    "cfg": cfg,
                    "sampler_name": "dpmpp_2m",
                    "scheduler": "karras",
                    "denoise": denoise,
                    "model": ["1", 0],
                    "positive": ["6", 0],
                    "negative": ["7", 0],
                    "latent_image": ["9", 0],
                },
                "class_type": "KSampler",
            },
            # VAE decode
            "11": {
                "inputs": {"samples": ["10", 0], "vae": ["1", 2]},
                "class_type": "VAEDecode",
            },
            # Save result
            "12": {
                "inputs": {
                    "filename_prefix": "oelala_inpaint",
                    "images": ["11", 0],
                },
                "class_type": "SaveImage",
            },
        }

        prompt_id = client.queue_prompt(workflow)
        if not prompt_id:
            raise HTTPException(
                status_code=500, detail="Failed to queue inpaint workflow"
            )

        # Register job for progress tracking
        client.register_job(
            prompt_id=prompt_id,
            user_id=user.id,
            prompt=prompt,
            settings={"model": model, "steps": steps, "denoise": denoise, "seed": seed},
        )
        if ws_manager and job_queue_manager:
            ws_manager.register_job(prompt_id, user_id=user.id)
            job_queue_manager.register_job(
                prompt_id=prompt_id,
                user_id=user.id,
                job_type="inpaint",
                metadata={"model": model, "denoise": denoise},
            )
            if progress_monitor:
                progress_monitor.register_callback(
                    prompt_id, create_progress_callback(prompt_id)
                )

        # Deduct credits
        await deduct_credits(user, INPAINT_CREDITS, prompt_id, f"Inpaint ({model})")
        logger.info(f"   💰 -{INPAINT_CREDITS} credits for inpaint")

        return {
            "status": "queued",
            "prompt_id": prompt_id,
            "credits_used": INPAINT_CREDITS,
            "meta": {
                "model": model,
                "prompt": prompt,
                "steps": steps,
                "denoise": denoise,
                "seed": seed,
            },
        }

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"❌ Inpaint error: {e}")
        raise HTTPException(status_code=500, detail="Inpaint failed")


# ─────────────────────────────────────────────────────────────────────────────
# Reframe / Outpainting via ComfyUI
# ─────────────────────────────────────────────────────────────────────────────


@app.post("/reframe")
async def reframe_image(
    user: User = Depends(get_current_user),
    image: UploadFile = File(...),
    target_width: int = Form(1280),
    target_height: int = Form(720),
    position: str = Form("center"),
    prompt: str = Form("seamless natural extension, high quality"),
    model: str = Form(None),
    steps: int = Form(25),
    cfg: float = Form(7.0),
    denoise: float = Form(0.85),
    feathering: int = Form(32),
):
    """
    Reframe/outpaint image to new aspect ratio using AI.

    Args:
        image: Source image
        target_width: Desired output width
        target_height: Desired output height
        position: Where to place original (center, top, bottom, left, right, top-left, etc.)
        prompt: What to generate in the extended areas
        model: SDXL checkpoint
        denoise: Strength of generation (higher = more creative)
        feathering: Edge blend in pixels
    """
    import random
    from PIL import Image as PILImage

    logger.info(
        f"🖼️ Reframe: {target_width}x{target_height}, position={position}, prompt={prompt[:50]}..."
    )

    client = get_comfyui_client()
    if not client or not client.is_available():
        raise HTTPException(status_code=503, detail="ComfyUI backend not available")

    seed = random.randint(0, 2**32 - 1)

    # Save uploaded image
    upload_filename = f"reframe_input_{uuid.uuid4().hex[:8]}.png"
    upload_path = _safe_child_path(UPLOAD_DIR, upload_filename)

    try:
        content = await image.read()
        with open(upload_path, "wb") as f:
            f.write(content)

        # Get original image dimensions
        with PILImage.open(upload_path) as img:
            orig_w, orig_h = img.size

        # Calculate scale and position
        scale_w = target_width / orig_w
        scale_h = target_height / orig_h
        scale = min(scale_w, scale_h, 1.0)  # Don't upscale, only downscale if needed

        scaled_w = int(orig_w * scale)
        scaled_h = int(orig_h * scale)

        # Calculate offsets based on position
        if "left" in position:
            offset_x = 0
        elif "right" in position:
            offset_x = target_width - scaled_w
        else:  # center
            offset_x = (target_width - scaled_w) // 2

        if "top" in position:
            offset_y = 0
        elif "bottom" in position:
            offset_y = target_height - scaled_h
        else:  # center
            offset_y = (target_height - scaled_h) // 2

        logger.info(
            f"📐 Original: {orig_w}x{orig_h}, Target: {target_width}x{target_height}, Offset: ({offset_x}, {offset_y})"
        )

        # Upload to ComfyUI
        comfyui_filename = client.upload_image(str(upload_path))
        if not comfyui_filename:
            raise HTTPException(
                status_code=500, detail="Failed to upload image to ComfyUI"
            )

        # Build outpainting workflow
        # This uses InpaintModelConditioning + mask approach
        workflow = {
            # Load model
            "1": {
                "inputs": {"ckpt_name": model},
                "class_type": "CheckpointLoaderSimple",
            },
            # Load source image
            "2": {
                "inputs": {"image": comfyui_filename, "upload": "image"},
                "class_type": "LoadImage",
            },
            # Create empty canvas at target size
            "3": {
                "inputs": {
                    "width": target_width,
                    "height": target_height,
                    "batch_size": 1,
                    "color": 0,
                },
                "class_type": "EmptyImage",
            },
            # Composite source onto canvas at position
            "4": {
                "inputs": {
                    "images": ["2", 0],
                    "destination": ["3", 0],
                    "x": offset_x,
                    "y": offset_y,
                    "resize_source": True if scale < 1.0 else False,
                },
                "class_type": "ImageCompositeMasked",
            },
            # Create mask (white = inpaint area)
            "5": {
                "inputs": {
                    "width": target_width,
                    "height": target_height,
                    "batch_size": 1,
                    "color": 16777215,
                },  # White
                "class_type": "EmptyImage",
            },
            # Cut out original image area from mask (black = keep)
            "6": {
                "inputs": {
                    "images": ["2", 0],
                    "destination": ["5", 0],
                    "x": offset_x,
                    "y": offset_y,
                    "resize_source": True if scale < 1.0 else False,
                },
                "class_type": "ImageCompositeMasked",
            },
            # Convert to mask
            "7": {
                "inputs": {"image": ["6", 0], "method": "intensity"},
                "class_type": "ImageToMask",
            },
            # Grow/feather mask for smooth blending
            "8": {
                "inputs": {
                    "mask": ["7", 0],
                    "expand": feathering,
                    "tapered_corners": True,
                },
                "class_type": "GrowMask",
            },
            # Encode prompts
            "9": {
                "inputs": {"text": prompt, "clip": ["1", 1]},
                "class_type": "CLIPTextEncode",
            },
            "10": {
                "inputs": {
                    "text": "ugly, blurry, watermark, text, logo, artifacts",
                    "clip": ["1", 1],
                },
                "class_type": "CLIPTextEncode",
            },
            # VAE encode composite
            "11": {
                "inputs": {"pixels": ["4", 0], "vae": ["1", 2]},
                "class_type": "VAEEncode",
            },
            # Set masked latent for inpainting
            "12": {
                "inputs": {"samples": ["11", 0], "mask": ["8", 0]},
                "class_type": "SetLatentNoiseMask",
            },
            # KSampler
            "13": {
                "inputs": {
                    "seed": seed,
                    "steps": steps,
                    "cfg": cfg,
                    "sampler_name": "dpmpp_2m",
                    "scheduler": "karras",
                    "denoise": denoise,
                    "model": ["1", 0],
                    "positive": ["9", 0],
                    "negative": ["10", 0],
                    "latent_image": ["12", 0],
                },
                "class_type": "KSampler",
            },
            # VAE decode
            "14": {
                "inputs": {"samples": ["13", 0], "vae": ["1", 2]},
                "class_type": "VAEDecode",
            },
            # Save
            "15": {
                "inputs": {"filename_prefix": "oelala_reframe", "images": ["14", 0]},
                "class_type": "SaveImage",
            },
        }

        prompt_id = client.queue_prompt(workflow)
        if not prompt_id:
            raise HTTPException(
                status_code=500, detail="Failed to queue reframe workflow"
            )

        return {
            "status": "queued",
            "prompt_id": prompt_id,
            "meta": {
                "original_size": f"{orig_w}x{orig_h}",
                "target_size": f"{target_width}x{target_height}",
                "position": position,
                "prompt": prompt,
                "seed": seed,
            },
        }

    except Exception as e:
        logger.error(f"❌ Reframe error: {e}")
        raise HTTPException(status_code=500, detail="Reframe failed")


# ─────────────────────────────────────────────────────────────────────────────
# Face Swap & Face Profiles (insightface-based, direct Python — no ComfyUI)
# ─────────────────────────────────────────────────────────────────────────────


@app.post("/detect-faces")
async def detect_faces_endpoint(
    image: UploadFile = File(...), user: User = Depends(get_current_user)
):
    """
    Detect faces in an image using InsightFace (buffalo_l).
    Returns list of detected faces with bounding boxes and confidence scores.
    """
    logger.info(f"👤 Detecting faces in {image.filename}...")

    if not face_service:
        raise HTTPException(
            status_code=503,
            detail="face_service unavailable (insightface not installed)",
        )

    try:
        content = await image.read()
        faces = await asyncio.get_event_loop().run_in_executor(
            None, face_service.detect_faces, content
        )
        return {"faces": faces, "total": len(faces)}

    except Exception as e:
        logger.error(f"❌ Face detection error: {e}")
        raise HTTPException(status_code=500, detail="Face detection failed")


@app.post("/face-swap")
async def face_swap(
    user: User = Depends(get_current_user),
    target: UploadFile = File(...),
    source: UploadFile = File(...),
    face_indices: str = Form("0"),  # comma-separated e.g. "0,1" or "-1" for all
    enhance: str = Form("none"),  # none (gfpgan requires extra package)
):
    """Face swap: replace face(s) in target image with face from source image (V2 thin wrapper)"""
    from src.backend.generation.v1_compat import dispatch_v1
    from src.backend.generation.types import Operation, MediaType

    return await dispatch_v1(
        form=dict(
            face_indices=face_indices,
            enhance=enhance,
        ),
        files={"target": target, "source": source},
        operation=Operation.TRANSFORM,
        target_type=MediaType.IMAGE,
        adapter_hint="local-faceswap",
        user=user,
        register_job_settings={
            "job_type": "face_swap",
        },
    )


# ─────────────────────────────────────────────────────────────────────────────
# Face Profiles API
# ─────────────────────────────────────────────────────────────────────────────


@app.get("/api/face-profiles")
async def list_face_profiles(user: User = Depends(get_current_user)):
    """List all saved face profiles."""
    if not face_service:
        raise HTTPException(status_code=503, detail="face_service unavailable")
    profiles = face_service.list_face_profiles()
    return {"profiles": profiles, "total": len(profiles)}


@app.get("/api/face-profiles/{profile_id}")
async def get_face_profile(profile_id: str, user: User = Depends(get_current_user)):
    """Get a single face profile by ID."""
    if not face_service:
        raise HTTPException(status_code=503, detail="face_service unavailable")
    profile = face_service.get_face_profile(profile_id)
    if not profile:
        raise HTTPException(status_code=404, detail=f"Profile '{profile_id}' not found")
    return profile


@app.post("/api/face-profiles")
async def create_face_profile(
    user: User = Depends(get_current_user),
    name: str = Form(...),
    description: str = Form(""),
    images: list[UploadFile] = File(...),
):
    """
    Create a new face profile from one or more reference images.

    Extracts and averages face embeddings for stable identity representation.
    Profile can then be used as source for face swap operations.

    Args:
        name: Display name for the profile (e.g. "John Doe")
        description: Optional description
        images: One or more reference photos (JPEG/PNG)
    """
    if not face_service:
        raise HTTPException(status_code=503, detail="face_service unavailable")

    if not images:
        raise HTTPException(
            status_code=400, detail="At least one reference image required"
        )

    logger.info(f"👤 Creating face profile '{name}' from {len(images)} image(s)")

    try:
        image_bytes_list = [await img.read() for img in images]

        profile = await asyncio.get_event_loop().run_in_executor(
            None,
            lambda: face_service.create_face_profile(
                name=name,
                images=image_bytes_list,
                description=description,
            ),
        )
        return profile

    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        logger.error(f"❌ Create face profile error: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail="Failed to create face profile")


@app.delete("/api/face-profiles/{profile_id}")
async def delete_face_profile(profile_id: str, user: User = Depends(get_current_user)):
    """Delete a face profile and all its reference images."""
    if not face_service:
        raise HTTPException(status_code=503, detail="face_service unavailable")
    deleted = face_service.delete_face_profile(profile_id)
    if not deleted:
        raise HTTPException(status_code=404, detail=f"Profile '{profile_id}' not found")
    return {"status": "deleted", "profile_id": profile_id}


@app.post("/face-swap/profile")
async def face_swap_with_profile(
    user: User = Depends(get_current_user),
    target: UploadFile = File(...),
    profile_id: str = Form(...),
    face_indices: str = Form("0"),
):
    """Face swap using a saved face profile as source (V2 thin wrapper)"""
    from src.backend.generation.v1_compat import dispatch_v1
    from src.backend.generation.types import Operation, MediaType

    return await dispatch_v1(
        form=dict(
            profile_id=profile_id,
            face_indices=face_indices,
        ),
        files={"target": target},
        operation=Operation.TRANSFORM,
        target_type=MediaType.IMAGE,
        adapter_hint="local-faceswap",
        user=user,
        register_job_settings={
            "job_type": "face_swap",
        },
    )


# ─────────────────────────────────────────────────────────────────────────────
# Video face swap endpoints
# ─────────────────────────────────────────────────────────────────────────────


@app.post("/face-swap-video")
async def face_swap_video(
    user: User = Depends(get_current_user),
    video: UploadFile = File(..., description="Input video file"),
    source: UploadFile = File(..., description="Source image with reference face"),
    face_indices: str = Form(
        "0", description="Comma-separated face indices or '-1' for all"
    ),
):
    """Apply face swap to every frame of a video (V2 thin wrapper)"""
    from src.backend.generation.v1_compat import dispatch_v1
    from src.backend.generation.types import Operation, MediaType

    return await dispatch_v1(
        form=dict(
            face_indices=face_indices,
        ),
        files={"video": video, "source": source},
        operation=Operation.TRANSFORM,
        target_type=MediaType.VIDEO,
        adapter_hint="local-faceswap-video",
        user=user,
        register_job_settings={
            "job_type": "face_swap_video",
        },
    )


@app.post("/face-swap-video/profile")
async def face_swap_video_with_profile(
    user: User = Depends(get_current_user),
    video: UploadFile = File(..., description="Input video file"),
    profile_id: str = Form(..., description="Saved face profile ID"),
    face_indices: str = Form(
        "0", description="Comma-separated face indices or '-1' for all"
    ),
):
    """Apply face swap to every frame of a video using a saved face profile (V2 thin wrapper)"""
    from src.backend.generation.v1_compat import dispatch_v1
    from src.backend.generation.types import Operation, MediaType

    return await dispatch_v1(
        form=dict(
            profile_id=profile_id,
            face_indices=face_indices,
        ),
        files={"video": video},
        operation=Operation.TRANSFORM,
        target_type=MediaType.VIDEO,
        adapter_hint="local-faceswap-video",
        user=user,
        register_job_settings={
            "job_type": "face_swap_video",
        },
    )


# ─────────────────────────────────────────────────────────────────────────────
# Face LoRA Training endpoints
# ─────────────────────────────────────────────────────────────────────────────


@app.post("/api/face-train")
async def start_face_training(
    user: User = Depends(get_current_user),
    name: str = Form(...),
    description: str = Form(""),
    steps: int = Form(1000),
    images: list[UploadFile] = File(...),
):
    """
    Start a face LoRA training job.

    Trains a Dreambooth-style SDXL LoRA from uploaded face photos.
    Training runs in background; poll /api/face-train/{job_id} for status.

    Args:
        name: Human-readable name (becomes trigger word base, e.g. "John Doe" → ohwx_john_doe)
        description: Optional description
        steps: Number of training steps (500–2000; 1000 is a good default)
        images: 5–20 reference face photos for best results
    """
    if not face_train_service:
        raise HTTPException(status_code=503, detail="face_train_service unavailable")

    if len(images) < 5:
        raise HTTPException(
            status_code=400, detail="Upload at least 5 reference photos"
        )
    if steps < 200 or steps > 3000:
        raise HTTPException(
            status_code=400, detail="Steps must be between 200 and 3000"
        )

    try:
        img_bytes = [await img.read() for img in images]
        job = await asyncio.get_event_loop().run_in_executor(
            None,
            lambda: face_train_service.create_training_job(
                name, img_bytes, description, steps
            ),
        )
        logger.info(f"🎯 Face LoRA training job created: {job['id']} for '{name}'")
        return job
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        logger.error(f"❌ Face training create error: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail="Failed to start face training")


@app.get("/api/face-train")
async def list_face_training_jobs(user: User = Depends(get_current_user)):
    """List all face LoRA training jobs."""
    if not face_train_service:
        raise HTTPException(status_code=503, detail="face_train_service unavailable")
    jobs = face_train_service.list_jobs()
    return {"jobs": jobs, "total": len(jobs)}


@app.get("/api/face-train/loras")
async def list_face_loras():
    """List all successfully trained face LoRAs available for use."""
    if not face_train_service:
        raise HTTPException(status_code=503, detail="face_train_service unavailable")
    loras = face_train_service.list_trained_loras()
    return {"loras": loras, "total": len(loras)}


@app.get("/api/face-train/{job_id}")
async def get_face_training_job(job_id: str):
    """Get status and progress of a specific training job."""
    if not face_train_service:
        raise HTTPException(status_code=503, detail="face_train_service unavailable")
    job = face_train_service.get_job(job_id)
    if not job:
        raise HTTPException(status_code=404, detail=f"Job '{job_id}' not found")
    return job


@app.delete("/api/face-train/{job_id}")
async def cancel_face_training_job(job_id: str, user: User = Depends(get_current_user)):
    """Cancel a pending or running training job."""
    if not face_train_service:
        raise HTTPException(status_code=503, detail="face_train_service unavailable")
    cancelled = face_train_service.cancel_job(job_id)
    if not cancelled:
        raise HTTPException(
            status_code=404, detail=f"Job '{job_id}' not found or already finished"
        )
    return {"status": "cancelled", "job_id": job_id}


@app.post("/api/face-train/{job_id}/retry")
async def retry_face_training_job(job_id: str, user: User = Depends(get_current_user)):
    """Retry a failed or cancelled training job."""
    if not face_train_service:
        raise HTTPException(status_code=503, detail="face_train_service unavailable")
    job = face_train_service.retry_job(job_id)
    if not job:
        raise HTTPException(
            status_code=404,
            detail=f"Job '{job_id}' not found, not failed, or missing config",
        )
    return job


# =============================================================================
# Compute Backend Inventory — admin CRUD
# =============================================================================
# Configure which servers/models can be used for generation (modular compute).
# Reads/writes src/backend/generation/compute_backends.json.

from pydantic import BaseModel as _BaseModel
from typing import List as _List, Literal as _Literal
from pydantic import (
    Field as _Field,
    StringConstraints as _StringConstraints,
    model_validator as _model_validator,
)
from typing import Annotated as _Annotated


class ComputeBackendPayload(_BaseModel):
    """Mutable fields for a compute backend (admin-editable subset)."""

    # Slug-constrained and REQUIRED: id is used as a URL path parameter, so it
    # must be URL-safe (no '/', whitespace, ...) and can never be empty (an empty
    # id would break {backend_id} routing/inventory lookups).
    id: _Annotated[str, _StringConstraints(pattern=r"^[a-z0-9][a-z0-9_-]*$")]
    name: str
    type: _Literal["comfyui", "runpod"] = "comfyui"
    # base_url mirrors the ComputeBackend inventory model: a host may be given
    # with or without an http:// scheme, non-http schemes are rejected, and any
    # explicit port must be numeric/in-range (all enforced below so the admin
    # CRUD returns a proper 422 instead of a 500 later). Runpod backends leave
    # it empty.
    base_url: str = ""
    enabled: bool = True
    model_families: _List[str] = _Field(default_factory=list)
    notes: str = ""

    @_model_validator(mode="after")
    def _validate_by_type(self):
        # A comfyui backend must name a reachable HTTP server; an empty base_url
        # would win resolution for a family but then return no usable client.
        if self.type == "comfyui":
            if not self.base_url:
                raise ValueError("base_url is required for a comfyui backend")
            # ComfyUIClient speaks http/ws (not https/wss), so reject any other
            # explicit scheme the same way ComputeBackend does.
            if "://" in self.base_url and not self.base_url.startswith("http://"):
                raise ValueError("base_url must use http:// for a comfyui backend")
            authority = (
                self.base_url.split("://", 1)[1].split("/")[0]
                if "://" in self.base_url
                else self.base_url.split("/")[0]
            )
            host = authority.split(":")[0]
            # Reject bare "http://" (no host) — _parse_base_url would yield
            # "http://:8188" for it, producing a broken backend.
            if not host:
                raise ValueError("base_url must include a host (e.g. http://host:8188)")
            # An explicit port must be numeric and in range; without this a typo
            # like 'http://host:abc' would fail later as a confusing 500.
            if ":" in authority:
                port = authority.split(":", 1)[1]
                if not port.isdigit() or not (1 <= int(port) <= 65535):
                    raise ValueError(
                        "base_url port must be a number between 1 and 65535"
                    )
        # A runpod backend has no base_url; a URL here is meaningless noise.
        if self.type == "runpod" and self.base_url:
            raise ValueError("base_url must be empty for a runpod backend")
        return self


@app.get("/api/admin/backends")
async def admin_list_backends(user: User = Depends(get_current_user)):
    """List all compute backends (name, url, type, enabled, model_families)."""
    if not await check_admin(user):
        raise HTTPException(status_code=403, detail="Admin access required")
    from src.backend.generation.compute_backends import list_backends

    return {"backends": [b.model_dump(mode="json") for b in list_backends()]}


@app.post("/api/admin/backends")
async def admin_create_backend(
    payload: ComputeBackendPayload, user: User = Depends(get_current_user)
):
    """Create a new compute backend."""
    if not await check_admin(user):
        raise HTTPException(status_code=403, detail="Admin access required")
    from src.backend.generation.compute_backends import (
        ComputeBackend,
        get_backend,
        list_backends,
        save_backends,
    )

    if get_backend(payload.id):
        raise HTTPException(status_code=409, detail=f"backend '{payload.id}' exists")
    backend = ComputeBackend(
        id=payload.id,
        name=payload.name,
        type=payload.type,
        base_url=payload.base_url,
        enabled=payload.enabled,
        model_families=list(payload.model_families),
        notes=payload.notes,
    )
    backends = list_backends() + [backend]
    save_backends(backends)
    return backend.model_dump(mode="json")


@app.put("/api/admin/backends/{backend_id}")
async def admin_update_backend(
    backend_id: str,
    payload: ComputeBackendPayload,
    user: User = Depends(get_current_user),
):
    """Update an existing compute backend."""
    if not await check_admin(user):
        raise HTTPException(status_code=403, detail="Admin access required")
    from src.backend.generation.compute_backends import (
        ComputeBackend,
        get_backend,
        list_backends,
        save_backends,
    )

    if not get_backend(backend_id):
        raise HTTPException(status_code=404, detail=f"backend '{backend_id}' not found")
    if payload.id != backend_id:
        raise HTTPException(status_code=400, detail="id cannot be changed")
    backend = ComputeBackend(
        id=payload.id,
        name=payload.name,
        type=payload.type,
        base_url=payload.base_url,
        enabled=payload.enabled,
        model_families=list(payload.model_families),
        notes=payload.notes,
    )
    backends = [backend if b.id == backend_id else b for b in list_backends()]
    save_backends(backends)
    return backend.model_dump(mode="json")


@app.delete("/api/admin/backends/{backend_id}")
async def admin_delete_backend(backend_id: str, user: User = Depends(get_current_user)):
    """Delete a compute backend."""
    if not await check_admin(user):
        raise HTTPException(status_code=403, detail="Admin access required")
    from src.backend.generation.compute_backends import (
        get_backend,
        list_backends,
        save_backends,
    )

    if not get_backend(backend_id):
        raise HTTPException(status_code=404, detail=f"backend '{backend_id}' not found")
    backends = [b for b in list_backends() if b.id != backend_id]
    save_backends(backends)
    return {"deleted": backend_id}


# =============================================================================
# MiniMax-H3 MULTI-SCENE SEQUENCE
# =============================================================================


def _h3_sequence_scene_request(
    sequence_req: H3SequenceRequest,
    scene: dict,
    images: list[str],
    videos: list[str],
    audios: list[str],
    guide_image: Optional[str] = None,
):
    """Build one regular reference-to-video request for a sequence scene."""
    from src.backend.generation.types import GenerationRequest, MediaType, Operation

    scene_loras = scene.get("loras")
    loras = sequence_req.loras if scene_loras is None else scene_loras
    loras = [
        lora.model_dump(exclude_none=True) if hasattr(lora, "model_dump") else lora
        for lora in loras
    ]

    return GenerationRequest(
        operation=Operation.GENERATE,
        target_type=MediaType.VIDEO,
        prompt=scene["prompt"],
        adapter_hint=sequence_req.adapter_hint,
        input_images=images,
        input_videos=videos,
        input_audios=audios,
        frames=scene["frames"],
        fps=get_h3_config().fps,
        aspect_ratio=sequence_req.aspect_ratio,
        megapixels=sequence_req.megapixels,
        quality_mode=sequence_req.quality_mode,
        steps=sequence_req.steps,
        seed=sequence_req.seed,
        loras=loras,
        model_variant=sequence_req.model_variant,
        guide_image=guide_image,
    )


def _h3_sequence_scene_effective_references(
    sequence_req: Any,
    idx: int,
    images: list[str],
    videos: list[str],
    audios: list[str],
) -> tuple[list[str], list[str], list[str]]:
    """Return the scene's effective references: its override, else the shared set."""
    scene_inputs = getattr(sequence_req, "scenes", None) or []
    scene_input = scene_inputs[idx] if idx < len(scene_inputs) else None
    return resolve_h3_sequence_scene_references(scene_input, images, videos, audios)


def _h3_sequence_settings_from_state(state: dict) -> SimpleNamespace:
    """Rebuild persisted sequence settings, falling back for legacy states."""
    return SimpleNamespace(
        adapter_hint=state.get("adapter_hint") or "minimax-h3-cloud-r2v",
        aspect_ratio=state.get("aspect_ratio", "16:9"),
        megapixels=state.get("megapixels", 0.4),
        quality_mode=state.get("quality_mode", "draft"),
        steps=state.get("steps"),
        seed=state.get("seed", -1),
        loras=state.get("loras", []),
        model_variant=state.get("model_variant"),
        continue_from_previous_frame=bool(
            state.get("continue_from_previous_frame", False)
        ),
    )


def _h3_sequence_estimate_credits(
    sequence_req: H3SequenceRequest,
    scenes: list[dict],
    images: list[str],
    videos: list[str],
    audios: list[str],
) -> int:
    """Total cost of all scenes using the normal adapter cost rules."""
    if _v2_gen_router is None:
        raise RuntimeError("V2 router is not initialized")
    total = 0
    for idx, scene in enumerate(scenes):
        (
            scene_images,
            scene_videos,
            scene_audios,
        ) = _h3_sequence_scene_effective_references(
            sequence_req, idx, images, videos, audios
        )
        scene_req = _h3_sequence_scene_request(
            sequence_req, scene, scene_images, scene_videos, scene_audios
        )
        adapter = _v2_gen_router.resolve_adapter(scene_req)
        validated = _v2_gen_router.validate_controls(scene_req, adapter)
        total += adapter.cost(validated)
    return total


def _h3_sequence_cached_result(
    cache: dict[str, dict], prompt_id: str, user_id: str
) -> Optional[dict]:
    result = cache.get(prompt_id)
    if not result:
        return None
    owner = result.get("user_id")
    if owner and owner != user_id:
        return None
    return result


def _h3_sequence_scene_status(
    prompt_id: str, user_id: str
) -> tuple[str, Optional[dict]]:
    """Return (completed|failed|active|missing, result) without re-polling ComfyUI."""
    for cache in (_local_completed_cache, _cloud_completed_cache):
        result = _h3_sequence_cached_result(cache, prompt_id, user_id)
        if not result:
            continue
        status = result.get("status")
        if status == "completed":
            return "completed", result
        if status == "failed":
            return "failed", result

    tracked = active_jobs.get(prompt_id)
    if tracked:
        owner = tracked.get("user_id")
        if owner and owner != user_id:
            return "missing", None
        tracked_status = str(tracked.get("status") or "").lower()
        if tracked_status in ("failed", "error", "cancelled"):
            return "failed", {
                "error": tracked.get("error") or f"Local scene {tracked_status}"
            }
        if (
            tracked.get("compute_target") == "cloud"
            and tracked.get("_cloud_completed")
            and tracked.get("_cloud_status") in _CLOUD_TERMINAL_FAILURE_STATUSES
        ):
            return "failed", {
                "error": tracked.get("_cloud_error") or "Cloud scene failed"
            }
        return "active", None
    return "missing", None


def _h3_sequence_storage_target(
    storage_path: str, user_id: str
) -> Optional[tuple[str, str]]:
    """Split a MediaService storage path into (bucket, key), enforcing ownership.

    MediaService stores user media at ``users/{user_id}/{type}/{file}``. The
    storage client accepts that compound bucket name and resolves it to the
    real MinIO bucket plus a key prefixed with the user id.
    """
    normalized = str(storage_path).replace("\\", "/").strip("/")
    if not normalized:
        return None
    parts = normalized.split("/", 2)
    if len(parts) >= 3:
        if parts[0] == "users" and parts[1] != user_id:
            raise RuntimeError("Scene video storage path belongs to another user")
        return f"{parts[0]}/{parts[1]}", parts[2]
    if len(parts) == 2:
        return parts[0], parts[1]
    return None


def _h3_sequence_read_scene_bytes(result: dict, user_id: str) -> bytes:
    """Read a completed scene's video from user storage, or local fallback."""
    storage_path = result.get("storage_path")
    if storage_path:
        target = _h3_sequence_storage_target(storage_path, user_id)
        data = None
        if target is None:
            logger.warning(
                f"⚠️ Unsupported scene storage path, trying local output: {storage_path}"
            )
        else:
            try:
                data = get_storage_client().get(*target)
            except Exception as exc:
                logger.warning(
                    f"⚠️ Could not read scene video {storage_path} from storage: {exc}"
                )
        if data:
            return data

    for reference in (result.get("output_video"), result.get("url")):
        if not reference:
            continue
        try:
            local_path = _find_existing_media_path(reference)
        except HTTPException:
            local_path = None
        if local_path:
            return Path(local_path).read_bytes()
    raise RuntimeError("Scene output video is not available for stitching")


def _h3_sequence_fail(
    sequence_id: str, error: str, current_index: Optional[int] = None
) -> None:
    if _h3_sequence_store is None:
        return
    message = str(error)

    def mutate(job):
        job["status"] = "failed"
        job["error"] = message
        for idx, scene in enumerate(job.get("scenes", [])):
            if scene.get("status") not in {"pending", "queued", "running"}:
                continue
            if current_index is None:
                # Failure before the scene loop (or cancellation before the
                # first dispatch): nothing is in flight, so leave no pending
                # scenes behind in a failed sequence.
                scene["status"] = "cancelled"
            elif idx == current_index:
                scene["status"] = "failed"
                scene["error"] = message
            elif idx > current_index:
                scene["status"] = "cancelled"

    try:
        _h3_sequence_store.update(sequence_id, mutator=mutate)
    except Exception as exc:
        logger.warning(f"⚠️ Could not persist failed H3 sequence {sequence_id}: {exc}")


async def _h3_sequence_finalize(sequence_id: str, user: User) -> dict:
    """Download all scene clips, stitch them, and store the final sequence."""
    import tempfile
    from datetime import datetime as _dt

    if _h3_sequence_store is None:
        raise RuntimeError("H3 sequence store is not initialized")
    state = _h3_sequence_store.get(sequence_id)
    if not state:
        raise RuntimeError("H3 sequence state disappeared")

    tempdir = Path(tempfile.mkdtemp(prefix="h3_sequence_"))
    try:
        input_paths: list[Path] = []
        for idx, scene in enumerate(state["scenes"]):
            result = scene.get("result") or {}
            video_bytes = await asyncio.to_thread(
                _h3_sequence_read_scene_bytes, result, user.id
            )
            if not video_bytes:
                raise RuntimeError(f"Scene {idx + 1} video is empty")
            scene_path = tempdir / f"scene_{idx:02d}.mp4"
            await asyncio.to_thread(scene_path.write_bytes, video_bytes)
            input_paths.append(scene_path)

        final_name = (
            f"oelala_h3_sequence_{_dt.now().strftime('%Y%m%d_%H%M%S')}_"
            f"{sequence_id.split('-')[-1][:8]}.mp4"
        )
        output_path = tempdir / final_name
        await asyncio.to_thread(stitch_videos, input_paths, output_path)

        prompt_text = "\n\n".join(
            f"Scene {idx + 1}: {scene['prompt']}"
            for idx, scene in enumerate(state["scenes"])
        )[:4000]
        record = await get_media_service().upload(
            user_id=user.id,
            file_data=output_path,
            filename=final_name,
            generation_type="r2v_sequence",
            prompt=prompt_text,
            model_name="MiniMax-H3 Sequence",
            workflow_id=sequence_id,
            idempotency_key=sequence_id,
        )
        storage_path = record.storage_path
        signed_url = None
        try:
            signed_url = get_signed_media_url(storage_path, expires_in=86400)
        except Exception as exc:
            logger.warning(f"⚠️ Could not sign sequence output {storage_path}: {exc}")
        stable_url = _user_media_url_from_storage_path(storage_path, user.id)
        return {
            "storage_path": storage_path,
            "url": stable_url or signed_url,
            "signed_url": signed_url,
            "filename": final_name,
            "scene_count": len(state["scenes"]),
            "duration_seconds": round(
                sum(float(scene["duration_seconds"]) for scene in state["scenes"]), 2
            ),
            "size_bytes": output_path.stat().st_size,
        }
    finally:
        await asyncio.to_thread(shutil.rmtree, tempdir, ignore_errors=True)


async def _h3_sequence_finalize_with_retry(
    sequence_id: str, user: User, cfg: H3Config
) -> dict:
    """Retry finalize with linear backoff so transient storage errors recover."""
    attempts = max(1, cfg.sequence_finalize_attempts)
    retry_seconds = max(0.0, cfg.sequence_finalize_retry_seconds)
    for attempt in range(1, attempts + 1):
        try:
            return await _h3_sequence_finalize(sequence_id, user)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            if attempt >= attempts:
                raise
            delay = retry_seconds * attempt
            logger.warning(
                f"⚠️ H3 sequence {sequence_id} finalize attempt "
                f"{attempt}/{attempts} failed: {exc}; retrying in {delay}s"
            )
            await asyncio.sleep(delay)
    raise RuntimeError("H3 sequence finalize retry loop exited unexpectedly")


async def _h3_sequence_stitch_and_complete(
    sequence_id: str, user: User, cfg: H3Config
) -> dict:
    """Stitch all scene clips and mark the sequence completed."""

    def mark_stitching(job):
        job["status"] = "stitching"
        job["current_scene"] = None

    _h3_sequence_store.update(sequence_id, mutator=mark_stitching)
    final_result = await _h3_sequence_finalize_with_retry(sequence_id, user, cfg)

    def mark_completed(job):
        job["status"] = "completed"
        job["result"] = final_result
        job["error"] = None
        job["progress"]["completed_scenes"] = len(job["scenes"])
        job["progress"]["completed_duration_seconds"] = job["progress"][
            "total_duration_seconds"
        ]

    _h3_sequence_store.update(sequence_id, mutator=mark_completed)
    return final_result


async def _run_h3_sequence_scene(
    sequence_id: str,
    user: User,
    sequence_req: Any,
    scene: dict,
    idx: int,
    images: list[str],
    videos: list[str],
    audios: list[str],
    *,
    previous_result: Optional[dict],
    cfg: H3Config,
) -> dict:
    """Generate one scene and persist its lifecycle in the sequence store.

    Shared by the full-sequence runner and single-scene regeneration so both
    follow the same state machine, credit accounting and timing rules.
    """
    if _v2_gen_router is None or _h3_sequence_store is None:
        raise RuntimeError("H3 sequence service is not initialized")
    poll_interval = cfg.sequence_poll_interval_seconds
    scene_timeout = cfg.sequence_scene_timeout_seconds
    missing_grace = cfg.sequence_missing_grace_seconds
    scene_started_monotonic = time.monotonic()
    scene_started_at = datetime.now(timezone.utc).isoformat()

    guide_image: Optional[str] = None
    scene_continue = scene.get("continue_from_previous_frame")
    if scene_continue is None:
        scene_continue = sequence_req.continue_from_previous_frame
    if idx > 0 and scene_continue:
        if not previous_result:
            raise RuntimeError(
                f"Scene {idx + 1} cannot continue from the previous "
                "frame: the previous scene has no usable video"
            )
        try:
            previous_bytes = await asyncio.to_thread(
                _h3_sequence_read_scene_bytes, previous_result, user.id
            )
            guide_image = await asyncio.to_thread(
                extract_last_frame_data_url, previous_bytes
            )
        except Exception as exc:
            raise RuntimeError(
                f"Scene {idx + 1} could not continue from the previous "
                f"scene's last frame: {exc}"
            ) from exc

    def mark_queued(
        job,
        _idx=idx,
        _started_at=scene_started_at,
        _guide=bool(guide_image),
    ):
        job["status"] = "running"
        job["current_scene"] = _idx
        scene_state = job["scenes"][_idx]
        scene_state["status"] = "queued"
        scene_state["error"] = None
        scene_state["started_at"] = _started_at
        scene_state["completed_at"] = None
        scene_state["generation_seconds"] = None
        scene_state["guide_from_previous_scene"] = _guide

    _h3_sequence_store.update(sequence_id, mutator=mark_queued)
    scene_req = _h3_sequence_scene_request(
        sequence_req,
        scene,
        images,
        videos,
        audios,
        guide_image=guide_image,
    ).model_copy(update={"user_id": user.id})
    dispatch_result = await _v2_gen_router.dispatch(
        scene_req,
        user,
        check_credits_fn=check_credits,
        deduct_credits_fn=deduct_credits,
    )
    prompt_id = dispatch_result.prompt_id
    credits = int(dispatch_result.credits_used or 0)

    def mark_running(job, _idx=idx, _pid=prompt_id, _credits=credits):
        job["scenes"][_idx]["status"] = "running"
        job["scenes"][_idx]["prompt_id"] = _pid
        # The router deducts credits before returning from dispatch;
        # record them now so a later scene failure still reports the
        # amount that was charged.
        job["credits_used"] = int(job.get("credits_used") or 0) + _credits

    _h3_sequence_store.update(sequence_id, mutator=mark_running)

    deadline = time.monotonic() + scene_timeout
    last_seen = time.monotonic()
    scene_result: Optional[dict] = None
    while True:
        now = time.monotonic()
        if now >= deadline:
            raise RuntimeError(f"Scene {idx + 1} timed out after {scene_timeout}s")
        completion, result = _h3_sequence_scene_status(prompt_id, user.id)
        if completion == "completed":
            scene_result = result
            break
        if completion == "failed":
            raise RuntimeError(
                (result or {}).get("error") or f"Scene {idx + 1} generation failed"
            )
        if completion == "active":
            last_seen = now
        elif completion == "missing" and now - last_seen > missing_grace:
            raise RuntimeError(f"Scene {idx + 1} disappeared from job tracking")
        await asyncio.sleep(poll_interval)

    if not scene_result or not (
        scene_result.get("storage_path")
        or scene_result.get("output_video")
        or scene_result.get("url")
    ):
        raise RuntimeError(f"Scene {idx + 1} produced no usable video")

    def mark_completed(
        job,
        _idx=idx,
        _pid=prompt_id,
        _result=scene_result,
        _started=scene_started_monotonic,
    ):
        scene_state = job["scenes"][_idx]
        scene_state["status"] = "completed"
        scene_state["prompt_id"] = _pid
        scene_state["error"] = None
        scene_state["completed_at"] = datetime.now(timezone.utc).isoformat()
        scene_state["generation_seconds"] = round(time.monotonic() - _started, 2)
        scene_state["result"] = {
            key: _result.get(key)
            for key in (
                "storage_path",
                "url",
                "signed_url",
                "output_video",
            )
            if _result.get(key) is not None
        }
        completed = [
            item for item in job["scenes"] if item.get("status") == "completed"
        ]
        job["progress"]["completed_scenes"] = len(completed)
        job["progress"]["completed_duration_seconds"] = round(
            sum(float(item["duration_seconds"]) for item in completed), 2
        )

    _h3_sequence_store.update(sequence_id, mutator=mark_completed)
    return scene_result


async def _run_h3_sequence(
    sequence_id: str,
    user: User,
    sequence_req: H3SequenceRequest,
    images: list[str],
    videos: list[str],
    audios: list[str],
) -> None:
    """Sequentially generate every scene, then stitch them into one video."""
    current_index: Optional[int] = None
    try:
        if _v2_gen_router is None or _h3_sequence_store is None:
            raise RuntimeError("H3 sequence service is not initialized")
        cfg = get_h3_config()
        state = _h3_sequence_store.get(sequence_id)
        if not state:
            raise RuntimeError("H3 sequence state disappeared")

        previous_result: Optional[dict] = None
        for idx, scene in enumerate(state["scenes"]):
            current_index = idx
            (
                scene_images,
                scene_videos,
                scene_audios,
            ) = _h3_sequence_scene_effective_references(
                sequence_req, idx, images, videos, audios
            )
            previous_result = await _run_h3_sequence_scene(
                sequence_id,
                user,
                sequence_req,
                scene,
                idx,
                scene_images,
                scene_videos,
                scene_audios,
                previous_result=previous_result,
                cfg=cfg,
            )

        await _h3_sequence_stitch_and_complete(sequence_id, user, cfg)
    except asyncio.CancelledError:
        _h3_sequence_fail(sequence_id, "Sequence cancelled", current_index)
        raise
    except Exception as exc:
        logger.error(f"❌ H3 sequence {sequence_id} failed: {exc}", exc_info=True)
        _h3_sequence_fail(sequence_id, str(exc), current_index)
    finally:
        _h3_sequence_tasks.pop(sequence_id, None)


async def _regenerate_h3_sequence_scene(
    sequence_id: str,
    user: User,
    scene_index: int,
    images: list[str],
    videos: list[str],
    audios: list[str],
) -> None:
    """Regenerate one scene of a finished sequence, then re-stitch it."""
    try:
        if _v2_gen_router is None or _h3_sequence_store is None:
            raise RuntimeError("H3 sequence service is not initialized")
        cfg = get_h3_config()
        state = _h3_sequence_store.get(sequence_id)
        if not state:
            raise RuntimeError("H3 sequence state disappeared")
        scenes = state.get("scenes") or []
        if scene_index < 0 or scene_index >= len(scenes):
            raise RuntimeError(f"Scene {scene_index + 1} is not part of the sequence")
        sequence_req = _h3_sequence_settings_from_state(state)
        scene = scenes[scene_index]
        previous_result = (
            scenes[scene_index - 1].get("result") if scene_index > 0 else None
        )
        await _run_h3_sequence_scene(
            sequence_id,
            user,
            sequence_req,
            scene,
            scene_index,
            images,
            videos,
            audios,
            previous_result=previous_result,
            cfg=cfg,
        )
        await _h3_sequence_stitch_and_complete(sequence_id, user, cfg)
    except asyncio.CancelledError:
        _h3_sequence_fail(sequence_id, "Sequence cancelled", scene_index)
        raise
    except Exception as exc:
        logger.error(
            f"❌ H3 sequence {sequence_id} scene {scene_index + 1} "
            f"regeneration failed: {exc}",
            exc_info=True,
        )
        _h3_sequence_fail(sequence_id, str(exc), scene_index)
    finally:
        if _h3_sequence_tasks.get(sequence_id) is asyncio.current_task():
            _h3_sequence_tasks.pop(sequence_id, None)


@app.get("/v2/h3/config")
async def get_h3_public_config():
    """Runtime H3 configuration consumed by the frontend."""
    return get_h3_config().to_public_dict()


@app.post("/v2/h3/sequence")
async def create_h3_sequence(
    request: H3SequenceRequest,
    user: User = Depends(get_current_user),
):
    """Queue a multi-scene H3 reference-to-video sequence."""
    if _v2_gen_router is None or _h3_sequence_store is None:
        raise HTTPException(
            status_code=503, detail="H3 sequence service not initialized"
        )
    try:
        images, videos, audios, scenes = validate_h3_sequence_request(request)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))

    existing = _h3_sequence_store.active_for_user(user.id)
    if existing:
        raise HTTPException(
            status_code=409,
            detail=(f"An H3 sequence is already running: {existing['sequence_id']}"),
        )

    try:
        find_ffmpeg_binary()
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc))

    try:
        estimated_credits = _h3_sequence_estimate_credits(
            request, scenes, images, videos, audios
        )
        await check_credits(user, estimated_credits)
    except HTTPException:
        raise
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except Exception as exc:
        logger.error(f"❌ H3 sequence estimate failed: {exc}", exc_info=True)
        raise HTTPException(
            status_code=500, detail="Could not estimate sequence credits"
        )

    sequence_id = f"h3seq-{uuid.uuid4().hex[:12]}"
    state = new_sequence_state(
        sequence_id=sequence_id,
        user_id=user.id,
        req=request,
        scenes=scenes,
    )
    state["estimated_credits"] = estimated_credits
    existing = _h3_sequence_store.create_if_no_active(state)
    if existing:
        raise HTTPException(
            status_code=409,
            detail=(f"An H3 sequence is already running: {existing['sequence_id']}"),
        )
    task = asyncio.create_task(
        _run_h3_sequence(sequence_id, user, request, images, videos, audios)
    )
    _h3_sequence_tasks[sequence_id] = task
    task.add_done_callback(
        lambda _task, sid=sequence_id: _h3_sequence_tasks.pop(sid, None)
    )
    logger.info(
        f"🎞️ H3 sequence queued: {sequence_id} "
        f"({len(scenes)} scenes, {estimated_credits} credits estimated)"
    )
    return {
        "sequence_id": sequence_id,
        "status": "queued",
        "scene_count": len(scenes),
        "estimated_credits": estimated_credits,
        "continue_from_previous_frame": request.continue_from_previous_frame,
        "eta": sequence_eta(state),
        "scenes": [
            {
                "index": scene["index"],
                "duration_seconds": scene["duration_seconds"],
                "frames": scene["frames"],
            }
            for scene in scenes
        ],
    }


@app.post("/v2/h3/sequence/{sequence_id}/scenes/{scene_index}/regenerate")
async def regenerate_h3_sequence_scene(
    sequence_id: str,
    scene_index: int,
    request: H3SequenceSceneRegenerateRequest,
    user: User = Depends(get_current_user),
):
    """Regenerate a single scene of an existing H3 sequence."""
    if _v2_gen_router is None or _h3_sequence_store is None:
        raise HTTPException(
            status_code=503, detail="H3 sequence service not initialized"
        )
    safe_sequence_id = _safe_external_id(sequence_id, "sequence ID")
    state = _h3_sequence_store.get(safe_sequence_id, user.id)
    if state is None:
        raise HTTPException(status_code=404, detail="H3 sequence not found")
    if state.get("status") in {"queued", "running", "stitching"} or (
        safe_sequence_id in _h3_sequence_tasks
    ):
        raise HTTPException(
            status_code=409,
            detail="H3 sequence is still active; wait for it to finish",
        )

    scenes = state.get("scenes") or []
    if scene_index < 0 or scene_index >= len(scenes):
        raise HTTPException(
            status_code=400,
            detail=f"Scene index {scene_index} is out of range",
        )
    for idx, scene in enumerate(scenes):
        if idx == scene_index:
            continue
        if scene.get("status") != "completed":
            raise HTTPException(
                status_code=409,
                detail=(
                    f"Scene {idx + 1} is not completed; finish all other "
                    "scenes before regenerating this one"
                ),
            )

    try:
        images, videos, audios = normalize_h3_sequence_scene_references(request)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))

    try:
        find_ffmpeg_binary()
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc))

    prompt = request.prompt.strip()
    scene = dict(scenes[scene_index])
    scene["prompt"] = prompt
    sequence_req = _h3_sequence_settings_from_state(state)
    try:
        scene_req = _h3_sequence_scene_request(
            sequence_req, scene, images, videos, audios
        )
        adapter = _v2_gen_router.resolve_adapter(scene_req)
        validated = _v2_gen_router.validate_controls(scene_req, adapter)
        cost = adapter.cost(validated)
        await check_credits(user, cost)
    except HTTPException:
        raise
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except Exception as exc:
        logger.error(
            f"❌ H3 sequence {safe_sequence_id} scene credit estimate failed: {exc}",
            exc_info=True,
        )
        raise HTTPException(status_code=500, detail="Could not estimate scene credits")

    # check_credits awaits I/O; re-check the sequence state and the task map
    # synchronously right before the state transition so two concurrent
    # regenerate requests cannot both spawn a task.
    fresh = _h3_sequence_store.get(safe_sequence_id, user.id)
    if fresh is None:
        raise HTTPException(status_code=404, detail="H3 sequence not found")
    if fresh.get("status") in {"queued", "running", "stitching"} or (
        safe_sequence_id in _h3_sequence_tasks
    ):
        raise HTTPException(
            status_code=409,
            detail="H3 sequence is still active; wait for it to finish",
        )

    def prepare_regeneration(job, _idx=scene_index, _prompt=prompt):
        job["status"] = "running"
        job["current_scene"] = _idx
        job["error"] = None
        scene_state = job["scenes"][_idx]
        scene_state["prompt"] = _prompt
        scene_state["status"] = "queued"
        scene_state["error"] = None
        scene_state["started_at"] = None
        scene_state["completed_at"] = None
        scene_state["generation_seconds"] = None
        completed = [
            item
            for position, item in enumerate(job["scenes"])
            if position != _idx and item.get("status") == "completed"
        ]
        job["progress"]["completed_scenes"] = len(completed)
        job["progress"]["completed_duration_seconds"] = round(
            sum(float(item["duration_seconds"]) for item in completed), 2
        )

    updated = _h3_sequence_store.update(safe_sequence_id, mutator=prepare_regeneration)
    task = asyncio.create_task(
        _regenerate_h3_sequence_scene(
            safe_sequence_id, user, scene_index, images, videos, audios
        )
    )
    _h3_sequence_tasks[safe_sequence_id] = task

    def _drop_regenerate_task(_task, sid=safe_sequence_id):
        if _h3_sequence_tasks.get(sid) is _task:
            _h3_sequence_tasks.pop(sid, None)

    task.add_done_callback(_drop_regenerate_task)
    logger.info(
        f"🎞️ H3 sequence scene queued for regeneration: {safe_sequence_id} "
        f"scene {scene_index + 1} ({cost} credits estimated)"
    )
    return {
        "sequence_id": safe_sequence_id,
        "status": "running",
        "scene_index": scene_index,
        "prompt": prompt,
        "estimated_credits": cost,
        "eta": sequence_eta(updated if updated is not None else state),
    }


@app.get("/v2/h3/sequence/{sequence_id}")
async def get_h3_sequence(
    sequence_id: str,
    user: User = Depends(get_current_user),
):
    """Get the state of an H3 sequence owned by the current user."""
    if _h3_sequence_store is None:
        raise HTTPException(
            status_code=503, detail="H3 sequence service not initialized"
        )
    safe_sequence_id = _safe_external_id(sequence_id, "sequence ID")
    job = _h3_sequence_store.get(safe_sequence_id, user.id)
    if job is None:
        raise HTTPException(status_code=404, detail="H3 sequence not found")
    result = job.get("result")
    storage_path = result.get("storage_path") if isinstance(result, dict) else None
    if storage_path:
        try:
            job = {
                **job,
                "result": {
                    **result,
                    "signed_url": get_signed_media_url(storage_path, expires_in=86400),
                },
            }
        except Exception as exc:
            logger.warning(
                f"⚠️ Could not refresh signed URL for H3 sequence "
                f"{safe_sequence_id}: {exc}"
            )
    job.setdefault("continue_from_previous_frame", False)
    job["eta"] = sequence_eta(job)
    return job


if __name__ == "__main__":
    uvicorn.run("app:app", host="0.0.0.0", port=7998, reload=True, log_level="info")
