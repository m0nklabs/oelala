### Fixed
- Keep ComfyUI and wake-proxy HTTP calls in `/comfyui/queue`, `/comfyui/job/{prompt_id}`, `/health`, `/health/deep` and job cancellation off the FastAPI event loop (`asyncio.to_thread`). A stalled ComfyUI/caretaker proxy can no longer block the single uvicorn worker and stall unrelated requests such as storage-backed media loading.
