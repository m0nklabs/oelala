# Oelala Python SDK

Official Python SDK for the [Oelala](https://oelala.xyz) AI generation API, with synchronous and asynchronous clients for the V2 generation surface.

> **Status:** The real generation API is **V2** (`POST /v2/generate`, `POST /v2/estimate`, `GET /v2/adapters`, `GET /v2/catalog`). `POST /v2/generate` requires a **Supabase JWT bearer token** (`Authorization: Bearer <token>`); `POST /v2/estimate`, `GET /v2/adapters` and `GET /v2/catalog` are public today and need no token. API keys (`oelala_...`, sent as `X-API-Key`) currently authenticate only `GET /api/v1/credits` and `GET /api/v1/health`; API-key authentication on V2 is not available yet (epic #317 S3).
>
> The legacy v1 generation methods (`generate`, `get_job`, `wait_for_job`, `download`) still exist but target endpoints that return HTTP **501** and never charge credits. There is **no `/v2/jobs` resource**: `v2_generate` returns a dispatch ack (`prompt_id`, `status`, `compute_target`, `credits_used`), not a pollable job handle.

## Installation

```bash
pip install oelala
```

## Quick Start (V2)

```python
import os
from oelala import OelalaClient, V2GenerationRequest

# V2 generation authenticates with a Supabase JWT bearer token, not an oelala_ API key.
client = OelalaClient(access_token=os.environ["OELALA_ACCESS_TOKEN"])

request = V2GenerationRequest(
    operation="generate",
    target_type="image",
    prompt="a cat riding a unicorn through space",
    width=1024,
    height=1024,
)

# Price the request without executing it
estimate = client.v2_estimate(request)
print(f"{estimate.adapter}: {estimate.credits_required} credits")

# Dispatch it
result = client.v2_generate(request)
print(
    f"Dispatched {result.prompt_id} ({result.status}) via {result.adapter_name}; "
    f"credits used: {result.credits_used}"
)

# Discover adapters and their constraints
adapters = client.v2_adapters()
for adapter in adapters.adapters:
    print(adapter.name, adapter.supported_ops, adapter.constraints.max_width)

# Read the public model/workflow catalog (optional family/role filters)
catalog = client.v2_catalog(family="flux", role="adapters")
print(catalog.counts.adapters, catalog.counts.loras, catalog.counts.inventory)
```

## Async Usage

```python
import asyncio
import os
from oelala import AsyncOelalaClient, V2GenerationRequest

async def main():
    async with AsyncOelalaClient(access_token=os.environ["OELALA_ACCESS_TOKEN"]) as client:
        request = V2GenerationRequest(
            operation="generate",
            target_type="video",
            prompt="a timelapse of flowers blooming in a garden",
            aspect_ratio="16:9",
        )
        estimate = await client.v2_estimate(request)
        print(f"{estimate.adapter}: {estimate.credits_required} credits")

        result = await client.v2_generate(request)
        print(result.prompt_id, result.status)

asyncio.run(main())
```

## V2 Generation Requests

`V2GenerationRequest` mirrors the runtime `GenerationRequest`, so its field names and defaults match the backend. Only `operation` and `target_type` are required; fields left at their defaults are omitted from the JSON body.

| Field | Type | Description |
|-------|------|-------------|
| `operation` | str | `generate`, `transform`, `edit`, `upscale`, `interpolate`, `swap`, `caption`, `lipsync`, `inpaint` |
| `target_type` | str | `image`, `video`, `audio`, `text` |
| `prompt` | str | Text prompt |
| `negative_prompt` | str | What to avoid |
| `adapter_hint` | str | Force a specific adapter name (see `v2_adapters`) |
| `width` / `height` | int | Output size in pixels |
| `steps` / `cfg` | int / float | Sampling controls |
| `seed` | int | Random seed (`-1` for random) |
| `frames` / `fps` | int | Video frame count and frame rate |
| `loras` | list[`V2LoraStackItem`] | LoRA stack (`name`, `strength`, optional `high`/`low`) |
| `lightning` | bool | Low-step/lightning mode where the adapter supports it |
| `input_images` | list[str] | Base64 or data-URI input images |
| `input_video` / `input_videos` | str / list[str] | Base64 input video(s) |
| `input_audio` / `input_audios` | str / list[str] | Base64 or URL input audio |
| `instruction` | str | Edit instruction (`operation="edit"`) |

The dataclass exposes the remaining runtime fields too (audio/TTS, upscale, interpolation, captioning, face swap, inpainting). `user_id` is not part of the request model: the backend sets it from the bearer token.

### V2 Request and Response Types

- `V2GenerationRequest` — request body for `v2_generate` and `v2_estimate`.
- `V2LoraStackItem` — one LoRA entry (`name`, `strength`, optional `high`, `low`).
- `V2GenerationResult` — `prompt_id`, `status`, `compute_target` (`local`/`cloud`/`auto`), `credits_used`, `adapter_name`, optional `runpod_job_id`, `meta`.
- `V2EstimateResponse` — `adapter`, `credits_required`, `constraints` (`V2AdapterConstraints`).
- `V2AdaptersResponse` — `adapters` (list of `V2AdapterInfo`: name, model family, supported ops, input/output types, compute target, LoRA format, constraints) and `count`.
- `V2AdapterConstraints` — adapter limits such as width/height bounds, steps, LoRA count, input limits and allowed FPS.
- `V2CatalogResponse` — public `GET /v2/catalog` payload: `schema_version`, applied `filters` (`V2CatalogFilters`), `enums` (`V2CatalogEnums`), `request_schema`, `retired_model_families`, `adapters` (`V2CatalogAdapter`, with constraints, parameter hints, `credit_cost_hint`, deprecation and `model_variants` as `V2CatalogModelVariant`), `loras` (`V2CatalogLora`), `inventory` (`V2CatalogInventory` with `V2CatalogInventoryEntry` entries) and `counts` (`V2CatalogCounts`).

## API Keys and v1 Endpoints

`oelala_` API keys sent as `X-API-Key` currently cover only:

| Method | Endpoint | Status |
|--------|----------|--------|
| `get_credits()` | `GET /api/v1/credits` | Implemented (API key) |
| `health()` | `GET /api/v1/health` | Implemented (no auth) |

API keys do **not** authenticate V2. Pass `access_token` when constructing the client for V2; both credentials may be supplied to one client.

```python
client = OelalaClient(api_key=os.environ["OELALA_API_KEY"])
credits = client.get_credits()
print(credits.balance)
```

### Legacy v1 methods (501 stubs)

These remain for compatibility with the existing SDK surface and are clearly stub calls today:

| Method | Endpoint | Status |
|--------|----------|--------|
| `generate()`, `text_to_image()`, `text_to_video()`, `image_to_video()` | `POST /api/v1/generate` | ❌ 501 — no job created, no credits charged |
| `get_job()` | `GET /api/v1/jobs/{job_id}` | ❌ 501 |
| `wait_for_job()` | polls `get_job()` | ❌ raises `ServerError` (501) |
| `download()` | `GET /api/v1/jobs/{job_id}/download` | ❌ 501 |
| `v2_generate()` | `POST /v2/generate` | ✅ Implemented — requires bearer token |
| `v2_estimate()` | `POST /v2/estimate` | ✅ Implemented — public (no token required) |
| `v2_adapters()` | `GET /v2/adapters` | ✅ Implemented — public (no token required) |
| `v2_catalog()` | `GET /v2/catalog` | ✅ Implemented — public (no token required) |

`POST /v2/generate` requires `Authorization: Bearer <access_token>` server-side; calling `v2_generate()` on a client built without `access_token` raises `AuthenticationError` before any request is sent. `GET /v2/adapters`, `GET /v2/catalog` and `POST /v2/estimate` are public today, so `v2_adapters()`, `v2_catalog()` and `v2_estimate()` work without a bearer token. When `access_token` is configured, the SDK sends it on those calls too (harmless). API keys are never sent on V2 requests.

## Credits

```python
credits = client.get_credits()
print(f"Balance: {credits.balance}")
print(f"Used: {credits.lifetime_used}")
```

## Webhook Verification

```python
from oelala import verify_webhook_signature
from oelala.webhooks import parse_webhook_event

# Verify the signature
verify_webhook_signature(
    payload=request_body,
    signature=headers["X-Webhook-Signature"],
    secret="whsec_your_secret",
)

# Parse the event
event = parse_webhook_event(json.loads(request_body))
if event.is_completed:
    print(f"Job {event.job_id} finished! Download: {event.output_url}")
elif event.is_failed:
    print(f"Job {event.job_id} failed: {event.error}")
```

## Error Handling

```python
from oelala.exceptions import (
    AuthenticationError,
    InsufficientCreditsError,
    RateLimitError,
    ValidationError,
)

try:
    result = client.v2_generate(request)
except AuthenticationError:
    print("Missing or invalid bearer token (or no access_token configured)")
except InsufficientCreditsError:
    print("Buy more credits at https://oelala.xyz")
except RateLimitError as e:
    print(f"Rate limited, retry after {e.retry_after}s")
except ValidationError as e:
    print(f"Bad request: {e}")
```

## Configuration

```python
client = OelalaClient(
    access_token=os.environ["OELALA_ACCESS_TOKEN"],  # V2 bearer token
    api_key=os.environ.get("OELALA_API_KEY"),        # v1 credits / health (optional)
    timeout=60.0,                                    # Request timeout
)
```

Both `api_key` and `access_token` are optional individually, but at least one must be provided. `api_key` must start with `oelala_`.

## License

MIT
