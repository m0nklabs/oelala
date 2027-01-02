# Oelala JavaScript/TypeScript SDK

Official SDK for the [Oelala](https://oelala.xyz) AI generation API. Generate images and videos through the V2 generation surface with full TypeScript types.

> **Status:** The real generation API is **V2** (`POST /v2/generate`, `POST /v2/estimate`, `GET /v2/adapters`, `GET /v2/catalog`). `POST /v2/generate` requires a **Supabase JWT bearer token** (`Authorization: Bearer <token>`); `POST /v2/estimate`, `GET /v2/adapters` and `GET /v2/catalog` are public today and need no token. API keys (`oelala_...`, sent as `X-API-Key`) currently authenticate only `GET /api/v1/credits` and `GET /api/v1/health`; API-key authentication on V2 is not available yet (epic #317 S3).
>
> The legacy v1 generation methods (`generate`, `getJob`, `waitForJob`, `download`) still exist but target endpoints that return HTTP **501** and never charge credits. There is **no `/v2/jobs` resource**: `v2Generate` returns a dispatch ack (`prompt_id`, `status`, `compute_target`, `credits_used`), not a pollable job handle.

## Installation

```bash
npm install @oelala/sdk
# or
yarn add @oelala/sdk
# or
pnpm add @oelala/sdk
```

## Quick Start (V2)

```typescript
import { OelalaClient, type V2GenerationRequest } from "@oelala/sdk";

// V2 generation authenticates with a Supabase JWT bearer token, not an oelala_ API key.
const client = new OelalaClient({ accessToken: process.env.OELALA_ACCESS_TOKEN! });

const request: V2GenerationRequest = {
  operation: "generate",
  target_type: "image",
  prompt: "a cat riding a unicorn through space",
  width: 1024,
  height: 1024,
};

// Price the request without executing it
const estimate = await client.v2Estimate(request);
console.log(`${estimate.adapter}: ${estimate.credits_required} credits`);

// Dispatch it
const result = await client.v2Generate(request);
console.log(`Dispatched ${result.prompt_id} (${result.status}) via ${result.adapter_name}`);

// Discover adapters and their constraints
const adapters = await client.v2Adapters();
for (const adapter of adapters.adapters) {
  console.log(adapter.name, adapter.supported_ops, adapter.constraints.max_width);
}

// Read the public model/workflow catalog (optional family/role filters)
const catalog = await client.v2Catalog({ family: "flux", role: "adapters" });
console.log(catalog.counts.adapters, catalog.counts.loras, catalog.counts.inventory);
```

## V2 Generation Requests

`V2GenerationRequest` mirrors the runtime `GenerationRequest`, so its field names and defaults match the backend. Only `operation` and `target_type` are required; omit any other field to use the backend default.

```typescript
const request: V2GenerationRequest = {
  operation: "generate", // generate | transform | edit | upscale | interpolate | swap | caption | lipsync | inpaint
  target_type: "video",  // image | video | audio | text
  prompt: "ocean waves crashing at sunset",
  aspect_ratio: "16:9",
  frames: 124,
  fps: 24,
  loras: [{ name: "style-lora", strength: 0.75 }],
  adapter_hint: "minimax-h3-local-t2v",
};
```

| Field | Type | Description |
|-------|------|-------------|
| `operation` | `V2Operation` | `generate`, `transform`, `edit`, `upscale`, `interpolate`, `swap`, `caption`, `lipsync`, `inpaint` |
| `target_type` | `V2MediaType` | `image`, `video`, `audio`, `text` |
| `prompt` / `negative_prompt` | string | Text prompt and what to avoid |
| `adapter_hint` | string | Force a specific adapter name (see `v2Adapters`) |
| `width` / `height` | number | Output size in pixels |
| `steps` / `cfg` | number | Sampling controls |
| `seed` | number | Random seed (`-1` for random) |
| `frames` / `fps` | number | Video frame count and frame rate |
| `loras` | `V2LoraStackItem[]` | LoRA stack (`name`, `strength`, optional `high`/`low`) |
| `lightning` | boolean | Low-step/lightning mode where the adapter supports it |
| `input_images` | `string[]` | Base64 or data-URI input images |
| `input_video` / `input_videos` | string / `string[]` | Base64 input video(s) |
| `input_audio` / `input_audios` | string / `string[]` | Base64 or URL input audio |
| `instruction` | string | Edit instruction (`operation: "edit"`) |

The interface exposes the remaining runtime fields too (audio/TTS, upscale, interpolation, captioning, face swap, inpainting). `user_id` is not part of the request type: the backend sets it from the bearer token.

### V2 Request and Response Types

All types are exported from the package root:

- `V2GenerationRequest` — request body for `v2Generate` and `v2Estimate`.
- `V2LoraStackItem` — one LoRA entry.
- `V2GenerationResult` — `prompt_id`, `status`, `compute_target`, `credits_used`, `adapter_name`, optional `runpod_job_id`, `meta`.
- `V2EstimateResponse` — `adapter`, `credits_required`, `constraints` (`V2AdapterConstraints`).
- `V2AdaptersResponse` — `adapters` (`V2AdapterInfo[]`) and `count`.
- `V2AdapterInfo` — name, model family, supported operations, input/output types, compute target, LoRA format, constraints.
- `V2AdapterConstraints` — adapter limits such as width/height bounds, steps, LoRA count, input limits and allowed FPS.
- `V2Operation`, `V2MediaType`, `V2ComputeTarget`, `V2LoraFormat` — union types.
- `V2CatalogResponse` — public `GET /v2/catalog` payload: `schema_version`, applied `filters` (`V2CatalogFilters`), `enums` (`V2CatalogEnums`), `request_schema`, `retired_model_families`, `adapters` (`V2CatalogAdapter`, with constraints, parameter hints, `credit_cost_hint`, deprecation and `model_variants` as `V2CatalogModelVariant`), `loras` (`V2CatalogLora`), `inventory` (`V2CatalogInventory` with `V2CatalogInventoryEntry` entries) and `counts` (`V2CatalogCounts`).
- `V2CatalogParams` — optional `family` and `role` filters for `v2Catalog()`.

## API Keys and v1 Endpoints

`oelala_` API keys sent as `X-API-Key` currently cover only:

| Method | Endpoint | Status |
|--------|----------|--------|
| `getCredits()` | `GET /api/v1/credits` | Implemented (API key) |
| `health()` | `GET /api/v1/health` | Implemented (no auth) |

API keys do **not** authenticate V2. Pass `accessToken` when constructing the client for V2; both credentials may be supplied to one client.

```typescript
const client = new OelalaClient({ apiKey: process.env.OELALA_API_KEY! });
const credits = await client.getCredits();
console.log(credits.balance);
```

### Legacy v1 methods (501 stubs)

These remain for compatibility with the existing SDK surface and are clearly stub calls today:

| Method | Endpoint | Status |
|--------|----------|--------|
| `generate()`, `textToImage()`, `textToVideo()`, `imageToVideo()` | `POST /api/v1/generate` | ❌ 501 — no job created, no credits charged |
| `getJob()` | `GET /api/v1/jobs/{job_id}` | ❌ 501 |
| `waitForJob()` | polls `getJob()` | ❌ throws `ServerError` (501) |
| `download()` | `GET /api/v1/jobs/{job_id}/download` | ❌ 501 |
| `v2Generate()` | `POST /v2/generate` | ✅ Implemented — requires bearer token |
| `v2Estimate()` | `POST /v2/estimate` | ✅ Implemented — public (no token required) |
| `v2Adapters()` | `GET /v2/adapters` | ✅ Implemented — public (no token required) |
| `v2Catalog()` | `GET /v2/catalog` | ✅ Implemented — public (no token required) |

`POST /v2/generate` requires `Authorization: Bearer <accessToken>` server-side; calling `v2Generate()` on a client built without `accessToken` throws `AuthenticationError` before any request is sent. `GET /v2/adapters`, `GET /v2/catalog` and `POST /v2/estimate` are public today, so `v2Adapters()`, `v2Catalog()` and `v2Estimate()` work without a bearer token. When `accessToken` is configured, the SDK sends it on those calls too (harmless). API keys are never sent on V2 requests.

## Credits

```typescript
const credits = await client.getCredits();
console.log(`Balance: ${credits.balance}`);
```

## Webhook Verification

```typescript
import { verifyWebhookSignature, parseWebhookEvent } from "@oelala/sdk";

// Express.js example
app.post("/webhook", express.raw({ type: "application/json" }), (req, res) => {
  try {
    verifyWebhookSignature(
      req.body,
      req.headers["x-webhook-signature"] as string,
      process.env.WEBHOOK_SECRET!
    );

    const event = parseWebhookEvent(JSON.parse(req.body));

    if (event.event === "job.completed") {
      console.log(`Job done! URL: ${event.data.output_url}`);
    }

    res.sendStatus(200);
  } catch (err) {
    res.sendStatus(401);
  }
});
```

## Error Handling

```typescript
import {
  AuthenticationError,
  InsufficientCreditsError,
  RateLimitError,
  ValidationError,
} from "@oelala/sdk";

try {
  const result = await client.v2Generate(request);
} catch (err) {
  if (err instanceof AuthenticationError) {
    console.error("Missing or invalid bearer token (or no accessToken configured)");
  } else if (err instanceof InsufficientCreditsError) {
    console.error("Buy more credits at https://oelala.xyz");
  } else if (err instanceof RateLimitError) {
    console.error(`Rate limited, retry after ${err.retryAfter}s`);
  } else if (err instanceof ValidationError) {
    console.error("Bad request:", err.message);
  }
}
```

## Configuration

```typescript
const client = new OelalaClient({
  accessToken: process.env.OELALA_ACCESS_TOKEN, // V2 bearer token
  apiKey: process.env.OELALA_API_KEY,           // v1 credits / health (optional)
  timeout: 60_000,                              // Request timeout (ms)
});
```

Both `apiKey` and `accessToken` are optional individually, but at least one must be provided. `apiKey` must start with `oelala_`.

## Requirements

- Node.js 18+ (uses native `fetch`)
- TypeScript 5.0+ (optional, full type definitions included)

## License

MIT
