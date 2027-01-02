# Oelala SDK & Developer Resources

Official SDKs, examples, and API reference for the [Oelala](https://oelala.xyz) AI generation platform.

> **Status:** The API v1 generation flow is **not implemented yet**.
> `POST /api/v1/generate`, `GET /api/v1/jobs/{job_id}` and
> `GET /api/v1/jobs/{job_id}/download` return HTTP **501** for authenticated
> requests and never charge credits. Only `GET /api/v1/health` and
> `GET /api/v1/credits` are implemented on v1. Both SDKs also expose the
> implemented V2 surface: `POST /v2/generate` (requires a Supabase JWT bearer
> token), plus the public `POST /v2/estimate`, `GET /v2/adapters` and
> `GET /v2/catalog` (optional `family`/`role` filters). The generation examples
> below still target the unimplemented v1 endpoints and will not work
> end-to-end until those endpoints exist.

## Contents

| Resource | Description |
|----------|-------------|
| [Python SDK](python/) | `pip install oelala` — sync & async clients for V2 generation and the public V2 catalog, adapters and estimate endpoints |
| [JavaScript/TypeScript SDK](javascript/) | `npm install @oelala/sdk` — Node.js 18+ with full types; V2 generation and the public V2 catalog, adapters and estimate endpoints |
| [Discord Bot Example](examples/discord_bot.py) | Ready-to-use Discord bot with `/imagine`, `/video`, `/animate` (uses the unimplemented v1 endpoints) |
| [Postman Collection](postman_collection.json) | Import into Postman for interactive API testing |
| [OpenAPI Spec](openapi.json) | OpenAPI 3.1 specification; the three v1 stub operations are marked not implemented with 501 responses |
| [MCP server](../mcp-server/README.md) | Read-only stdio server for adapters, estimates and docs search/retrieve |

## Quick Start

### Get your API key

1. Sign up at [oelala.xyz](https://oelala.xyz)
2. Go to **Settings → API Keys**
3. Create a new key — it starts with `oelala_`

### Python

> Planned usage: the SDK calls `POST /api/v1/generate`, `GET /api/v1/jobs/{job_id}`
> and `GET /api/v1/jobs/{job_id}/download`, which currently return 501.

```bash
pip install oelala
```

```python
from oelala import OelalaClient

client = OelalaClient(api_key="oelala_your_key")
job = client.text_to_image("a cat in space")
result = client.wait_for_job(job.job_id)
if result.succeeded:
    client.download(job.job_id, "cat.png")
```

### JavaScript / TypeScript

> Planned usage: same 501 limitation as the Python SDK above.

```bash
npm install @oelala/sdk
```

```typescript
import { OelalaClient } from "@oelala/sdk";

const client = new OelalaClient({ apiKey: "oelala_your_key" });
const job = await client.textToImage("a cat in space");
const result = await client.waitForJob(job.job_id);
```

### cURL

Implemented today — health check and credit balance:

```bash
# Health check (no API key required)
curl https://api.oelala.xyz/api/v1/health

# Check credits
curl https://api.oelala.xyz/api/v1/credits \
  -H "X-API-Key: oelala_your_key"
```

Planned generation flow — **returns HTTP 501 today**, creates no job and charges
no credits:

```bash
# NOT EXECUTABLE YET — POST /api/v1/generate returns 501
curl -X POST https://api.oelala.xyz/api/v1/generate \
  -H "X-API-Key: oelala_your_key" \
  -H "Content-Type: application/json" \
  -d '{"type": "text-to-image", "prompt": "a beautiful sunset"}'

# NOT EXECUTABLE YET — returns 501
curl https://api.oelala.xyz/api/v1/jobs/{job_id} \
  -H "X-API-Key: oelala_your_key"

# NOT EXECUTABLE YET — returns 501
curl -o result.png https://api.oelala.xyz/api/v1/jobs/{job_id}/download \
  -H "X-API-Key: oelala_your_key"
```

## API Reference

Base URL: `https://api.oelala.xyz`

Local development: `http://localhost:7998` (see [openapi.json](openapi.json)).

### Authentication

All authenticated v1 API endpoints require an API key via the `X-API-Key` header:

```
X-API-Key: oelala_your_key_here
```

Missing or invalid keys return `401` on all v1 endpoints (except the health
check, which needs no authentication). V2 generation (`POST /v2/generate`)
uses a Supabase JWT bearer token (`Authorization: Bearer <token>`); the public
V2 endpoints (`POST /v2/estimate`, `GET /v2/adapters`, `GET /v2/catalog`)
need no credentials.

### Endpoints

| Method | Path | Description | Status |
|--------|------|-------------|--------|
| `POST` | `/api/v1/generate` | Submit a generation job | ❌ Not implemented — returns 501, no credits charged |
| `GET` | `/api/v1/jobs/{job_id}` | Get job status | ❌ Not implemented — returns 501 |
| `GET` | `/api/v1/jobs/{job_id}/download` | Download completed result | ❌ Not implemented — returns 501 |
| `GET` | `/api/v1/credits` | Check credit balance | ✅ Implemented |
| `GET` | `/api/v1/health` | Health check (no auth) | ✅ Implemented |
| `GET` | `/v2/catalog` | Read-only V2 model/workflow catalog (public; optional `family`/`role` filters) | ✅ Implemented — exposed by both SDKs |

### Generation Types

The `GenerateRequest` schema accepts these `type` values. Every request returns
501 today and no credits are charged:

| Type | Description |
|------|-------------|
| `text-to-image` | Generate image from text prompt |
| `text-to-video` | Generate video from text prompt |
| `image-to-video` | Animate an existing image |

### Webhook Events

Webhook management and delivery are implemented outside v1 under `/webhooks`
(JWT-authenticated CRUD, delivery history, test deliveries; HMAC-SHA256 signed
deliveries via the `X-Webhook-Signature` header with retry logic). The v1 job
lifecycle events below are **not emitted** for v1 requests, because v1
generation never creates jobs:

| Event | Description |
|-------|-------------|
| `job.queued` | Job entered the queue |
| `job.started` | Processing has begun |
| `job.completed` | Generation succeeded |
| `job.failed` | Generation failed |

### Interactive API Docs

- **Swagger UI**: https://api.oelala.xyz/docs
- **ReDoc**: https://api.oelala.xyz/redoc

## Rate Limits

Rate limits are applied per API key. Current limits TBD — design your integration with exponential backoff.

## Read-only discovery CLI and agent skill

For terminals and scripts that need no credentials, [`cli/`](cli/README.md) provides a
read-only `oelala` CLI (`adapters`, `estimate`, `catalog`, `docs`, `--json`) and
[`skills/oelala/SKILL.md`](skills/oelala/SKILL.md) packages the API-vs-CLI-vs-MCP
guidance as an agent skill. Neither generates, uploads nor spends credits.

## Support

- Issues: [GitHub](https://github.com/m0nklabs/oelala)
- Website: [oelala.xyz](https://oelala.xyz)
