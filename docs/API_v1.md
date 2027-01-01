# Oelala REST API v1

Public REST API for programmatic access to Oelala AI video generation.

> **Status:** Partially implemented.
> - **Implemented:** `GET /api/v1/health`, `GET /api/v1/credits`, and the
>   JWT-authenticated API key management endpoints under `/api/keys`.
> - **Not implemented:** `POST /api/v1/generate`, `GET /api/v1/jobs/{job_id}`
>   and `GET /api/v1/jobs/{job_id}/download`. Authenticated requests to these
>   endpoints return HTTP **501**; no job is created and **no credits are
>   checked or deducted**. Missing or invalid API keys still return 401.

## Authentication

The API uses API keys for authentication. You can create API keys from your account dashboard.

### Getting an API Key

1. Log in to [Oelala](https://oelala.xyz)
2. Go to Settings → API Keys
3. Click "Create New API Key"
4. Give it a name (e.g., "My Production App")
5. **Save the key immediately** - it's only shown once!

API keys look like this: `oelala_1234567890abcdef...`

### Using Your API Key

Include your API key in the `X-API-Key` header:

```bash
curl https://api.oelala.xyz/api/v1/credits \
  -H "X-API-Key: oelala_your_key_here"
```

## Base URL

```
https://api.oelala.xyz
```

`https://api.oelala.xyz` is the backend host documented in
[INFRASTRUCTURE.md](INFRASTRUCTURE.md); `https://oelala.xyz` is the frontend.
The same servers are listed in [sdk/openapi.json](../sdk/openapi.json), together with
`http://localhost:7998` for local development.

## Endpoints

### Health Check

Check API status (no authentication required). **Implemented.**

```
GET /api/v1/health
```

**Response:**
```json
{
  "status": "healthy",
  "version": "1.0.0",
  "timestamp": "2024-01-10T12:00:00Z"
}
```

---

### Generate Image/Video — NOT IMPLEMENTED (HTTP 501)

Submit an image or video generation request.

```
POST /api/v1/generate
```

**Status:** Not implemented. With a valid API key, this endpoint always answers
`501 Not Implemented`. It does not queue or start a generation, and it does not
check or deduct credits. Missing or invalid API keys return `401`; malformed
request bodies still fail schema validation with `422`.

**Headers:**
- `X-API-Key: your_api_key` (required)
- `Content-Type: application/json`

**Request Body** (validated against `GenerateRequest` before the 501 response):

```json
{
  "type": "text-to-image",
  "prompt": "a beautiful sunset over mountains",
  "negative_prompt": "ugly, blurry, low quality",
  "width": 1024,
  "height": 1024,
  "steps": 20,
  "cfg": 7.5,
  "seed": -1
}
```

**Parameters:**

| Field | Type | Required | Description |
|-------|------|----------|-------------|
| `type` | string | Yes | Generation type: `text-to-image`, `text-to-video`, `image-to-video` |
| `prompt` | string | Yes | Text prompt describing what to generate |
| `negative_prompt` | string | No | What to avoid in the generation |
| `width` | integer | No | Output width (256-2048, default: 1024) |
| `height` | integer | No | Output height (256-2048, default: 1024) |
| `steps` | integer | No | Inference steps (1-100, default: 20) |
| `cfg` | float | No | CFG scale (1.0-20.0, default: 7.5) |
| `seed` | integer | No | Random seed (-1 for random) |
| `duration_seconds` | integer | No | Video duration (1-30, for video types) |
| `image_url` | string | No | Source image URL (only meaningful for `image-to-video`; the stub returns 501 before checking it) |

**Response (actual):**

```json
{
  "detail": "API v1 generation is not implemented yet. The request was not queued and no credits were charged."
}
```

**Billing:** Not implemented. No credits are checked or deducted for API v1
generate requests.

---

### Get Job Status — NOT IMPLEMENTED (HTTP 501)

Look up the status of a generation job.

```
GET /api/v1/jobs/{job_id}
```

**Status:** Not implemented. With a valid API key, this endpoint always answers
`501 Not Implemented`. API v1 generation does not create jobs, so there is no
status to report or poll. Missing or invalid API keys return `401`.

**Headers:**
- `X-API-Key: your_api_key` (required)

**Response (actual):**

```json
{
  "detail": "API v1 job status is not implemented yet. API v1 generation does not create jobs, so there is no status to report."
}
```

---

### Download Result — NOT IMPLEMENTED (HTTP 501)

Download the generated image or video.

```
GET /api/v1/jobs/{job_id}/download
```

**Status:** Not implemented. With a valid API key, this endpoint always answers
`501 Not Implemented`. API v1 generation does not create jobs, so there is no
result to download. Missing or invalid API keys return `401`.

**Headers:**
- `X-API-Key: your_api_key` (required)

**Response (actual):**

```json
{
  "detail": "API v1 result download is not implemented yet. API v1 generation does not create jobs, so there is no result to download."
}
```

---

### Get Credits Balance

Check your current credit balance. **Implemented.**

```
GET /api/v1/credits
```

**Headers:**
- `X-API-Key: your_api_key` (required)

**Response:**

```json
{
  "balance": 150,
  "lifetime_purchased": 200,
  "lifetime_used": 50
}
```

## API Key Management

Manage your API keys through these endpoints (requires JWT authentication from web login):

### Create API Key

```
POST /api/keys
```

**Headers:**
- `Authorization: Bearer your_jwt_token` (required)
- `Content-Type: application/json`

**Request Body:**

```json
{
  "name": "My Production App",
  "expires_days": 90
}
```

**Response:**

```json
{
  "id": "key-uuid",
  "name": "My Production App",
  "api_key": "oelala_abc123...",
  "key_prefix": "oelala_abc123",
  "created_at": "2024-01-10T12:00:00Z",
  "expires_at": "2024-04-10T12:00:00Z"
}
```

**⚠️ Important:** The full `api_key` is only shown once! Save it securely.

### List API Keys

```
GET /api/keys
```

**Headers:**
- `Authorization: Bearer your_jwt_token` (required)

**Response:**

```json
[
  {
    "id": "key-uuid",
    "name": "My Production App",
    "key_prefix": "oelala_abc123",
    "is_active": true,
    "usage_count": 42,
    "last_used_at": "2024-01-10T11:00:00Z",
    "created_at": "2024-01-01T12:00:00Z",
    "expires_at": "2024-04-01T12:00:00Z"
  }
]
```

### Disable/Enable API Key

```
PATCH /api/keys/{key_id}
```

**Headers:**
- `Authorization: Bearer your_jwt_token` (required)
- `Content-Type: application/json`

**Request Body:**

```json
{
  "is_active": false
}
```

### Delete API Key

```
DELETE /api/keys/{key_id}
```

**Headers:**
- `Authorization: Bearer your_jwt_token` (required)

**Response:**

```json
{
  "message": "API key deleted successfully",
  "id": "key-uuid"
}
```

## Rate Limits

Rate limits are applied per API key:
- **TBD** (to be determined in future updates)

## Error Responses

All errors follow this format:

```json
{
  "detail": "Error message here"
}
```

**Common HTTP Status Codes:**

| Code | Meaning |
|------|---------|
| 200 | Success |
| 400 | Bad Request (invalid parameters) |
| 401 | Unauthorized (missing or invalid API key) |
| 402 | Payment Required (insufficient credits) |
| 403 | Forbidden (e.g. missing bearer token on API key management endpoints) |
| 404 | Not Found |
| 422 | Validation Error (invalid request body) |
| 501 | Not Implemented (v1 generation, job status and result download) |
| 503 | Service Unavailable (e.g. credits configuration missing) |

## Example Workflows

> **The generation workflow below is a planned example, not executable today.**
> `POST /api/v1/generate` currently returns HTTP 501 and never creates a job, so
> the polling and download steps cannot succeed yet. It is kept as the intended
> contract for a future implementation.

### Planned: Text-to-Image Generation

```bash
# NOT EXECUTABLE YET — POST /api/v1/generate returns 501
# 1. Generate image
RESPONSE=$(curl -s https://api.oelala.xyz/api/v1/generate \
  -H "X-API-Key: oelala_your_key" \
  -H "Content-Type: application/json" \
  -d '{
    "type": "text-to-image",
    "prompt": "a serene mountain landscape at sunset",
    "width": 1024,
    "height": 768
  }')

JOB_ID=$(echo $RESPONSE | jq -r '.job_id')
echo "Job ID: $JOB_ID"

# 2. Poll for completion
while true; do
  STATUS=$(curl -s https://api.oelala.xyz/api/v1/jobs/$JOB_ID \
    -H "X-API-Key: oelala_your_key" \
    | jq -r '.status')

  echo "Status: $STATUS"

  if [ "$STATUS" = "completed" ]; then
    break
  elif [ "$STATUS" = "failed" ]; then
    echo "Generation failed!"
    exit 1
  fi

  sleep 5
done

# 3. Download result
curl https://api.oelala.xyz/api/v1/jobs/$JOB_ID/download \
  -H "X-API-Key: oelala_your_key" \
  -o result.png

echo "Downloaded result.png"
```

### Planned: Video Generation

```bash
# NOT EXECUTABLE YET — POST /api/v1/generate returns 501
curl https://api.oelala.xyz/api/v1/generate \
  -H "X-API-Key: oelala_your_key" \
  -H "Content-Type: application/json" \
  -d '{
    "type": "text-to-video",
    "prompt": "a flowing river through a forest",
    "duration_seconds": 3
  }'
```

### Working: Check Credits

```bash
curl https://api.oelala.xyz/api/v1/credits \
  -H "X-API-Key: oelala_your_key"
```

## SDKs

SDK source code exists in this repository, but both SDKs target the unimplemented
API v1 generation/job/download endpoints and cannot complete a generation until
those endpoints are implemented:

- [Python SDK](../sdk/python/) — `sdk/python` (sync and async clients)
- [JavaScript/TypeScript SDK](../sdk/javascript/) — `sdk/javascript` (Node.js 18+)

There is no Go SDK. The [OpenAPI spec](../sdk/openapi.json) marks the three v1 stub
operations as not implemented and documents their 501 responses.

## Support

- **Documentation:** https://docs.oelala.xyz
- **GitHub Issues:** https://github.com/m0nklabs/oelala/issues
- **Discord:** https://discord.gg/oelala

## Changelog

### Unreleased — issue #456

- Marked `POST /api/v1/generate`, `GET /api/v1/jobs/{job_id}` and
  `GET /api/v1/jobs/{job_id}/download` as not implemented: they return HTTP 501
  and no longer check or deduct credits.
- Corrected the documented insufficient-credits status to 402.
- Documented that the existing Python and JavaScript SDKs target the
  unimplemented v1 endpoints.

### v1.0.0 (2024-01-10)

- API key authentication and API key management endpoints
- Credits balance endpoint
- Health check endpoint
- API v1 generation, job status and download endpoints were announced but
  never implemented; issue #456 replaced their placeholder/charging behaviour
  with an explicit 501 contract.
