# REST API v1 Implementation Summary

## Overview

This document summarizes the current state of the public REST API v1 for Oelala.

> **Status note (issue #456):** API key authentication, API key management,
> `GET /api/v1/health` and `GET /api/v1/credits` are implemented. The generation,
> job-status and result-download endpoints are **not implemented**: authenticated
> requests return HTTP 501 and **no credits are checked or deducted**. Earlier
> revisions of this document described the generation/status/download skeleton as
> implemented; that was incorrect.

## Objectives

The original plan (issue #45) covered the pieces below. Current status is marked
per item:

✅ API versioning (`/api/v1/`) — implemented
❌ Generation endpoint (`POST /api/v1/generate`) — not implemented (501 stub, no billing)
❌ Status polling endpoint (`GET /api/v1/jobs/{id}`) — not implemented (501 stub)
❌ Download results endpoint (`GET /api/v1/jobs/{id}/download`) — not implemented (501 stub)
✅ API key validation dependency — implemented (`api_key_auth.py`)

Plus these implemented additions:
- Credits balance endpoint (`GET /api/v1/credits`)
- API key management (`/api/keys`, JWT-authenticated)
- API v1 reference documentation (`docs/API_v1.md`)
- Tests covering auth, health, credits and the 501 stub contract

## Architecture

### Authentication Flow

```
Client Request
    ↓
    X-API-Key header
    ↓
    api_key_auth.py
    ↓
    SHA-256 hash
    ↓
    Supabase: validate_api_key()
    ↓
    Return User object
    ↓
    Endpoint handler
```

Missing or invalid keys return 401 before the handler runs. The handler for the
three unimplemented endpoints then raises HTTP 501 (generation does so before any
credit logic).

### Database Schema

**Table: api_keys**
```sql
- id (UUID, PK)
- user_id (UUID, FK to auth.users)
- key_hash (text, unique) -- SHA-256
- key_prefix (text) -- First 15 chars for display
- is_active (boolean)
- usage_count (integer)
- last_used_at (timestamp)
- created_at (timestamp)
- expires_at (timestamp, nullable)
- metadata (jsonb)
```

**Function: validate_api_key()**
- Validates key hash
- Checks active status
- Checks expiration
- Updates usage stats
- Returns user_id and key_id

## Files

### Backend Modules
1. **src/backend/api_key_auth.py**
   - API key generation with SHA-256 hashing
   - Key validation against database
   - FastAPI dependency for authentication
   - Helper functions for key management

2. **src/backend/api_v1.py**
   - REST API endpoints under `/api/v1/`
   - Implemented: health check, credits balance
   - Not implemented: generation, job status, download (HTTP 501 before any credit
     check/deduct; request models remain for schema validation)
   - Pydantic models for the generation request and credits response

3. **src/backend/api_keys_management.py**
   - CRUD operations for API keys
   - JWT-authenticated endpoints under `/api/keys/`
   - Create, list, update, delete operations

### Database
4. **src/backend/migrations/004_api_keys.sql**
   - Table creation with RLS policies
   - validate_api_key() function
   - Indexes for performance
   - Grants for authenticated/service roles

### Tests
5. **tests/test_api_key_auth.py**
   - Unit tests covering:
     - Key generation uniqueness
     - Hashing consistency
     - Database validation
     - User extraction
     - Format validation

6. **tests/test_api_v1.py**
   - Health check and debug logging coverage
   - Credits balance coverage (including configuration error handling)
   - API-key authentication (401 for missing/invalid keys on all v1 endpoints)
   - HTTP 501 stub assertions for generation, job status and download
   - Assertions that `check_credits`/`deduct_credits` are never called for the stubs
   - OpenAPI contract checks: documented paths/methods exist in FastAPI routes and
     the three stubs document 501

7. **tests/smoke_test_api_v1.py**
   - Optional manually-run smoke test against a live server
   - Health and 401 checks only; no generation or job assertions

### Documentation
8. **docs/API_v1.md**
   - API reference, authentication guide, error codes and current status
   - Generation/job/download marked as not implemented (501) with non-executable
     planned examples

9. **changelog/456-api-v1-stub-501.md**
   - Change note for the truthful 501 contract and billing fix

## API Endpoints

### Public API (X-API-Key auth)

| Method | Endpoint | Description | Status |
|--------|----------|-------------|--------|
| GET | `/api/v1/health` | Health check (no auth) | ✅ Complete |
| POST | `/api/v1/generate` | Generate image/video | ❌ Not implemented — 501, no credits charged |
| GET | `/api/v1/jobs/{id}` | Get job status | ❌ Not implemented — 501 |
| GET | `/api/v1/jobs/{id}/download` | Download result | ❌ Not implemented — 501 |
| GET | `/api/v1/credits` | Get credit balance | ✅ Complete |

### API Key Management (JWT auth)

| Method | Endpoint | Description | Status |
|--------|----------|-------------|--------|
| POST | `/api/keys` | Create new API key | ✅ Complete |
| GET | `/api/keys` | List user's keys | ✅ Complete |
| GET | `/api/keys/{id}` | Get specific key | ✅ Complete |
| PATCH | `/api/keys/{id}` | Update key | ✅ Complete |
| DELETE | `/api/keys/{id}` | Delete key | ✅ Complete |

**Legend:**
- ✅ Complete: Fully functional
- ❌ Not implemented: Placeholder returns HTTP 501 for authenticated requests; no
  job is created and no credits are checked or deducted

## Implementation Status

### ✅ Completed Features

1. **API Key Authentication**
   - Secure key generation (SHA-256)
   - Database validation
   - Usage tracking
   - Expiration support
   - RLS policies

2. **API Key Management**
   - Create keys with optional expiration
   - List user's keys
   - Update/disable keys
   - Delete keys
   - Full CRUD operations

3. **Credits Balance Endpoint**
   - `GET /api/v1/credits` reads the balance through the existing credits system
   - Configuration errors surface as 503
   - The v1 generation stub does not check or deduct credits

4. **Security**
   - SHA-256 hashed keys
   - Keys never stored in plaintext
   - RLS policies
   - Ownership validation
   - Secure database functions

5. **Testing**
   - Unit tests for API key auth and API v1 endpoints
   - Mock-based testing
   - OpenAPI contract checks

6. **Documentation**
   - API reference with explicit implemented vs not-implemented status
   - Error responses and working credits example
   - Changelog fragment

### ❌ Not Implemented (Future Work)

The generation, job-status and download endpoints return HTTP 501. Implementing
them needs:

1. **Job Storage & Tracking**
   - Database table for jobs
   - Job metadata storage
   - Status persistence

2. **ComfyUI Integration**
   - Map API requests to workflows
   - Queue jobs to ComfyUI
   - Track prompt_id to job_id mapping

3. **Result File Serving**
   - Locate generated files
   - Serve downloads
   - Cleanup old files

4. **Billing for v1 requests**
   - Credit checks and deductions must happen only after a real job is queued
     (the current stub returns 501 before any billing)

5. **Rate Limiting**
   - Per-API-key limits
   - Global rate limits
   - Quota management

**Webhooks:** webhook management and delivery already exist outside v1
(`src/backend/webhooks_api.py` under `/webhooks/*` and `webhook_service.py` with
HMAC-signed deliveries and retry logic). They are **not** a future feature. However,
because v1 generation never creates jobs, v1 job lifecycle events (`job.queued`,
`job.completed`, ...) are not emitted for v1 requests until job tracking exists.

## Security Measures

1. **API Key Security**
   - SHA-256 hashing (no plaintext storage)
   - Unique constraint on key_hash
   - `oelala_` prefix for easy identification
   - Keys shown only once during creation

2. **Database Security**
   - Row Level Security (RLS) policies
   - Users can only see their own keys
   - Service role for backend operations
   - Atomic validation function

3. **Credit Protection**
   - The v1 generation stub returns 501 before any credit check or deduction, so
     an authenticated stub call can never charge the user
   - Implemented generation paths elsewhere in the app keep their existing
     credit handling

4. **Authentication**
   - API keys for programmatic access
   - JWT tokens for web dashboard and `/api/keys` management
   - Both integrate with same User model

## Testing Coverage

### Unit Tests
- Key generation, hashing, database validation, user extraction, format validation
- API v1 health, credits, 401 auth behaviour, 501 stubs and no-billing assertions
- OpenAPI spec parse/ref resolution and path↔route parity

### Smoke Tests (manual)
- Health check
- Authentication requirements
- Invalid key rejection
- API key management JWT requirements

## Usage Examples

### Create API Key (Web Dashboard)
```bash
curl -X POST https://api.oelala.xyz/api/keys \
  -H "Authorization: Bearer YOUR_JWT_TOKEN" \
  -H "Content-Type: application/json" \
  -d '{"name": "My Production App", "expires_days": 90}'
```

### Get Credits (implemented)
```bash
curl https://api.oelala.xyz/api/v1/credits \
  -H "X-API-Key: oelala_your_key_here"
```

### Generate Image (planned — not executable yet)
```bash
# Returns HTTP 501 today; no job is queued and no credits are charged.
curl -X POST https://api.oelala.xyz/api/v1/generate \
  -H "X-API-Key: oelala_your_key_here" \
  -H "Content-Type: application/json" \
  -d '{
    "type": "text-to-image",
    "prompt": "a beautiful sunset over mountains",
    "width": 1024,
    "height": 1024
  }'
```

### Check Status (planned — not executable yet)
```bash
# Returns HTTP 501 today: v1 jobs are not created or tracked.
curl https://api.oelala.xyz/api/v1/jobs/abc-123 \
  -H "X-API-Key: oelala_your_key_here"
```

## Code Quality

- ✅ Python files pass `ruff check` on the changed modules
- ✅ Proper type hints (Pydantic models)
- ✅ Docstrings describe the 501 contract
- ✅ Logging with debug mode
- ✅ Test coverage for the stub contract

## Integration with Existing System

1. **Credits System** (`credits.py`, `credits_api.py`)
   - `GET /api/v1/credits` reuses CreditManager for balance reads
   - Shared transaction logging remains available to implemented generation paths
   - The v1 stubs do not call `check_credits` or `deduct_credits`

2. **Authentication** (`auth.py`)
   - API keys produce same User model
   - Compatible with existing dependencies
   - Works alongside JWT auth

3. **ComfyUI Client** (`comfyui_client.py`)
   - Not imported or called by the v1 stub; a future implementation should queue
     through the existing generation pipeline instead of a bespoke path

4. **Main App** (`app.py`)
   - Routers registered at `/api/v1/*`, `/api/keys/*`, `/webhooks/*`
   - CORS configured
   - Middleware in place

## Future Enhancements

Recommended for follow-up PRs:

1. **Job Storage System**
   - Create `api_jobs` table
   - Store job metadata
   - Track status transitions

2. **ComfyUI Job Integration**
   - Map requests to workflows
   - Queue to ComfyUI
   - Poll for completion

3. **File Management**
   - Result file location
   - Download implementation
   - Cleanup policies

4. **Rate Limiting**
   - Redis-based limiter
   - Per-key quotas
   - Burst allowances

5. **SDK Retargeting**
   - Existing SDKs live in `sdk/python` and `sdk/javascript` and currently target
     the unimplemented v1 generation/job/download endpoints; retarget or complete
     them once the endpoints exist
   - No Go SDK exists

6. **Monitoring**
   - API usage metrics
   - Error tracking
   - Performance monitoring

## Conclusion

API key authentication, API key management, the health check and the credits
balance endpoint work today. The v1 generation, job-status and download endpoints
are explicit HTTP 501 placeholders: they create no job, track no status and
**never charge credits**. Those endpoints need a real implementation before clients
or SDKs can use the v1 generation flow.

## Related Issues

- Implements: #45 (API & Integrations MEGA)
- Corrected by: #456 (API v1 stubs return 501 without charging credits)
- Depends on: Credits system (#existing)
- Blocks: SDK retargeting (future)
- Blocks: v1 job-lifecycle webhooks (future)

## PR Checklist

- [x] API key auth, key management, health and credits endpoints implemented
- [x] Generation/job-status/download explicitly marked as 501 stubs (#456)
- [x] Tests written and passing
- [x] Documentation updated
- [x] Changelog fragment added
- [ ] Job storage, ComfyUI queueing and result download implemented (future)
- [ ] Database migration applied (manual step)
- [ ] Integration tests on staging (manual step)
- [ ] User acceptance testing (future)

## Deployment Notes

To deploy this feature:

1. Apply database migration: `004_api_keys.sql`
2. Set environment variable: `SUPABASE_SERVICE_KEY`
3. Restart backend service
4. Test health endpoint: `GET /api/v1/health` → 200
5. Create test API key via web dashboard
6. Confirm `POST /api/v1/generate`, `GET /api/v1/jobs/{id}` and
   `GET /api/v1/jobs/{id}/download` return 501 with a valid key and never charge
   credits

## Support & Documentation

- **API Docs**: `docs/API_v1.md`
- **OpenAPI spec**: `sdk/openapi.json` (the three v1 stubs documented with 501)
- **Database Schema**: `src/backend/migrations/004_api_keys.sql`
- **Examples**: See API docs for curl examples
- **Issue Tracker**: GitHub Issues
