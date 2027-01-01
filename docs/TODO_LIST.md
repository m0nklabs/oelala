# Oelala TODO List

> Active development tasks. Updated: 2026-07-09

---

## 🎬 MiniMax-H3 Reference-to-Video Follow-ups

- [ ] Cache and clean up shared reference uploads across the scenes of one sequence instead of re-uploading them for every scene.

---

## ⚙️ Unified Generation V2 Migration (Audit 2026-04-22)

### Completed in frontend (useGeneration)
- [x] TextToVideoTool migrated to unified generation hook
- [x] VideoToVideoTool migrated to unified generation hook
- [x] AudioGenerationTool migrated to unified generation hook
- [x] UpscaleTool migrated to unified generation hook
- [x] TextToImageTool migrated to unified generation hook
- [x] ImageToImageTool migrated to unified generation hook
- [x] ImageToImage edit mode now supports optional I2I Edit model selection (default + JIB Mix I2I Edit V6)

### Completed in backend (storage and user scoping)
- [x] Cloud adapters now use authenticated user context for media ownership
- [x] Generated cloud outputs now store under real user folder (not adapter placeholder)
- [x] RunPod I2I Edit worker now lazy-loads optional model variants based on workflow model references

### Remaining migration tasks
- [ ] Add V2-compatible inpaint request flow (mask + source image transport strategy)
- [ ] Decide per-tool policy: keep dedicated FormData endpoints vs full V2 routing for reframe/interpolate/caption
- [ ] Add end-to-end regression test for MyMedia visibility after cloud generation
- [ ] Add frontend migration matrix doc for each tool endpoint and owner

---

## 🎭 Face System (Active Sprint)

See [docs/FACE_SYSTEM.md](FACE_SYSTEM.md) for full architecture.

### Implementation Status
| Component | Status | Notes |
|-----------|--------|-------|
| Image face swap (direct) | ✅ Done | `/face-swap` endpoint |
| Image face swap (profile) | ✅ Done | `/face-swap/profile` endpoint |
| Video face swap (direct) | ✅ Done | `/face-swap-video` endpoint |
| Video face swap (profile) | ✅ Done | `/face-swap-video/profile` endpoint |
| Face profiles (create/list/delete) | ✅ Done | `/api/face-profiles` CRUD |
| Face LoRA training UI | ✅ Done | Tab 3 in FaceSwapTool |
| FaceSwapTool.jsx (image + video UI) | ✅ Done | 3-tab component |
| insightface buffalo_l pre-loaded | ✅ Done | CUDA warm |

### Still TODO — Face System
| Priority | Task | Notes |
|----------|------|-------|
| ✅ DONE | Test image swap end-to-end (API) | 5 faces detected, swap produces 768x1344 PNG |
| ✅ DONE | Test video swap end-to-end (API) | 480x480 41-frame video swapped correctly |
| ✅ DONE | Test face profile create + swap (API) | Profile CRUD + profile-based swap working |
| ✅ DONE | Fix auth bug (JWKS exception + duplicate decode) | auth.py fixed, backend restarted |
| ✅ DONE | Fix FaceSwapTool.jsx fetch→apiFetch | 10 raw fetch() calls migrated |
| MED | Test LoRA training (200 steps, 5 photos) | OOM when ComfyUI loaded; needs free VRAM |
| MED | GFPGAN face enhancement (image quality post-swap) | Model present, not wired up |
| MED | Use trained face LoRA in ComfyUI T2I/T2V workflow | Integration missing |
| LOW | Face swap in generated video (auto after I2V job) | UX feature |

---

## ✅ Current Status: Core Features Complete

The main functionality is complete! All MEGA issues for core features are done:
- ✅ Credit System & Payments (MEGA #78)
- ✅ Real-Time Progress Tracking (MEGA #8)
- ✅ Auto-Upload to Storage (MEGA #7)
- ✅ Admin Panel (MEGA #84)
- ✅ Supabase Database (EPIC #91)
- ✅ API Keys & Webhooks (#62, #63)
- ⚠️ Public REST API v1 (#65) — partial: health/credits/API-key management work; generate, job status and download return 501 and never charge credits (#456)
- ✅ Retention Policy (#71)

---

## 📋 Open GitHub Issues (by priority)

### 🔴 High Priority
| Issue | Title | Labels | Notes |
|-------|-------|--------|-------|
| #51 | Video upscaling (480p → 4K) | frontend, backend | ✅ Closed — fast/balanced presets working; quality/SeedVR2 preset removed (#490) |

> **Note**: All GitHub issues (#29-70, #51) have been closed. No open issues remain in m0nklabs/oelala.

---

## 📊 Storage Status — MinIO Migration

> oelala-storage (Go) is being replaced by MinIO. See issue #127 and `docs/MINIO_MIGRATION_PLAN.md`.

| Phase | Description | Status |
|-------|-------------|--------|
| 1 | Install MinIO, create buckets, systemd | ⏳ Infra (not in PR) |
| 2 | Data migration (`mc mirror`) | ⏳ Infra (not in PR) |
| 3 | Rewrite `storage_client.py` → MinIO SDK | ✅ Done (PR #128) |
| 4 | Replace signed URLs → MinIO presigned | ✅ Done (PR #128) |
| 5 | Replace quota → Supabase-based | ✅ Done (PR #128) |
| 6 | Remove `b2_client.py`, B2 dual-write | ✅ Done (PR #128) |
| 7 | Frontend config, admin panel, Cloudflare | 🔄 Partial (PR #128, Cloudflare is infra) |
| 8 | Cleanup: dead code, docs | 🔄 In progress (PR #128) |
| 9 | Verify zero data loss | ⏳ Infra (requires live systems) |

---

## ✅ Recently Completed

### 2026-07-09
- [x] feat(frontend): migrated ALL remaining raw fetch() → apiFetch() across 14 tool files (50+ calls total)
- [x] Security: kept 3 fetch() calls intentionally raw (blob URLs + external user URLs — prevent JWT leakage)
- [x] Updated ROADMAP.md: marked 20+ completed features, fixed phase numbering, updated version history

### 2026-03-06
- [x] Face system E2E testing: image swap, video swap, profiles CRUD — all working
- [x] fix(auth): JWKS exception handling + duplicate JWT decode removal
- [x] fix(frontend): FaceSwapTool.jsx 10x fetch()→apiFetch() for auth
- [x] Upscale E2E testing: all 3 video presets + 4 image models verified
- [x] SeedVR2 OOM fix (resolution cap + memory management)

### 2026-03-05
- [x] oelala-storage: Webhook notification system (#10) — async dispatcher, HMAC signing, retry
- [x] oelala-storage: Fiber v2.52.10 → v2.52.12 security fix (DoS + predictable UUID CVEs)
- [x] oelala-storage: Issues #19, #20 closed (already resolved)
- [x] oelala: PR #109 (opencv bump) resolved, PR #107 (video upscaling dead code) closed + cleaned
- [x] oelala: rollup CVE fixed (4.53.3 → 4.59.0)
- [x] oelala: Dead upscaler files removed (-671 lines), upscale wired to send-to menu

### 2026-03-04
- [x] UI refactor: inline styles → CSS classes across 14 tool components
- [x] Added .form-range CSS for range sliders
- [x] Storage fallback fix (eager exists check before lazy streaming)
- [x] LoRA Stack dropdown fix (object access)
- [x] Motion prompt thinking strip improvement
- [x] httpx import fix in /generate-motion-prompt

### 2026-03-03
- [x] I2T UI restructure: removed Caption Mode buttons, added Generate Motion button
- [x] Two-step I2T pipeline (vision LLM + T2T motion model)

### 2026-03-02
- [x] I2I Face Processing Pipeline (IP-Adapter FaceID, FaceDetailer, GFPGAN)
- [x] CreationsPickerModal refactored from overlay to inline panel (all 7 tools)
- [x] CORS fix: explicit origins + Vary:Origin + CF cache bust
- [x] apiFetch migration for image loading in all 7 tools
- [x] ComfyUI Impact-Subpack + face_yolov8m.pt installed

### 2026-01-15
- [x] Retention policy business logic (#71)

### 2026-01-13
- [x] Video-to-Video style transfer (#50)

### 2026-01-12
- [x] Supabase Database Implementation (EPIC #91)
- [x] API key management, Webhooks, Admin tools, Auto-upload, Stripe

### 2026-01-11
- [x] Real-Time Queue & Progress (MEGA #8)
- [x] Public REST API v1 (#65) — partial only: health, credits and API-key management; generate/job status/download are 501 stubs since #456

### 2026-01-10
- [x] Admin Panel (MEGA #84), Auto-Upload (MEGA #7), WebSocket progress

---

## 🎯 Suggested Next Steps

Based on project priorities:

1. **Face system testing** - All code is built, needs end-to-end validation
2. **UI polish** - Continue CSS class migration for remaining inline styles
3. **MinIO migration** - Complete remaining infra phases (1, 2, 7-CF, 9)

---

## 🔮 v2 Backlog

### Unified Tool Parameter Components
> **When**: v2, or when adding new tools becomes copy-paste heavy
> **Why**: All 11 tools reuse the same UI patterns (prompt fields, model selectors, CFG sliders, seed inputs, file uploaders, advanced toggles) but each implements them inline. Duplicated code across ~22,000 lines.
> **What**: Extract shared components: `<PromptField>`, `<ModelSelector>`, `<ResolutionPicker>`, `<AdvancedToggle>`, `<FileUploader>`, `<CFGSlider>`, `<SeedInput>`. Each tool declares a config object; a `<ToolParamsRenderer>` renders the right components in order.
> **Risk**: High — touches all 11 tool files. Do after feature-freeze, not during active development.
> **Current mitigation**: CSS-level uniformity via `.grok-card`, `.form-group`, `.form-select` classes in App.css. Visual consistency is already there; this is a code-quality improvement.

---

## 🔮 Future: RunPod Multi-Endpoint Architecture

> **When**: When traffic volume justifies it (multiple concurrent users)
> **Why**: Current single endpoint downloads ALL models (~70GB) at startup even though each job only needs ~30GB

> **Retired 2026-10-01:** Wan 2.2 was retired from the product on 2026-10-01; references to it below are historical. See `docs/LEGACY.md`.

**Current** (low traffic): 1 endpoint `x2x496ymkidl3m` with all Wan 2.2 I2V + T2V models — **gone**: this endpoint was deleted 2026-10-01 when the Wan 2.2 family was retired (see `docs/LEGACY.md`)
**Future** (higher traffic): Split into dedicated endpoints per workflow family

| Endpoint | Models | Startup Download |
|----------|--------|-----------------|
| `oelala-cloud-i2v` | I2V high/low noise + CLIP Vision + shared core | ~42GB |
| `oelala-cloud-t2v` | T2V high/low noise + shared core | ~40GB |

**Benefits**: Faster cold starts (30GB less per endpoint), each endpoint only loads what it needs
**Trade-off**: 2x cold start probability at low traffic (each endpoint idles independently)
**Trigger**: Split when avg >5 jobs/hour sustained, or when cold start cost becomes a user complaint
