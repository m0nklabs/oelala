### Added
- Vendored MiniMax H3 Prompt Writer core under `src/backend/generation/prompt_writer/` (guides, system prompts, reference-tag rules, assembly, audit/repair, sequence helpers, MIT license and provenance in `docs/PROMPT_WRITER_PROVENANCE.md`) with no runtime dependency on the upstream checkout or hosted app.
- `GET /v2/prompt-writer/modes` and `POST /v2/prompt-writer/generate`: all H3 Video modes (T2VA, I2VA, FL2VA, L2VA, Reference), H3 Image/Edit, Sequence, Music 3 caption and lyrics, with queue jobs, user-scoped `/llm-job` polling, uploaded `/user/media` reference resolution, Guardian vision analyses of images and video contact sheets, and audio as declared-only context.
- Per-purpose Guardian model settings (`llm_model`, `h3_prompt_model`, `vision_model`) in `/api/admin/ai-settings` and the Admin System tab. No Guardian model id is committed: set `H3_PROMPT_MODEL` / `VISION_MODEL` (and `GUARDIAN_MODEL` for non-H3 enhancement) or choose models in Admin AI settings. Without a configured prompt or vision model, `/v2/prompt-writer/generate` fails with `MODEL_NOT_CONFIGURED` and vision calls return 503 instead of calling Guardian with a stale route id.
- `GET /guardian/models`: configured prompt/vision/enhancement defaults plus filtered Guardian model choices for the frontend.
- Reusable multi-image Guardian vision helpers (`analyze_vision_content`, `analyze_images_with_vision`).

### Changed
- `target_model=minimax_h3` requests on `/generate-prompt` now use the vendored Writer builder and guide-verified system prompts instead of the simplified `DEFAULT_H3_PROMPT_SYSTEM`; the existing response contract and template fallback are preserved.
- Vision callers (`caption-image`, `/api/analyze-*`, `/guardian/status`) now use the configured vision model; `/guardian/status` reports H3/vision model availability.
- Queue jobs carry `user_id`, and `/llm-job/{job_id}` returns 404 for another user's job.
- Backend version bumped to `1.0.9`.
- Admin System tab model dropdowns now read/write `llm_model` (previously a nonexistent `ollama_model` field) and list configured Guardian prompt, vision and enhancement candidates.
- Prompt Generator and Image to Text read H3 prompt, vision and enhancement models/defaults from `GET /guardian/models` instead of hardcoded frontend constants; static enhancement lists remain only as a fallback when Guardian lists are empty, and the removed shared H3/vision constants had no other importers.
- `GUARDIAN_BASE_URL` (falling back to `GUARDIAN_BASE`) has no committed localhost default; a missing Guardian base URL returns an actionable 503/job error instead of targeting `localhost:11434`.

### Fixed
- Image analysis helper accepts multiple text/image content blocks without new provider code.
- Guardian non-retryable chat errors include a short response-body excerpt; the legacy H3 refine path keeps the revision instruction verbatim and carries style/motion context in the creative brief so near-limit instructions still reach the LLM.
- Removed the legacy `/ollama/status` alias and `OLLAMA_BASE`/`OLLAMA_MODEL` fallbacks (Guardian is the single LLM gateway); `.env.example` documents the optional per-purpose model overrides.
- Agent docs synced after adding the H3 Prompt Writer ownership/update rule to `AGENTS.md`.
