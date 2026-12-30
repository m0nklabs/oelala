### Added
- Vendored MiniMax H3 Prompt Writer core under `src/backend/generation/prompt_writer/` (guides, system prompts, reference-tag rules, assembly, audit/repair, sequence helpers, MIT license and provenance in `docs/PROMPT_WRITER_PROVENANCE.md`) with no runtime dependency on the upstream checkout or hosted app.
- `GET /v2/prompt-writer/modes` and `POST /v2/prompt-writer/generate`: all H3 Video modes (T2VA, I2VA, FL2VA, L2VA, Reference), H3 Image/Edit, Sequence, Music 3 caption and lyrics, with queue jobs, user-scoped `/llm-job` polling, uploaded `/user/media` reference resolution, Guardian vision analyses of images and video contact sheets, and audio as declared-only context.
- Per-purpose Guardian model settings (`h3_prompt_model`, `vision_model`) in `/api/admin/ai-settings` and the Admin System tab, defaulting to verified Qwen 4 Abliterated via Basalt (`ai-kvm2-local/qwen/qwen4-35b-a3b-abliterated@basalt`); `H3_PROMPT_MODEL` / `VISION_MODEL` env overrides remain supported.
- Reusable multi-image Guardian vision helpers (`analyze_vision_content`, `analyze_images_with_vision`).

### Changed
- `target_model=minimax_h3` requests on `/generate-prompt` now use the vendored Writer builder and guide-verified system prompts instead of the simplified `DEFAULT_H3_PROMPT_SYSTEM`; the existing response contract and template fallback are preserved.
- Vision callers (`caption-image`, `/api/analyze-*`, `/guardian/status`) now use the configured vision model; `/guardian/status` reports H3/vision model availability.
- Queue jobs carry `user_id`, and `/llm-job/{job_id}` returns 404 for another user's job.
- Backend version bumped to `1.0.9`.
- Admin System tab model dropdowns now read/write `llm_model` (previously a nonexistent `ollama_model` field) and list Qwen4 Basalt routes.

### Fixed
- Image analysis helper accepts multiple text/image content blocks without new provider code.
- Removed the legacy `/ollama/status` alias and `OLLAMA_BASE`/`OLLAMA_MODEL` fallbacks (Guardian is the single LLM gateway); `.env.example` documents the optional per-purpose model overrides.
- Agent docs synced after adding the H3 Prompt Writer ownership/update rule to `AGENTS.md`.
