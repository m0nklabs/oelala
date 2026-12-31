# H3 Prompt Writer — provenance and update policy

Oelala owns the MiniMax H3 prompt-writing logic. The guides, system prompts,
reference-tag rules, prompt assembly, audit/repair and sequence helpers live in
`src/backend/generation/prompt_writer/`; there is **no runtime dependency** on the
upstream checkout or the hosted Prompt Writer app (no network fetch, no Python
import from outside the Oelala repository).

## Upstream source

| Field | Value |
| --- | --- |
| Repository | `https://github.com/m0nklabs/ComfyUI-MiniMaxH3-Prompt-Writer` |
| Commit | `f0013f3a5199f9240b12711d7cbfbe6c1e24364c` (`f0013f3`) |
| Commit date | 2026-12-24 |
| Release | Standalone 0.1.13, Writer core 0.5.2 |
| License | MIT (Copyright (c) 2026 H3 Prompt Writer contributors) — vendored at `src/backend/generation/prompt_writer/LICENSE` |
| Local reference checkout | operator `promptgen` clone (`ComfyUI-MiniMaxH3-Prompt-Writer`); read-only during vendoring. Absolute host paths are intentionally not recorded in this repository (rule 6). |

### Official guide sources

Both guide files in `src/backend/generation/prompt_writer/guides/` are vendored
verbatim from `MiniMaxAI/MiniMax-H3` at Hugging Face revision
`bfc8ed0353f5a9733be73e6b2c98ec0948195b86` (the upstream checkout normalizes
only `\r\n`/`\r` and a trailing newline before hashing):

- `VIDEO_PROMPT_WRITING_GUIDE_base_en.md` (T2VA, I2VA, FL2VA, L2VA):
  source SHA-256 `2cfebc096a6e08370f288d468d90b60f7f9bcb938f94bf090816e910e48e75fc`
- `VIDEO_PROMPT_WRITING_GUIDE_ref_en.md` (Reference):
  source SHA-256 `1e574f356716ad55612247ffb7bbccbcdb484ad96599d63c7dca1af186b1fab7`

`guides.py` records the source URL and hashes and refuses to load a guide whose
normalized content no longer matches. The H3 Image text-to-image/edit instructions
are adapted from the official `MiniMax-AI/MiniMax-H3-Image` skill at commit
`40850901ab938303b5274122b5f305ebc5b75c80`.

## Vendored file map

| Oelala module | Upstream origin | Notes |
| --- | --- | --- |
| `guides.py`, `guides/` | `backend/guides.py`, `guides/*.md` | Hash-verified guides and image guide text |
| `system_prompts.py` | `backend/system_prompts.py` | System wrappers and override validation |
| `references.py` | `backend/references.py` | Canonical reference tags and Reference policy |
| `text_normalization.py` | `backend/text_normalization.py` | Surrogate repair for user text |
| `prompt_audit.py` | `backend/prompt_audit.py` | Objective Reference prompt checks |
| `prompt_repair.py` | `backend/prompt_repair.py` | Narrow text correction and failure list |
| `assembly.py` | `backend/assembly.py` | Request assembly; session/media store replaced by Oelala's uploaded reference manifest |
| `sequence*.py` | `backend/sequence*.py` | Sequence planning, validation, repair, continuity and output checks |
| `context.py` | `backend/context.py` | Provider-independent token estimates only (GGUF context planner dropped) |
| `catalog.py` | new | Guardian model-list filtering for Oelala |
| `modes.py` | new | v2 `/v2/prompt-writer/*` mode ids, limits and validation |
| `media.py` | adapted from `backend/media.py` | ffmpeg frame sampling + PIL contact sheets; no PyAV dependency |
| `pipeline.py` | adapted from `backend/h3_pipeline.py` | Guardian text/vision wiring, reference analysis, single repair pass, sequence orchestration |
| `errors.py` | new | Shared error type replacing `models.contract.ModelError` |

Deliberately **not** vendored: Ollama/Direct GGUF/External llama.cpp/API provider
code, GGUF metadata and memory probing, ComfyUI node/workspace routes, and the
PyAV media encoder. Oelala reaches every model through Guardian; external/local
models are Guardian routes reached by model ID.

## Oelala adaptations

- Reference media resolves from the logged-in user's `POST /user/media/<type>`
  uploads (`/user/media/<plural>/<filename>`) through the storage client. Images
  and video contact sheets are analysed once by the configured Guardian **vision**
  model; the factual analyses are embedded in the Writer manifest. Audio is
  declared context only and is never analysed.
- All Guardian calls are text (`/v1/chat/completions`); the Writer model does not
  need to be a vision model for reference modes because the analyses carry the
  observations.
- Prompt and vision model ids are configuration-driven: no Guardian route id is
  committed. Set `H3_PROMPT_MODEL` / `VISION_MODEL` (and `GUARDIAN_MODEL` for
  non-H3 enhancement) or choose models in the admin AI settings; the frontend
  reads the configured defaults and choices from `GET /guardian/models`.
  Verified live 2026-12-30: Qwen 4 35B A3B Abliterated via Basalt accepts the
  H3 Writer guides and `image_url` content; the non-abliterated `@basalt` route
  is text-only in Guardian.

## Manual update procedure

1. In a read-only reference clone, `git fetch` and check out the desired
   upstream release commit. Confirm the MIT license and the release notes.
2. Copy `guides/VIDEO_PROMPT_WRITING_GUIDE_base_en.md` and
   `guides/VIDEO_PROMPT_WRITING_GUIDE_ref_en.md` into
   `src/backend/generation/prompt_writer/guides/` and update the source SHA-256
   values in `guides.py` if the upstream guides changed.
3. Port the changed upstream modules listed above. Keep the Oelala adaptations:
   no session/`STORE` dependency in `assembly.py`/`sequence.py`, no provider code,
   and keep the missing `session_id` fields out of manifests.
4. Update this document with the new commit, release version and guide hashes.
5. Run `pytest tests/test_prompt_writer_core.py tests/test_prompt_writer_api.py
   tests/test_prompt_writer_media.py`, the full backend suite, and
   `ruff check`/`ruff format --check` on changed Python files.

Verification is local and deterministic: `test_guides_match_the_pinned_source_hashes`
fails if a vendored guide no longer matches its recorded source hash.
