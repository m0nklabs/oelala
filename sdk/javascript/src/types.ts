// ── Request / Response Types ──────────────────────────────────────

/** Generation type */
export type GenerationType = "text-to-image" | "text-to-video" | "image-to-video";

/** Job status */
export type JobStatusType = "queued" | "running" | "completed" | "failed";

/** Parameters for submitting a generation job */
export interface GenerateParams {
  type: GenerationType;
  prompt: string;
  negative_prompt?: string;
  width?: number;
  height?: number;
  steps?: number;
  cfg?: number;
  seed?: number;
  duration_seconds?: number;
  image_url?: string;
}

/** Response from the generate endpoint */
export interface GenerateResponse {
  job_id: string;
  status: string;
  credits_used: number;
  estimated_time_seconds?: number;
}

/** Job status response */
export interface JobStatus {
  job_id: string;
  status: JobStatusType;
  progress?: number;
  created_at: string;
  completed_at?: string;
  error?: string;
  result_url?: string;
  metadata?: Record<string, unknown>;
}

/** Credit balance response */
export interface CreditsResponse {
  balance: number;
  lifetime_purchased: number;
  lifetime_used: number;
}

/** Health check response */
export interface HealthResponse {
  status: string;
  version: string;
  timestamp: string;
}

/** Deep health check response */
export interface DeepHealthResponse {
  status: string;
  services: Record<string, unknown>;
  disk?: Record<string, unknown>;
  timestamp: string;
}

/** Webhook event payload */
export interface WebhookEvent {
  event: string;
  event_id: string;
  timestamp: string;
  data: Record<string, unknown>;
}

/** Options for wait_for_job */
export interface WaitOptions {
  /** Seconds between polls (default: 5) */
  pollInterval?: number;
  /** Maximum wait time in seconds (default: 600) */
  timeout?: number;
  /** Callback on each poll */
  onProgress?: (status: JobStatus) => void | Promise<void>;
}

/** Client configuration */
export interface OelalaClientConfig {
  /** Oelala API key (starts with `oelala_`) — authenticates `GET /api/v1/credits` and the v1 stubs; not used for V2 */
  apiKey?: string;
  /** Supabase JWT bearer token — required for `v2Generate`; also sent on the public V2 calls when set */
  accessToken?: string;
  /** API base URL (default: https://api.oelala.xyz) */
  baseUrl?: string;
  /** Request timeout in ms (default: 30000) */
  timeout?: number;
}

// ── V2 Generation API Types ───────────────────────────────────────

/** V2 operation (what the adapter does to the input) */
export type V2Operation =
  | "generate"
  | "transform"
  | "edit"
  | "upscale"
  | "interpolate"
  | "swap"
  | "caption"
  | "lipsync"
  | "inpaint";

/** V2 media type */
export type V2MediaType = "image" | "video" | "audio" | "text";

/** Where a V2 adapter runs */
export type V2ComputeTarget = "local" | "cloud" | "auto";

/** LoRA weight format a V2 adapter expects */
export type V2LoraFormat = "none" | "single" | "dual";

/** A single LoRA in a V2 generation request stack */
export interface V2LoraStackItem {
  name: string;
  strength?: number;
  /** High-noise variant name for dual-stage stacks */
  high?: string;
  /** Low-noise variant name for dual-stage stacks */
  low?: string;
}

/**
 * Request body for `POST /v2/generate` and `POST /v2/estimate`.
 *
 * Mirrors the runtime `GenerationRequest`: `operation` and `target_type` are
 * required, every other field falls back to the backend default when omitted.
 * `user_id` is absent on purpose — the backend sets it from the bearer token.
 */
export interface V2GenerationRequest {
  operation: V2Operation;
  target_type: V2MediaType;
  prompt?: string;
  negative_prompt?: string;
  seed?: number;
  steps?: number;
  cfg?: number;
  width?: number;
  height?: number;
  frames?: number;
  fps?: number;
  resolution?: string;
  aspect_ratio?: string;
  megapixels?: number;
  sampler?: string;
  scheduler?: string;
  loras?: V2LoraStackItem[];
  lightning?: boolean;
  quality_mode?: string;
  model_variant?: string;
  denoise?: number;
  strength?: number;
  /** Base64 or data-URI encoded input images */
  input_images?: string[];
  input_video?: string;
  input_videos?: string[];
  input_audio?: string;
  input_audios?: string[];
  guide_image?: string;
  adapter_hint?: string;
  instruction?: string;
  checkpoint?: string;
  edit_model?: string;
  audio_prompt?: string;
  face_id?: boolean;
  face_detailer?: boolean;
  face_restore?: boolean;
  face_id_weight?: number;
  input_mask?: string;
  feathering?: number;
  face_indices?: string;
  audio_mode?: string;
  voice?: string;
  audio_style?: string;
  duration?: number;
  speed?: number;
  pitch?: number;
  voice_sample_path?: string;
  lips_expression?: number;
  inference_steps?: number;
  v2v_mode?: string;
  preserve_motion?: boolean;
  upscale_model?: string;
  upscale_scale?: number;
  face_enhance?: boolean;
  upscale_preset?: string;
  interpolation_mode?: string;
  target_fps?: number;
  multiplier?: number;
  caption_mode?: string;
  detail_level?: number;
  include_negative?: boolean;
  include_motion?: boolean;
  frame_interval?: number;
  max_frames?: number;
}

/** Result of `POST /v2/generate` (mirrors runtime `GenerationResult`) */
export interface V2GenerationResult {
  prompt_id: string;
  status: string;
  compute_target: V2ComputeTarget;
  credits_used: number;
  runpod_job_id?: string | null;
  adapter_name: string;
  meta: Record<string, unknown>;
}

/** Constraints advertised by a V2 adapter (mirrors runtime `AdapterConstraints`) */
export interface V2AdapterConstraints {
  max_width: number;
  max_height: number;
  min_width: number;
  min_height: number;
  max_frames: number | null;
  resolution_step: number;
  resolution_presets: string[];
  aspect_ratios: string[];
  min_steps: number;
  max_steps: number;
  default_steps: number;
  default_cfg: number;
  supported_samplers: string[];
  supported_schedulers: string[];
  max_loras: number;
  supports_lightning: boolean;
  supports_negative_prompt: boolean;
  max_input_images: number;
  max_input_videos: number;
  max_input_audios: number;
  max_total_inputs: number | null;
  max_total_input_bytes: number | null;
  supports_reference_lists: boolean;
  requires_visual_reference: boolean;
  allowed_fps: number[];
  max_duration_seconds: number | null;
}

/** Metadata for one registered V2 adapter */
export interface V2AdapterInfo {
  name: string;
  model_family: string;
  supported_ops: V2Operation[];
  input_types: V2MediaType[];
  output_type: V2MediaType;
  compute: V2ComputeTarget;
  lora_format: V2LoraFormat;
  constraints: V2AdapterConstraints;
}

/** Response from `GET /v2/adapters` */
export interface V2AdaptersResponse {
  adapters: V2AdapterInfo[];
  count: number;
}

/** Response from `POST /v2/estimate` */
export interface V2EstimateResponse {
  adapter: string;
  credits_required: number;
  constraints: V2AdapterConstraints;
}
