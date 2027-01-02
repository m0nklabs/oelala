import {
  AuthenticationError,
  InsufficientCreditsError,
  NotFoundError,
  OelalaError,
  RateLimitError,
  ServerError,
  ValidationError,
} from "./errors";
import type {
  CreditsResponse,
  DeepHealthResponse,
  GenerateParams,
  GenerateResponse,
  HealthResponse,
  JobStatus,
  OelalaClientConfig,
  V2AdaptersResponse,
  V2CatalogParams,
  V2CatalogResponse,
  V2EstimateResponse,
  V2GenerationRequest,
  V2GenerationResult,
  WaitOptions,
} from "./types";

const DEFAULT_BASE_URL = "https://api.oelala.xyz";
const DEFAULT_TIMEOUT = 30_000;
const SDK_VERSION = "0.1.0";

function stripTrailingSlashes(value: string): string {
  let end = value.length;
  while (end > 0 && value.charCodeAt(end - 1) === 47) {
    end -= 1;
  }
  return value.slice(0, end);
}

/**
 * Oelala API client for JavaScript/TypeScript.
 *
 * @example
 * ```ts
 * import { OelalaClient } from "@oelala/sdk";
 *
 * // V2 generation authenticates with a Supabase JWT bearer token.
 * const client = new OelalaClient({ accessToken: process.env.OELALA_ACCESS_TOKEN });
 *
 * const estimate = await client.v2Estimate({
 *   operation: "generate",
 *   target_type: "image",
 *   prompt: "a cat in space",
 * });
 * const result = await client.v2Generate({
 *   operation: "generate",
 *   target_type: "image",
 *   prompt: "a cat in space",
 * });
 * console.log(result.prompt_id, result.status);
 * ```
 *
 * The legacy v1 methods (`generate`, `getJob`, `waitForJob`, `download`)
 * target endpoints that currently return HTTP 501. Only `getCredits` and
 * `health` are implemented on the v1 surface, authenticated with an `oelala_`
 * API key via `X-API-Key`; API keys do not authenticate V2.
 */
export class OelalaClient {
  private readonly baseUrl: string;
  private readonly apiKey?: string;
  private readonly accessToken?: string;
  private readonly timeout: number;

  constructor(config: OelalaClientConfig) {
    if (config.apiKey !== undefined && !config.apiKey.startsWith("oelala_")) {
      throw new Error("API key must start with 'oelala_'");
    }
    if (config.accessToken !== undefined && config.accessToken.trim().length === 0) {
      throw new Error("accessToken must not be empty");
    }
    if (!config.apiKey && !config.accessToken) {
      throw new Error("Provide an apiKey and/or accessToken");
    }
    this.apiKey = config.apiKey;
    this.accessToken = config.accessToken;
    this.baseUrl = stripTrailingSlashes(config.baseUrl ?? DEFAULT_BASE_URL);
    this.timeout = config.timeout ?? DEFAULT_TIMEOUT;
  }

  // ── API Methods ──────────────────────────────────────────────

  /**
   * Submit a generation job to the legacy v1 stub endpoint.
   *
   * **Not implemented server-side:** `POST /api/v1/generate` currently returns
   * HTTP 501 for authenticated requests and never charges credits. Use
   * `v2Generate()` for the real V2 generation endpoint.
   *
   * @param params - Generation parameters
   * @returns Job ID and initial status
   */
  async generate(params: GenerateParams): Promise<GenerateResponse> {
    return this.post<GenerateResponse>("/api/v1/generate", params, this.apiKeyHeaders());
  }

  /**
   * Get the status of a v1 job (stub endpoint).
   *
   * **Not implemented server-side:** `GET /api/v1/jobs/{job_id}` returns HTTP
   * 501. There is no `/v2/jobs` resource either; V2 dispatch returns a
   * `prompt_id` and has no polling or download endpoint.
   *
   * @param jobId - The job ID from generate()
   */
  async getJob(jobId: string): Promise<JobStatus> {
    return this.get<JobStatus>(`/api/v1/jobs/${jobId}`, this.apiKeyHeaders());
  }

  /**
   * Poll a v1 job until it completes or fails (stub endpoint).
   *
   * This polls `GET /api/v1/jobs/{job_id}`, which currently returns HTTP 501,
   * so it throws `ServerError` immediately.
   *
   * @param jobId - The job ID to monitor
   * @param options - Polling configuration
   * @returns Final job status
   * @throws {OelalaError} If timeout is exceeded
   */
  async waitForJob(jobId: string, options?: WaitOptions): Promise<JobStatus> {
    const pollInterval = (options?.pollInterval ?? 5) * 1000;
    const timeoutMs = (options?.timeout ?? 600) * 1000;
    const start = Date.now();

    while (true) {
      const status = await this.getJob(jobId);

      if (options?.onProgress) {
        await Promise.resolve(options.onProgress(status));
      }

      if (status.status === "completed" || status.status === "failed") {
        return status;
      }

      const elapsed = Date.now() - start;
      if (elapsed + pollInterval > timeoutMs) {
        throw new OelalaError(
          `Job ${jobId} did not complete within ${timeoutMs / 1000}s (last status: ${status.status})`
        );
      }

      await sleep(pollInterval);
    }
  }

  /**
   * Download the result of a completed job.
   *
   * @param jobId - The completed job ID
   * @returns Response with the binary data (use .blob(), .arrayBuffer(), etc.)
   */
  async download(jobId: string): Promise<Response> {
    const response = await this.rawRequest(
      "GET",
      `/api/v1/jobs/${jobId}/download`,
      undefined,
      this.apiKeyHeaders()
    );
    if (!response.ok) {
      await this.handleError(response);
    }
    return response;
  }

  /**
   * Get current credit balance.
   *
   * Implemented on v1 and authenticated with the `oelala_` API key via
   * `X-API-Key` (not the V2 bearer token).
   */
  async getCredits(): Promise<CreditsResponse> {
    return this.get<CreditsResponse>("/api/v1/credits", this.apiKeyHeaders());
  }

  /**
   * Check API health (no auth required).
   */
  async health(): Promise<HealthResponse> {
    return this.get<HealthResponse>("/api/v1/health");
  }

  /**
   * Deep health check with service connectivity.
   */
  async healthDeep(): Promise<DeepHealthResponse> {
    return this.get<DeepHealthResponse>("/health/deep");
  }

  // ── V2 Generation API Methods ────────────────────────────────

  /**
   * Dispatch a generation request to the V2 core.
   *
   * Calls `POST /v2/generate` with `Authorization: Bearer <accessToken>`. The
   * endpoint requires a bearer token today; the SDK refuses to call it without
   * `accessToken`. The response is a dispatch ack (`prompt_id`, `status`, `compute_target`,
   * `credits_used`) — there is no `/v2/jobs` resource for polling or
   * downloading the result.
   *
   * @param request - The typed V2 generation request
   * @returns The dispatch result
   * @throws {AuthenticationError} If no bearer token is configured or HTTP 401
   */
  async v2Generate(request: V2GenerationRequest): Promise<V2GenerationResult> {
    return this.post<V2GenerationResult>(
      "/v2/generate",
      request,
      this.bearerHeaders({ required: true })
    );
  }

  /**
   * Estimate the credit cost of a V2 request without executing it.
   *
   * Calls `POST /v2/estimate`, which is public today: it works without a
   * bearer token, and the configured token (if any) is sent along.
   *
   * @param request - The typed V2 generation request to price
   * @returns The resolved adapter, credit cost and constraints
   */
  async v2Estimate(request: V2GenerationRequest): Promise<V2EstimateResponse> {
    return this.post<V2EstimateResponse>("/v2/estimate", request, this.bearerHeaders());
  }

  /**
   * List the registered V2 adapters and their constraints.
   *
   * Calls `GET /v2/adapters`, which is public today: it works without a bearer
   * token, and the configured token (if any) is sent along.
   */
  async v2Adapters(): Promise<V2AdaptersResponse> {
    return this.get<V2AdaptersResponse>("/v2/adapters", this.bearerHeaders());
  }

  /**
   * Read the public V2 model and workflow catalog.
   *
   * Calls `GET /v2/catalog`, which is public today: it works without a bearer
   * token, and the configured token (if any) is sent along. No credits are
   * charged and no generation backend is called. Both filters are optional:
   * `family` filters all sections (case-insensitive, common spelling aliases
   * matched) and `role` selects `all` (default), `adapters`, `loras` or
   * `inventory`.
   *
   * @param params - Optional catalog filters
   * @returns Adapters, LoRAs, inventory, enums and counts
   */
  async v2Catalog(params?: V2CatalogParams): Promise<V2CatalogResponse> {
    const query = new URLSearchParams();
    if (params?.family) query.set("family", params.family);
    if (params?.role) query.set("role", params.role);
    const queryString = query.toString();
    return this.get<V2CatalogResponse>(
      queryString ? `/v2/catalog?${queryString}` : "/v2/catalog",
      this.bearerHeaders()
    );
  }

  // ── Convenience Methods ──────────────────────────────────────

  /** Shortcut for the v1 `/api/v1/generate` stub (returns HTTP 501) */
  async textToImage(prompt: string, options?: Partial<GenerateParams>): Promise<GenerateResponse> {
    return this.generate({ type: "text-to-image", prompt, ...options });
  }

  /** Shortcut for the v1 `/api/v1/generate` stub (returns HTTP 501) */
  async textToVideo(prompt: string, options?: Partial<GenerateParams>): Promise<GenerateResponse> {
    return this.generate({ type: "text-to-video", prompt, ...options });
  }

  /** Shortcut for the v1 `/api/v1/generate` stub (returns HTTP 501) */
  async imageToVideo(
    prompt: string,
    imageUrl: string,
    options?: Partial<GenerateParams>
  ): Promise<GenerateResponse> {
    return this.generate({ type: "image-to-video", prompt, image_url: imageUrl, ...options });
  }

  // ── Internal ─────────────────────────────────────────────────

  private apiKeyHeaders(): Record<string, string> {
    if (!this.apiKey) {
      throw new AuthenticationError(
        "This v1 API request requires an API key. Pass apiKey: 'oelala_...' to OelalaClient."
      );
    }
    return { "X-API-Key": this.apiKey };
  }

  private bearerHeaders(options: { required?: boolean } = {}): Record<string, string> {
    if (this.accessToken) {
      return { Authorization: `Bearer ${this.accessToken}` };
    }
    if (options.required) {
      throw new AuthenticationError(
        "V2 generation (POST /v2/generate) requires a Supabase JWT bearer token. Pass accessToken: '<jwt>' to OelalaClient; oelala_ API keys only authenticate /api/v1/credits and /api/v1/health. GET /v2/adapters, GET /v2/catalog and POST /v2/estimate are public."
      );
    }
    return {};
  }

  private async get<T>(path: string, headers?: Record<string, string>): Promise<T> {
    const response = await this.rawRequest("GET", path, undefined, headers);
    if (!response.ok) await this.handleError(response);
    return response.json() as Promise<T>;
  }

  private async post<T>(
    path: string,
    body: unknown,
    headers?: Record<string, string>
  ): Promise<T> {
    const response = await this.rawRequest("POST", path, body, headers);
    if (!response.ok) await this.handleError(response);
    return response.json() as Promise<T>;
  }

  private async rawRequest(
    method: string,
    path: string,
    body?: unknown,
    headers: Record<string, string> = {}
  ): Promise<Response> {
    const controller = new AbortController();
    const timer = setTimeout(() => controller.abort(), this.timeout);

    try {
      return await fetch(`${this.baseUrl}${path}`, {
        method,
        headers: {
          "Content-Type": "application/json",
          Accept: "application/json",
          "User-Agent": `oelala-js/${SDK_VERSION}`,
          ...headers,
        },
        body: body ? JSON.stringify(body) : undefined,
        signal: controller.signal,
      });
    } finally {
      clearTimeout(timer);
    }
  }

  private async handleError(response: Response): Promise<never> {
    let body: Record<string, unknown> | undefined;
    try {
      body = await response.json();
    } catch {
      // ignore parse failures
    }
    const detail = (body as { detail?: string })?.detail ?? response.statusText;
    const msg = `HTTP ${response.status}: ${detail}`;

    switch (response.status) {
      case 401:
        throw new AuthenticationError(msg, body);
      case 402:
        throw new InsufficientCreditsError(msg, body);
      case 404:
        throw new NotFoundError(msg, body);
      case 422:
        throw new ValidationError(msg, body);
      case 429: {
        const retryAfter = response.headers.get("Retry-After");
        throw new RateLimitError(msg, retryAfter ? Number(retryAfter) : undefined, body);
      }
      default:
        if (response.status >= 500) {
          throw new ServerError(msg, response.status, body);
        }
        throw new OelalaError(msg, response.status, body);
    }
  }
}

function sleep(ms: number): Promise<void> {
  return new Promise((resolve) => setTimeout(resolve, ms));
}
