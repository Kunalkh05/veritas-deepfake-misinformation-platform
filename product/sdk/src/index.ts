export type MediaAssessment = "manipulation_indicated" | "no_signal_detected" | "inconclusive";
export type ContextLabel = "consistent" | "misleading" | "insufficient_evidence" | "not_applicable";
export type ClaimVerdict =
  | "supported"
  | "refuted"
  | "conflicting_evidence"
  | "insufficient_evidence"
  | "not_checkable";
export type FusionPolicy = "evidence_only" | "always_included" | "relevance_gated";

export interface TrackSignal {
  track: string;
  modality: "image" | "video" | "audio" | "av" | "text";
  assessment: MediaAssessment;
  status: string;
  raw_score: number | null;
  calibrated_probability: number | null;
  calibration_status: string;
  coverage: number | null;
  quality: string | null;
  detail: string;
  provider: string | null;
  warnings: string[];
}

export interface EvidenceItem {
  id: string;
  source_id: string;
  passage_id: string;
  title: string;
  text: string;
  publisher: string;
  canonical_url: string | null;
  published_at: string | null;
  language: string;
  origin: string;
  stance: string;
  retrieval_score: number;
  excluded_reason: string | null;
}

export interface ClaimReport {
  id: string;
  text: string;
  language: string;
  verdict: ClaimVerdict;
  evidence_only_verdict: ClaimVerdict;
  fusion_policy_applied: string;
  explanation: string;
  evidence_ids: string[];
  conflicting_evidence_ids: string[];
  is_opinion: boolean;
  is_manipulation_claim: boolean;
}

export interface AnalysisReport {
  schema_version: string;
  request_id: string;
  created_at: string;
  as_of: string | null;
  provenance_tag: "live" | "sample_fixture" | "test_corpus";
  profile: string;
  fusion_policy: string;
  model_revisions: Record<string, string>;
  timings_ms: Record<string, number>;
  limitations: string[];
  warnings: string[];
  media: {
    present: boolean;
    media_type: "image" | "video" | "audio" | "none";
    sha256: string | null;
    overall_assessment: MediaAssessment;
    tracks: TrackSignal[];
  };
  context: {
    status: ContextLabel;
    summary: string;
    conflicts: string[];
    fields: Array<{
      field: string;
      status: ContextLabel;
      claimed: string | null;
      observed: string | null;
      reason: string;
    }>;
  };
  claims: ClaimReport[];
  evidence: EvidenceItem[];
  excluded_evidence: EvidenceItem[];
  summary: string;
}

export interface JobStatusResponse {
  job_id: string;
  state: "queued" | "running" | "completed" | "failed" | "cancelled";
  progress: number;
  poll_interval_ms: number;
  created_at: string;
  updated_at: string;
  expires_at: string;
  attempts: number;
  error: string | null;
  result: AnalysisReport | null;
}

export interface VeritasClientOptions {
  baseUrl?: string;
  apiToken?: string;
  ownerToken?: string;
}

export class VeritasClient {
  private readonly baseUrl: string;
  private readonly apiToken?: string;
  private readonly ownerToken?: string;

  constructor(options: VeritasClientOptions = {}) {
    this.baseUrl = (options.baseUrl ?? "http://127.0.0.1:8000").replace(/\/+$/, "");
    this.apiToken = options.apiToken;
    this.ownerToken = options.ownerToken;
  }

  private headers(extra: Record<string, string> = {}): Record<string, string> {
    const h: Record<string, string> = { ...extra };
    if (this.apiToken) h["Authorization"] = `Bearer ${this.apiToken}`;
    if (this.ownerToken) h["X-Veritas-Owner"] = this.ownerToken;
    return h;
  }

  private async handleResponse<T>(res: Response): Promise<T> {
    if (!res.ok) {
      let detail = `${res.status} ${res.statusText}`;
      try {
        const body = (await res.json()) as { detail?: string };
        if (body.detail) detail = body.detail;
      } catch {
        // leave default status text
      }
      throw new Error(`Veritas API error: ${detail}`);
    }
    return (await res.json()) as T;
  }

  async health(): Promise<Record<string, unknown>> {
    const res = await fetch(`${this.baseUrl}/health`, { headers: this.headers() });
    return this.handleResponse(res);
  }

  async listModels(): Promise<Record<string, unknown>> {
    const res = await fetch(`${this.baseUrl}/v1/models`, { headers: this.headers() });
    return this.handleResponse(res);
  }

  async verifyClaim(params: {
    claim: string;
    language?: string;
    as_of?: string;
    fusion_policy?: FusionPolicy;
    use_fixtures?: boolean;
    evidence?: Array<Record<string, unknown>>;
  }): Promise<AnalysisReport> {
    const res = await fetch(`${this.baseUrl}/v1/verify/claim`, {
      method: "POST",
      headers: this.headers({ "Content-Type": "application/json" }),
      body: JSON.stringify(params),
    });
    return this.handleResponse<AnalysisReport>(res);
  }

  async analyzeMedia(params: {
    file: Blob;
    filename: string;
    claim?: string;
    language?: string;
    as_of?: string;
    fusion_policy?: FusionPolicy;
    use_fixtures?: boolean;
    idempotencyKey?: string;
  }): Promise<AnalysisReport | JobStatusResponse> {
    const form = new FormData();
    form.append("file", params.file, params.filename);
    if (params.claim) form.append("claim", params.claim);
    if (params.language) form.append("language", params.language);
    if (params.as_of) form.append("as_of", params.as_of);
    if (params.fusion_policy) form.append("fusion_policy", params.fusion_policy);
    if (params.use_fixtures) form.append("use_fixtures", "true");
    const extra: Record<string, string> = {};
    if (params.idempotencyKey) extra["Idempotency-Key"] = params.idempotencyKey;
    const res = await fetch(`${this.baseUrl}/v1/analyze`, {
      method: "POST",
      headers: this.headers(extra),
      body: form,
    });
    return this.handleResponse<AnalysisReport | JobStatusResponse>(res);
  }

  async getJob(jobId: string): Promise<JobStatusResponse> {
    const res = await fetch(`${this.baseUrl}/v1/jobs/${encodeURIComponent(jobId)}`, {
      headers: this.headers(),
    });
    return this.handleResponse<JobStatusResponse>(res);
  }

  async deleteJob(jobId: string, cancel = false): Promise<{ job_id: string; action: string }> {
    const q = cancel ? "?cancel=true" : "";
    const res = await fetch(`${this.baseUrl}/v1/jobs/${encodeURIComponent(jobId)}${q}`, {
      method: "DELETE",
      headers: this.headers(),
    });
    return this.handleResponse(res);
  }

  async waitForJob(jobId: string, maxAttempts = 40): Promise<JobStatusResponse> {
    for (let i = 0; i < maxAttempts; i++) {
      const status = await this.getJob(jobId);
      if (status.state === "completed" || status.state === "failed" || status.state === "cancelled") {
        return status;
      }
      await new Promise((r) => setTimeout(r, status.poll_interval_ms || 300));
    }
    throw new Error(`Timed out waiting for job ${jobId}`);
  }
}
