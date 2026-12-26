import { FormEvent, useEffect, useMemo, useRef, useState } from "react";

type TabId = "media" | "context" | "claims" | "developer";

interface TrackSignal {
  track: string;
  modality: string;
  assessment: "manipulation_indicated" | "no_signal_detected" | "inconclusive";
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

interface EvidenceItem {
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

interface ClaimReport {
  id: string;
  text: string;
  language: string;
  verdict: string;
  evidence_only_verdict: string;
  fusion_policy_applied: string;
  fusion_decision_path: string[];
  explanation: string;
  evidence_ids: string[];
  conflicting_evidence_ids: string[];
  is_opinion: boolean;
  is_manipulation_claim: boolean;
}

interface ContextField {
  field: string;
  status: string;
  claimed: string | null;
  observed: string | null;
  reason: string;
}

interface AnalysisReport {
  schema_version: string;
  request_id: string;
  created_at: string;
  as_of: string | null;
  provenance_tag: string;
  profile: string;
  fusion_policy: string;
  timings_ms: Record<string, number>;
  limitations: string[];
  warnings: string[];
  media: {
    present: boolean;
    media_type: string;
    sha256: string | null;
    overall_assessment: string;
    tracks: TrackSignal[];
  };
  context: {
    status: string;
    summary: string;
    conflicts: string[];
    fields: ContextField[];
  };
  claims: ClaimReport[];
  evidence: EvidenceItem[];
  excluded_evidence: EvidenceItem[];
  summary: string;
}

interface JobResponse {
  job_id: string;
  state: "queued" | "running" | "completed" | "failed" | "cancelled";
  progress: number;
  poll_interval_ms: number;
  error: string | null;
  result: AnalysisReport | null;
}

function safeHref(url: string | null): string | null {
  if (!url) return null;
  try {
    const u = new URL(url);
    return u.protocol === "https:" || u.protocol === "http:" ? u.toString() : null;
  } catch {
    return null;
  }
}

function statusClass(val: string): string {
  if (["refuted", "manipulation_indicated", "misleading", "failed"].includes(val)) return "badge badge-warn";
  if (["conflicting_evidence", "inconclusive", "insufficient_evidence", "unavailable"].includes(val)) return "badge badge-muted";
  if (["supported", "consistent"].includes(val)) return "badge badge-neutral";
  return "badge badge-muted";
}

export default function App() {
  const [file, setFile] = useState<File | null>(null);
  const [claim, setClaim] = useState("");
  const [language, setLanguage] = useState("auto");
  const [asOf, setAsOf] = useState("2026-12-25T12:00:00+05:30");
  const [policy, setPolicy] = useState("evidence_only");
  const [useFixtures, setUseFixtures] = useState(false);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [activeJob, setActiveJob] = useState<JobResponse | null>(null);
  const [report, setReport] = useState<AnalysisReport | null>(null);
  const [tab, setTab] = useState<TabId>("claims");
  const [statusMessage, setStatusMessage] = useState("Ready. Submit media or a claim to analyze.");
  const pollTimer = useRef<number | null>(null);

  const previewUrl = useMemo(() => (file ? URL.createObjectURL(file) : null), [file]);
  useEffect(() => {
    return () => {
      if (previewUrl) URL.revokeObjectURL(previewUrl);
      if (pollTimer.current) window.clearTimeout(pollTimer.current);
    };
  }, [previewUrl]);

  const curlSnippet = useMemo(() => {
    if (file) {
      return `curl -X POST http://127.0.0.1:8000/v1/analyze \\
  -F "file=@${file.name}" \\
  -F "claim=${claim || ""}" \\
  -F "as_of=${asOf}" \\
  -F "fusion_policy=${policy}"`;
    }
    return `curl -X POST http://127.0.0.1:8000/v1/verify/claim \\
  -H "Content-Type: application/json" \\
  -d '${JSON.stringify({
      claim: claim || "This footage was recorded in Nagpur today",
      as_of: asOf || undefined,
      fusion_policy: policy,
      use_fixtures: useFixtures,
    })}'`;
  }, [file, claim, asOf, policy, useFixtures]);

  async function pollJob(jobId: string) {
    try {
      const res = await fetch(`/v1/jobs/${encodeURIComponent(jobId)}`);
      if (!res.ok) throw new Error(`Job poll failed (${res.status})`);
      const data = (await res.json()) as JobResponse;
      setActiveJob(data);
      setStatusMessage(`Job ${data.state} (${Math.round(data.progress * 100)}%)`);
      if (data.state === "completed" && data.result) {
        setReport(data.result);
        setLoading(false);
        return;
      }
      if (data.state === "failed" || data.state === "cancelled") {
        setError(data.error || `Job ${data.state}`);
        setLoading(false);
        return;
      }
      pollTimer.current = window.setTimeout(() => pollJob(jobId), data.poll_interval_ms || 400);
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
      setLoading(false);
    }
  }

  async function handleSubmit(e: FormEvent) {
    e.preventDefault();
    setError(null);
    setReport(null);
    setActiveJob(null);
    if (!file && !claim.trim()) {
      setError("Enter a claim or select an image, audio, or short video file.");
      return;
    }
    setLoading(true);
    setStatusMessage("Submitting analysis request...");
    try {
      let res: Response;
      if (file) {
        const form = new FormData();
        form.append("file", file);
        if (claim.trim()) form.append("claim", claim.trim());
        if (language !== "auto") form.append("language", language);
        if (asOf.trim()) form.append("as_of", asOf.trim());
        form.append("fusion_policy", policy);
        if (useFixtures) form.append("use_fixtures", "true");
        res = await fetch("/v1/analyze", { method: "POST", body: form });
      } else {
        res = await fetch("/v1/verify/claim", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            claim: claim.trim(),
            language: language === "auto" ? undefined : language,
            as_of: asOf.trim() || undefined,
            fusion_policy: policy,
            use_fixtures: useFixtures,
          }),
        });
      }
      if (res.status === 202) {
        const job = (await res.json()) as JobResponse;
        setActiveJob(job);
        await pollJob(job.job_id);
        return;
      }
      if (!res.ok) {
        let msg = `Request failed (${res.status})`;
        try {
          const body = (await res.json()) as { detail?: string };
          if (body.detail) msg = body.detail;
        } catch {
          // keep default message
        }
        throw new Error(msg);
      }
      const data = (await res.json()) as AnalysisReport;
      setReport(data);
      setStatusMessage("Analysis completed.");
      setTab(data.media.present ? "media" : "claims");
      setLoading(false);
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
      setStatusMessage("Request failed.");
      setLoading(false);
    }
  }

  async function handleCancelOrDelete(cancelOnly: boolean) {
    if (!activeJob) return;
    if (pollTimer.current) window.clearTimeout(pollTimer.current);
    const res = await fetch(`/v1/jobs/${encodeURIComponent(activeJob.job_id)}${cancelOnly ? "?cancel=true" : ""}`, {
      method: "DELETE",
    });
    if (res.ok) {
      setActiveJob(null);
      setReport(null);
      setLoading(false);
      setStatusMessage(cancelOnly ? "Job cancelled." : "Job deleted.");
    }
  }

  function loadSample() {
    setFile(null);
    setClaim("This footage was recorded in Nagpur today");
    setLanguage("auto");
    setAsOf("2026-12-25T12:00:00+05:30");
    setPolicy("evidence_only");
    setUseFixtures(true);
    setStatusMessage("Loaded sample test-corpus investigation (clearly labeled fixture provenance).");
  }

  function exportJson() {
    if (!report) return;
    const blob = new Blob([JSON.stringify(report, null, 2)], { type: "application/json" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = `${report.request_id}.json`;
    a.click();
    URL.revokeObjectURL(url);
  }

  return (
    <div className="shell">
      <header className="topbar">
        <div>
          <h1>Veritas</h1>
          <p className="subtitle">Independent media forensics &amp; dated evidence verification</p>
        </div>
        <button type="button" className="btn-secondary" onClick={loadSample}>
          Load Sample (Test Fixture)
        </button>
      </header>

      <main className="layout">
        <section className="card" aria-label="Submit analysis">
          <form onSubmit={handleSubmit} className="stack">
            <div>
              <label htmlFor="claim-input">Claim or caption (English, Hindi, Marathi, Hinglish)</label>
              <textarea
                id="claim-input"
                rows={3}
                value={claim}
                onChange={(e) => setClaim(e.target.value)}
                placeholder="Paste a factual claim or media caption (e.g., पुणे मेट्रोचा नवीन टप्पा 2026 मध्ये सुरू झाला)..."
              />
            </div>

            <div className="field-grid">
              <div>
                <label htmlFor="media-input">Optional media (image, short video, audio)</label>
                <input
                  id="media-input"
                  type="file"
                  accept="image/*,video/*,audio/*"
                  onChange={(e) => setFile(e.target.files?.[0] ?? null)}
                />
              </div>
              <div>
                <label htmlFor="lang-select">Language hint</label>
                <select id="lang-select" value={language} onChange={(e) => setLanguage(e.target.value)}>
                  <option value="auto">Auto-detect</option>
                  <option value="en">English (en)</option>
                  <option value="hi">Hindi (hi)</option>
                  <option value="mr">Marathi (mr)</option>
                  <option value="hi-Latn">Hinglish (hi-Latn)</option>
                </select>
              </div>
              <div>
                <label htmlFor="asof-input">Reference time (as_of ISO 8601)</label>
                <input id="asof-input" type="text" value={asOf} onChange={(e) => setAsOf(e.target.value)} />
              </div>
              <div>
                <label htmlFor="policy-select">Fusion policy</label>
                <select id="policy-select" value={policy} onChange={(e) => setPolicy(e.target.value)}>
                  <option value="evidence_only">evidence_only (default safe)</option>
                  <option value="relevance_gated">relevance_gated (experimental)</option>
                  <option value="always_included">always_included (baseline comparator)</option>
                </select>
              </div>
            </div>

            <label className="checkbox-row">
              <input
                type="checkbox"
                checked={useFixtures}
                onChange={(e) => setUseFixtures(e.target.checked)}
              />
              <span>Include isolated local test-corpus fixtures (labeled <code>local_fixture</code>)</span>
            </label>

            {previewUrl && file && (
              <div className="preview-box">
                <p className="meta">Selected: {file.name} ({Math.round(file.size / 1024)} KB)</p>
                {file.type.startsWith("image/") && <img src={previewUrl} alt="Uploaded media preview" />}
                {file.type.startsWith("video/") && <video src={previewUrl} controls preload="metadata" />}
                {file.type.startsWith("audio/") && <audio src={previewUrl} controls />}
              </div>
            )}

            <div className="actions">
              <button type="submit" className="btn-primary" disabled={loading}>
                {loading ? "Analyzing..." : "Analyze"}
              </button>
              {activeJob && (
                <>
                  <button type="button" className="btn-secondary" onClick={() => handleCancelOrDelete(true)}>
                    Cancel Job
                  </button>
                  <button type="button" className="btn-secondary" onClick={() => handleCancelOrDelete(false)}>
                    Delete Job
                  </button>
                </>
              )}
              {report && (
                <button type="button" className="btn-secondary" onClick={exportJson}>
                  Export JSON
                </button>
              )}
            </div>
          </form>

          <div role="status" aria-live="polite" className="status-line">
            {statusMessage}
          </div>
          {error && (
            <div role="alert" className="error-box">
              {error}
            </div>
          )}
        </section>

        {report && (
          <section className="card" aria-label="Analysis results">
            <div className="result-header">
              <div>
                <h2>Report {report.request_id}</h2>
                <p className="meta">
                  Provenance: <strong>{report.provenance_tag}</strong> · Policy: <code>{report.fusion_policy}</code> · Schema v{report.schema_version}
                </p>
              </div>
              <p className="summary">{report.summary}</p>
            </div>

            {report.warnings.length > 0 && (
              <div className="notice" role="note">
                {report.warnings.map((w, i) => (
                  <p key={i}>Warning: {w}</p>
                ))}
              </div>
            )}

            <nav className="tabs" role="tablist" aria-label="Result axes">
              {(["claims", "context", "media", "developer"] as TabId[]).map((t) => (
                <button
                  key={t}
                  role="tab"
                  type="button"
                  aria-selected={tab === t}
                  className={tab === t ? "tab active" : "tab"}
                  onClick={() => setTab(t)}
                >
                  {t === "claims" ? `Claims (${report.claims.length})` : t === "context" ? "Context" : t === "media" ? "Media" : "Developer API"}
                </button>
              ))}
            </nav>

            {tab === "media" && (
              <div className="stack">
                <p>
                  Overall media assessment: <span className={statusClass(report.media.overall_assessment)}>{report.media.overall_assessment}</span>
                </p>
                {report.media.tracks.length === 0 ? (
                  <p className="meta">No media file submitted. Media assessment is inconclusive/not applicable.</p>
                ) : (
                  report.media.tracks.map((tr) => (
                    <article key={`${tr.track}-${tr.modality}`} className="item">
                      <div className="item-head">
                        <strong>{tr.track} ({tr.modality})</strong>
                        <span className={statusClass(tr.assessment)}>{tr.assessment}</span>
                      </div>
                      <p className="meta">
                        status={tr.status} · raw_score={tr.raw_score ?? "null"} · calibrated={tr.calibrated_probability ?? "null"} ({tr.calibration_status}) · coverage={tr.coverage ?? "null"}
                      </p>
                      <p>{tr.detail}</p>
                    </article>
                  ))
                )}
              </div>
            )}

            {tab === "context" && (
              <div className="stack">
                <p>
                  Context status: <span className={statusClass(report.context.status)}>{report.context.status}</span>
                </p>
                <p>{report.context.summary}</p>
                {report.context.fields.map((f) => (
                  <article key={f.field} className="item">
                    <div className="item-head">
                      <strong>{f.field}</strong>
                      <span className={statusClass(f.status)}>{f.status}</span>
                    </div>
                    <p className="meta">claimed={f.claimed ?? "—"} · observed={f.observed ?? "—"}</p>
                    <p>{f.reason}</p>
                  </article>
                ))}
              </div>
            )}

            {tab === "claims" && (
              <div className="stack">
                {report.claims.length === 0 ? (
                  <p className="meta">No factual claims extracted.</p>
                ) : (
                  report.claims.map((cl) => (
                    <article key={cl.id} className="item">
                      <div className="item-head">
                        <strong>{cl.text}</strong>
                        <span className={statusClass(cl.verdict)}>{cl.verdict}</span>
                      </div>
                      <p className="meta">lang={cl.language} · evidence_only={cl.evidence_only_verdict} · policy={cl.fusion_policy_applied}</p>
                      <p>{cl.explanation}</p>
                      <details>
                        <summary>Method details &amp; citations ({cl.evidence_ids.length})</summary>
                        <p className="meta">Decision path: {cl.fusion_decision_path.join(" → ")}</p>
                      </details>
                    </article>
                  ))
                )}
                <h3>Retrieved Evidence ({report.evidence.length})</h3>
                {report.evidence.map((ev) => {
                  const href = safeHref(ev.canonical_url);
                  return (
                    <article key={ev.id} className="item">
                      <div className="item-head">
                        <strong>[{ev.id}] {ev.title || ev.publisher}</strong>
                        <span className="badge badge-muted">{ev.stance}</span>
                      </div>
                      <p className="meta">
                        {ev.publisher} · {ev.published_at ?? "undated"} · origin={ev.origin} · lang={ev.language}
                      </p>
                      <p>{ev.text}</p>
                      {href && (
                        <a href={href} target="_blank" rel="noopener noreferrer">
                          Source link
                        </a>
                      )}
                    </article>
                  );
                })}
                {report.excluded_evidence.length > 0 && (
                  <details>
                    <summary>Excluded evidence ({report.excluded_evidence.length})</summary>
                    {report.excluded_evidence.map((ev) => (
                      <p key={ev.id} className="meta">
                        {ev.source_id} ({ev.published_at ?? "undated"}): {ev.excluded_reason}
                      </p>
                    ))}
                  </details>
                )}
              </div>
            )}

            {tab === "developer" && (
              <div className="stack">
                <p className="meta">Equivalent local API request:</p>
                <pre className="code-block">{curlSnippet}</pre>
                <details>
                  <summary>Limitations</summary>
                  <ul>
                    {report.limitations.map((l, idx) => (
                      <li key={idx}>{l}</li>
                    ))}
                  </ul>
                </details>
              </div>
            )}
          </section>
        )}
      </main>
    </div>
  );
}
