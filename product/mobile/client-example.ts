// Mobile-compatible (React Native / Expo / Node) integration client.
// No privileged API keys are embedded in client code.

const API_BASE = process.env.VERITAS_URL || "http://127.0.0.1:8000";

interface MobileCheckResult {
  schemaVersion: string;
  mediaStatus: string;
  contextStatus: string;
  verdicts: Array<{ text: string; verdict: string; citations: number }>;
  warnings: string[];
}

export async function checkClaimOnMobile(
  claim: string,
  asOfIso: string,
  useFixtures = false
): Promise<MobileCheckResult> {
  const response = await fetch(`${API_BASE}/v1/verify/claim`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      claim,
      as_of: asOfIso,
      fusion_policy: "evidence_only",
      use_fixtures: useFixtures,
    }),
  });
  if (!response.ok) {
    throw new Error(`Request failed: ${response.status}`);
  }
  const report = (await response.json()) as {
    schema_version: string;
    media: { overall_assessment: string };
    context: { status: string };
    claims: Array<{ text: string; verdict: string; evidence_ids: string[] }>;
    warnings: string[];
  };
  return {
    schemaVersion: report.schema_version,
    mediaStatus: report.media.overall_assessment,
    contextStatus: report.context.status,
    verdicts: report.claims.map((c) => ({
      text: c.text,
      verdict: c.verdict,
      citations: c.evidence_ids.length,
    })),
    warnings: report.warnings,
  };
}

import { pathToFileURL } from "node:url";

if (process.argv[1] && import.meta.url === pathToFileURL(process.argv[1]).href) {
  checkClaimOnMobile(
    "This footage was recorded in Nagpur today",
    "2026-12-25T12:00:00+05:30",
    true
  ).then((res) => console.log(JSON.stringify(res, null, 2)));
}
