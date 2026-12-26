// Minimal SDK parity check against a live local Veritas server.
// Usage: VERITAS_URL=http://127.0.0.1:8000 node sdk/test/parity.mjs
import { VeritasClient } from "../dist/index.js";

const baseUrl = process.env.VERITAS_URL || "http://127.0.0.1:8000";
const client = new VeritasClient({ baseUrl, ownerToken: "sdk-parity-owner" });

const health = await client.health();
if (health.status !== "ok") {
  throw new Error(`Unexpected health payload: ${JSON.stringify(health)}`);
}

const report = await client.verifyClaim({
  claim: "This footage was recorded in Nagpur today",
  as_of: "2026-12-25T12:00:00+05:30",
  fusion_policy: "evidence_only",
  use_fixtures: true,
});

const required = ["schema_version", "request_id", "media", "context", "claims", "evidence"];
for (const key of required) {
  if (!(key in report)) {
    throw new Error(`Missing required field in SDK response: ${key}`);
  }
}
if (!Array.isArray(report.claims) || report.claims.length === 0) {
  throw new Error("Expected at least 1 extracted claim");
}
console.log(
  JSON.stringify(
    {
      sdk_parity: "passed",
      schema_version: report.schema_version,
      fusion_policy: report.fusion_policy,
      media_overall: report.media.overall_assessment,
      context_status: report.context.status,
      claim_verdicts: report.claims.map((c) => c.verdict),
      evidence_count: report.evidence.length,
    },
    null,
    2
  )
);
