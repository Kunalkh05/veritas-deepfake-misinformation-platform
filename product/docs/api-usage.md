# API & Client Usage Guide

## Endpoints
- `GET /health` — liveness, schema version, profile, store counts
- `GET /v1/models` — registered model manifests & availability
- `POST /v1/verify/claim` — synchronous JSON claim verification
- `POST /v1/analyze` — JSON claim or multipart media+claim (returns 200 sync or 202 async job)
- `POST /v1/detect/image` — synchronous image upload
- `POST /v1/detect/video` — async video upload (HTTP 202 + job ID)
- `POST /v1/detect/audio` — async audio upload (HTTP 202 + job ID)
- `POST /v1/verify/context` — multipart media + caption context check
- `GET /v1/jobs/{id}` — owner-scoped job poll
- `DELETE /v1/jobs/{id}?cancel=true|false` — owner-scoped cancel or delete

## Python (no server required)
```python
from veritas import Engine
engine = Engine()
report = engine.analyze(
    claim="This footage was recorded in Nagpur today",
    as_of="2026-12-25T12:00:00+05:30",
    use_fixtures=True,
)
print(report.to_dict())
```

## curl
```sh
curl -sS -X POST http://127.0.0.1:8000/v1/verify/claim \
  -H "Content-Type: application/json" \
  -d '{"claim":"Pune metro extension opened on 20 December 2026","as_of":"2026-12-25T12:00:00Z","use_fixtures":true}'
```

## TypeScript / Browser Extension
```ts
import { VeritasClient } from "@veritas/sdk";
const client = new VeritasClient({ baseUrl: "http://127.0.0.1:8000" });
const report = await client.verifyClaim({ claim: "...", as_of: "2026-12-25T12:00:00+05:30" });
```
For browser extensions, request host permission only for `http://127.0.0.1:8000/*` and never embed privileged API tokens.

## Mobile (React Native / Expo)
See [`mobile/client-example.ts`](../mobile/client-example.ts).
