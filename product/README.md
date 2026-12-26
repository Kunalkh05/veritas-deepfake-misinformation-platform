# Veritas · AI-Powered Deepfake and Misinformation Detection Platform

Veritas separates three distinct questions on every submission:
1. **Media Forensics (`media`)**: Is there evidence of editing or synthesis across visual, temporal, audio, and AV alignment tracks?
2. **Contextual Fit (`context`)**: Does the caption match known provenance for *who, what, when, where, event, source,* and *possible omission*?
3. **Claim Verification (`claims` + `evidence`)**: What do dated, deduplicated source passages support, refute, conflict on, or leave unresolved?

No global truth percentage is ever invented. Every response conforms to versioned JSON Schema `1.0.0` (`schemas/report.v1.schema.json`).

## Fresh Setup (Apple Silicon M1, native arm64)

```sh
cd product
make setup
```

Minimal offline start (no external weights or network calls required):

```sh
.venv/bin/python -m veritas.cli analyze \
  --claim "This footage was recorded in Nagpur today" \
  --as-of "2026-12-25T12:00:00+05:30" \
  --use-fixtures
```

## Common Commands

| Task | Command |
|---|---|
| Unit & contract tests | `make test` |
| Procedural training/reload smoke | `make train-smoke` |
| Ablation & policy experiments | `make evaluate` |
| Full check suite | `make check` |
| Ingest JSONL or text evidence | `.venv/bin/python -m veritas.cli ingest path/to/file.jsonl` |
| Model provisioning status | `make provision` |
| Run loopback API server | `make run` (binds `127.0.0.1:8000`) |
| Build & run web UI | `cd web && npm run dev` (loopback `127.0.0.1:5173`) |
| SDK parity test | `VERITAS_URL=http://127.0.0.1:8000 node sdk/test/parity.mjs` |
| Mobile example | `VERITAS_URL=http://127.0.0.1:8000 node --experimental-strip-types mobile/client-example.ts` |
| Swap model provider | Pass custom `image_detector=` / `verifier=` to `Engine(...)` or call `engine.registry.set_active(task, asset_id)` |
| Clean generated caches | `make clean-local` |

## Documentation

- [Architecture](docs/architecture.md)
- [Model Cards](docs/model-cards.md)
- [Data & Split Discipline](docs/data.md)
- [API Usage (Python, curl, JS, Mobile, Extension)](docs/api-usage.md)
- [Deployment & Security Notes](docs/deployment.md)
- [Dependencies & Licenses](docs/licenses.md)
- [Research Decision Matrix](reports/research.csv)
- [Experiments Report](reports/experiments.md)
- [Verification Report](reports/run.json)
