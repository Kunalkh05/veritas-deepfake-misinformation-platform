# Deployment, Security & Operating Costs

- **Default bind:** Loopback (`127.0.0.1:8000`). The CLI refuses non-loopback binds unless `VERITAS_API_TOKEN` is set.
- **Public retrieval:** Disabled by default (`VERITAS_ALLOW_PUBLIC_FETCH=0`). Opt-in mode restricts schemes to `http`/`https`, enforces optional host allowlists, validates redirects, and blocks private/loopback/link-local IP ranges.
- **Privacy:** Uploads are stored temporarily inside `.cache/veritas/uploads/` with short TTL (`VERITAS_RETENTION_MINUTES=60`), deleted upon completion, cancellation, or job deletion. No biometric identification, cross-request tracking, or upload reuse for training.
- **Logs:** Authorization tokens are redacted via `redact_sensitive()`.
- **Operating costs:** $0 mandatory cloud cost on local Apple Silicon M1 (8 GB RAM). All inference, BM25 retrieval, SQLite persistence, and Tesseract OCR execute locally.
- **Public deployment:** Documentation only — do not expose publicly without TLS termination, reverse-proxy limits, token auth, and independent security review.
