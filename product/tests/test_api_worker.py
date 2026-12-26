"""FastAPI integration tests: routes, multipart upload, async job poll, ownership, auth, and OpenAPI."""
from __future__ import annotations

import io
import time
from pathlib import Path

from fastapi.testclient import TestClient
from PIL import Image

from veritas.api.app import create_app
from veritas.config import Settings
from veritas.engine import Engine


def _png_bytes() -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (96, 96), (50, 100, 150)).save(buf, format="PNG")
    return buf.getvalue()


def test_api_routes_and_job_poll(tmp_path: Path):
    cfg = Settings.from_env(data_dir=tmp_path / "d", model_dir=tmp_path / "m", profile="offline")
    eng = Engine(settings=cfg)
    eng.ensure_test_corpus_loaded()
    app = create_app(settings=cfg, engine=eng, start_worker=True)

    with TestClient(app) as client:
        h = client.get("/health")
        assert h.status_code == 200 and h.json()["status"] == "ok"

        models = client.get("/v1/models")
        assert models.status_code == 200 and len(models.json()["models"]) >= 4

        vc = client.post(
            "/v1/verify/claim",
            json={"claim": "Pune metro line extension opened for passengers on 20 December 2026", "as_of": "2026-12-25T12:00:00Z", "use_fixtures": True},
        )
        assert vc.status_code == 200
        assert vc.json()["claims"][0]["verdict"] == "supported"

        img = client.post("/v1/detect/image", files={"file": ("sample.png", _png_bytes(), "image/png")})
        assert img.status_code == 200
        assert img.json()["media"]["media_type"] == "image"

        # Async multipart job via /v1/analyze
        sub = client.post(
            "/v1/analyze",
            files={"file": ("sample.png", _png_bytes(), "image/png")},
            data={"claim": "This footage was recorded in Nagpur today", "as_of": "2026-12-25T12:00:00+05:30", "async_mode": "true", "use_fixtures": "true"},
            headers={"X-Veritas-Owner": "alice", "Idempotency-Key": "k1"},
        )
        assert sub.status_code == 202
        job_id = sub.json()["job_id"]

        # Ownership enforcement
        assert client.get(f"/v1/jobs/{job_id}", headers={"X-Veritas-Owner": "bob"}).status_code == 404

        # Poll to completion
        final = None
        for _ in range(30):
            r = client.get(f"/v1/jobs/{job_id}", headers={"X-Veritas-Owner": "alice"})
            assert r.status_code == 200
            if r.json()["state"] == "completed":
                final = r.json()
                break
            time.sleep(0.1)
        assert final is not None and final["result"]["schema_version"] == "1.0.0"

        # Delete
        d = client.delete(f"/v1/jobs/{job_id}", headers={"X-Veritas-Owner": "alice"})
        assert d.status_code == 200
        assert client.get(f"/v1/jobs/{job_id}", headers={"X-Veritas-Owner": "alice"}).status_code == 404


def test_security_token_and_redaction(tmp_path: Path):
    from veritas.api.auth import redact_sensitive

    assert "[REDACTED]" in redact_sensitive("Authorization: Bearer secret12345")
    cfg = Settings.from_env(data_dir=tmp_path / "d", model_dir=tmp_path / "m", api_token="topsecret")
    app = create_app(settings=cfg, start_worker=False)
    with TestClient(app) as client:
        assert client.get("/health").status_code == 200
        assert client.get("/v1/models").status_code == 401
        assert client.get("/v1/models", headers={"Authorization": "Bearer topsecret"}).status_code == 200
