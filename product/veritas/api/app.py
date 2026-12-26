"""FastAPI service exposing the unified Veritas Engine and durable job lifecycle."""
from __future__ import annotations

import json
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Literal

from fastapi import FastAPI, File, Form, Header, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from veritas.api.auth import SimpleRateLimiter, resolve_owner_token_hash
from veritas.api.worker import BackgroundWorker
from veritas.config import Settings
from veritas.engine import Engine
from veritas.media.safety import InputValidationError, validate_media_bytes
from veritas.schemas import (
    AnalysisReport,
    AnalyzeTextRequest,
    JobStatusResponse,
    SCHEMA_VERSION,
)


def create_app(
    settings: Settings | None = None,
    *,
    engine: Engine | None = None,
    start_worker: bool = True,
) -> FastAPI:
    cfg = settings or Settings.from_env()
    eng = engine or Engine(settings=cfg)
    worker = BackgroundWorker(eng)
    limiter = SimpleRateLimiter(limit_per_min=cfg.rate_limit_per_min)

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        cfg.uploads_dir.mkdir(parents=True, exist_ok=True)
        if start_worker:
            worker.start()
        try:
            yield
        finally:
            if start_worker:
                worker.stop()

    app = FastAPI(
        title="Veritas Media Forensics & Claim Verification API",
        version=SCHEMA_VERSION,
        description="Unified API separating media manipulation analysis, contextual fit, and evidence-grounded claim verdicts.",
        lifespan=lifespan,
    )
    app.state.engine = eng
    app.state.settings = cfg
    app.state.worker = worker

    app.add_middleware(
        CORSMiddleware,
        allow_origins=list(cfg.allowed_origins),
        allow_credentials=False,
        allow_methods=["GET", "POST", "DELETE", "OPTIONS"],
        allow_headers=["Content-Type", "Authorization", "X-Veritas-Owner", "Idempotency-Key"],
    )

    @app.middleware("http")
    async def security_guard(request: Request, call_next):
        if cfg.api_token and request.url.path != "/health":
            auth = request.headers.get("Authorization", "")
            if auth != f"Bearer {cfg.api_token}":
                return JSONResponse(status_code=401, content={"detail": "Unauthorized"})
        client_ip = request.client.host if request.client else "unknown"
        try:
            limiter.check(client_ip)
        except HTTPException as exc:
            return JSONResponse(status_code=exc.status_code, content={"detail": exc.detail})
        resp = await call_next(request)
        resp.headers["X-Content-Type-Options"] = "nosniff"
        resp.headers["Referrer-Policy"] = "no-referrer"
        return resp

    def _job_response(row: dict[str, Any]) -> JobStatusResponse:
        res_obj = json.loads(row["result_json"]) if row.get("result_json") else None
        return JobStatusResponse(
            job_id=row["job_id"],
            state=row["state"],
            progress=float(row["progress"]),
            poll_interval_ms=cfg.job_poll_interval_ms,
            created_at=row["created_at"],
            updated_at=row["updated_at"],
            expires_at=row["expires_at"],
            attempts=int(row["attempts"]),
            error=row.get("error"),
            result=AnalysisReport.model_validate(res_obj) if res_obj else None,
        )

    async def _save_validated_upload(file: UploadFile, expected_kind: str | None = None) -> tuple[Path, str, str]:
        data = await file.read(cfg.max_upload_bytes + 1)
        if not data:
            raise HTTPException(status_code=400, detail="Empty upload rejected.")
        try:
            kind, mime = validate_media_bytes(
                data,
                file.filename,
                max_bytes=cfg.max_upload_bytes,
                expected_kind=expected_kind,  # type: ignore[arg-type]
            )
        except InputValidationError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        cfg.uploads_dir.mkdir(parents=True, exist_ok=True)
        safe_suffix = {"image": ".img", "video": ".mp4", "audio": ".aud"}.get(kind, ".bin")
        dest = cfg.uploads_dir / f"{uuid.uuid4().hex}{safe_suffix}"
        dest.write_bytes(data)
        return dest, kind, mime

    @app.get("/health", tags=["system"])
    def health() -> dict[str, Any]:
        return {
            "status": "ok",
            "schema_version": SCHEMA_VERSION,
            "profile": cfg.profile,
            "offline_only": cfg.is_offline,
            "store": eng.store.stats(),
        }

    @app.get("/v1/models", tags=["system"])
    def list_models() -> dict[str, Any]:
        return {
            "profile": cfg.profile,
            "offline_only": cfg.is_offline,
            "models": eng.registry.list_manifests(),
        }

    @app.post(
        "/v1/verify/claim",
        response_model=AnalysisReport,
        tags=["verification"],
        openapi_extra={
            "requestBody": {
                "content": {
                    "application/json": {
                        "example": {
                            "claim": "This footage was recorded in Nagpur today",
                            "as_of": "2026-12-25T12:00:00+05:30",
                            "fusion_policy": "evidence_only",
                        }
                    }
                }
            }
        },
    )
    def verify_claim_endpoint(body: AnalyzeTextRequest) -> AnalysisReport:
        return eng.analyze(
            claim=body.claim,
            language=body.language,
            as_of=body.as_of,
            evidence=body.evidence,
            fusion_policy=body.fusion_policy,
            use_fixtures=body.use_fixtures,
        )

    @app.post("/v1/analyze", tags=["analyze"])
    async def analyze_endpoint(
        request: Request,
        file: UploadFile | None = File(default=None),
        claim: str | None = Form(default=None),
        language: str | None = Form(default=None),
        as_of: str | None = Form(default=None),
        fusion_policy: str | None = Form(default=None),
        use_fixtures: bool = Form(default=False),
        async_mode: bool = Form(default=False),
        idempotency_key: str | None = Header(default=None, alias="Idempotency-Key"),
    ):
        ctype = (request.headers.get("content-type") or "").lower()
        if "application/json" in ctype:
            raw = await request.json()
            req = AnalyzeTextRequest.model_validate(raw)
            report = eng.analyze(
                claim=req.claim,
                language=req.language,
                as_of=req.as_of,
                evidence=req.evidence,
                fusion_policy=req.fusion_policy,
                use_fixtures=req.use_fixtures,
            )
            return report.to_dict()

        if file is None and not (claim and claim.strip()):
            raise HTTPException(status_code=400, detail="Provide either a media file or a non-empty claim.")

        if file is not None:
            dest, kind, _ = await _save_validated_upload(file)
            if async_mode or kind in ("video", "audio"):
                owner = resolve_owner_token_hash(request)
                row = eng.store.create_job(
                    owner_token_hash=owner,
                    payload={
                        "filename": Path(file.filename or "upload").name,
                        "media_type": kind,
                        "claim": claim,
                        "caption": claim,
                        "language": language,
                        "as_of": as_of,
                        "fusion_policy": fusion_policy,
                        "use_fixtures": use_fixtures,
                    },
                    upload_path=str(dest),
                    idempotency_key=idempotency_key,
                    max_retries=cfg.max_job_retries,
                    ttl_minutes=cfg.retention_minutes,
                )
                return JSONResponse(status_code=202, content=_job_response(row).model_dump(mode="json"))
            try:
                report = eng.analyze(
                    media=dest,
                    media_filename=Path(file.filename or "upload").name,
                    media_type=kind,
                    claim=claim,
                    caption=claim,
                    language=language,
                    as_of=as_of,
                    fusion_policy=fusion_policy,
                    use_fixtures=use_fixtures,
                )
            except InputValidationError as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc
            finally:
                dest.unlink(missing_ok=True)
            return report.to_dict()

        report = eng.analyze(
            claim=claim,
            language=language,
            as_of=as_of,
            fusion_policy=fusion_policy,
            use_fixtures=use_fixtures,
        )
        return report.to_dict()

    @app.post("/v1/detect/image", response_model=AnalysisReport, tags=["forensics"])
    async def detect_image_endpoint(file: UploadFile = File(...)) -> AnalysisReport:
        dest, _, _ = await _save_validated_upload(file, expected_kind="image")
        try:
            return eng.analyze(media=dest, media_filename=Path(file.filename or "image.png").name, media_type="image")
        except InputValidationError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        finally:
            dest.unlink(missing_ok=True)

    @app.post("/v1/detect/video", status_code=202, response_model=JobStatusResponse, tags=["forensics"])
    async def detect_video_endpoint(
        request: Request,
        file: UploadFile = File(...),
        claim: str | None = Form(default=None),
        language: str | None = Form(default=None),
        as_of: str | None = Form(default=None),
        idempotency_key: str | None = Header(default=None, alias="Idempotency-Key"),
    ) -> JobStatusResponse:
        dest, _, _ = await _save_validated_upload(file, expected_kind="video")
        owner = resolve_owner_token_hash(request)
        row = eng.store.create_job(
            owner_token_hash=owner,
            payload={
                "filename": Path(file.filename or "clip.mp4").name,
                "media_type": "video",
                "claim": claim,
                "caption": claim,
                "language": language,
                "as_of": as_of,
            },
            upload_path=str(dest),
            idempotency_key=idempotency_key,
            max_retries=cfg.max_job_retries,
            ttl_minutes=cfg.retention_minutes,
        )
        return _job_response(row)

    @app.post("/v1/detect/audio", status_code=202, response_model=JobStatusResponse, tags=["forensics"])
    async def detect_audio_endpoint(
        request: Request,
        file: UploadFile = File(...),
        claim: str | None = Form(default=None),
        language: str | None = Form(default=None),
        as_of: str | None = Form(default=None),
        idempotency_key: str | None = Header(default=None, alias="Idempotency-Key"),
    ) -> JobStatusResponse:
        dest, _, _ = await _save_validated_upload(file, expected_kind="audio")
        owner = resolve_owner_token_hash(request)
        row = eng.store.create_job(
            owner_token_hash=owner,
            payload={
                "filename": Path(file.filename or "audio.wav").name,
                "media_type": "audio",
                "claim": claim,
                "caption": claim,
                "language": language,
                "as_of": as_of,
            },
            upload_path=str(dest),
            idempotency_key=idempotency_key,
            max_retries=cfg.max_job_retries,
            ttl_minutes=cfg.retention_minutes,
        )
        return _job_response(row)

    @app.post("/v1/verify/context", response_model=AnalysisReport, tags=["verification"])
    async def verify_context_endpoint(
        file: UploadFile = File(...),
        caption: str = Form(...),
        language: str | None = Form(default=None),
        as_of: str | None = Form(default=None),
        fusion_policy: str | None = Form(default=None),
        use_fixtures: bool = Form(default=False),
    ) -> AnalysisReport:
        dest, kind, _ = await _save_validated_upload(file)
        try:
            return eng.analyze(
                media=dest,
                media_filename=Path(file.filename or "media").name,
                media_type=kind,
                claim=caption,
                caption=caption,
                language=language,
                as_of=as_of,
                fusion_policy=fusion_policy,
                use_fixtures=use_fixtures,
            )
        except InputValidationError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        finally:
            dest.unlink(missing_ok=True)

    @app.get("/v1/jobs/{id}", response_model=JobStatusResponse, tags=["jobs"])
    def get_job_endpoint(id: str, request: Request) -> JobStatusResponse:
        owner = resolve_owner_token_hash(request)
        row = eng.store.get_job(id, owner_token_hash=owner)
        if row is None:
            raise HTTPException(status_code=404, detail="Job not found or access denied.")
        return _job_response(row)

    @app.delete("/v1/jobs/{id}", tags=["jobs"])
    def delete_job_endpoint(id: str, request: Request, cancel: bool = False) -> dict[str, Any]:
        owner = resolve_owner_token_hash(request)
        ok = eng.store.cancel_job(id, owner) if cancel else eng.store.delete_job(id, owner)
        if not ok:
            raise HTTPException(status_code=404, detail="Job not found or access denied.")
        return {"job_id": id, "action": "cancelled" if cancel else "deleted"}

    return app
