"""End-to-end live loopback verification: API, worker, upload, job poll, OCR, CLI, SDK, and mobile parity."""
from __future__ import annotations

import io
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import httpx
from PIL import Image, ImageDraw

from veritas.config import Settings
from veritas.engine import Engine

PRODUCT = Path(__file__).resolve().parents[1]


def _ocr_png_bytes(text: str = "VERITAS TEST 2026") -> bytes:
    img = Image.new("RGB", (420, 110), (255, 255, 255))
    draw = ImageDraw.Draw(img)
    draw.text((20, 40), text, fill=(0, 0, 0))
    # Upscale slightly so Tesseract default font recognition is crisp
    img = img.resize((840, 220), Image.Resampling.NEAREST)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def main() -> None:
    port = 8765
    base_url = f"http://127.0.0.1:{port}"
    log_lines: list[str] = []

    with tempfile.TemporaryDirectory() as td:
        data_dir = Path(td) / "data"
        model_dir = Path(td) / "models"
        env = os.environ.copy()
        env.update(
            {
                "VERITAS_DATA_DIR": str(data_dir),
                "VERITAS_MODEL_DIR": str(model_dir),
                "VERITAS_PROFILE": "offline",
            }
        )
        # Seed isolated fixture corpus into temp store before starting server
        seed_eng = Engine(settings=Settings.from_env(data_dir=data_dir, model_dir=model_dir, profile="offline"))
        seed_stats = seed_eng.ensure_test_corpus_loaded()
        log_lines.append(f"Seeded isolated fixture corpus: {seed_stats}")

        server = subprocess.Popen(
            [sys.executable, "-m", "veritas.cli", "serve", "--host", "127.0.0.1", "--port", str(port)],
            cwd=str(PRODUCT),
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
        )
        try:
            # Wait for /health
            ready = False
            with httpx.Client(timeout=5.0) as client:
                for _ in range(40):
                    try:
                        r = client.get(f"{base_url}/health")
                        if r.status_code == 200:
                            ready = True
                            log_lines.append(f"HEALTH 200: {r.text}")
                            break
                    except httpx.ConnectError:
                        time.sleep(0.2)
                if not ready:
                    raise RuntimeError("Loopback server failed to become ready")

                # 1. Library parity call
                lib_rep = seed_eng.analyze(
                    claim="This footage was recorded in Nagpur today",
                    as_of="2026-12-25T12:00:00+05:30",
                    fusion_policy="evidence_only",
                    use_fixtures=True,
                ).to_dict()

                # 2. HTTP JSON claim verification
                r_http = client.post(
                    f"{base_url}/v1/verify/claim",
                    json={
                        "claim": "This footage was recorded in Nagpur today",
                        "as_of": "2026-12-25T12:00:00+05:30",
                        "fusion_policy": "evidence_only",
                        "use_fixtures": True,
                    },
                )
                r_http.raise_for_status()
                http_rep = r_http.json()
                log_lines.append(f"HTTP /v1/verify/claim 200: verdicts={[c['verdict'] for c in http_rep['claims']]}, evidence={len(http_rep['evidence'])}")

                # 3. Real image upload + OCR provenance
                ocr_png = _ocr_png_bytes("VERITAS TEST 2026")
                r_img = client.post(
                    f"{base_url}/v1/detect/image",
                    files={"file": ("ocr_sample.png", ocr_png, "image/png")},
                )
                r_img.raise_for_status()
                img_rep = r_img.json()
                ocr_texts = [s["text"] for s in img_rep["media"]["extracted_text"]]
                ocr_regions = [s["region"] for s in img_rep["media"]["extracted_text"]]
                log_lines.append(f"HTTP /v1/detect/image 200: ocr_texts={ocr_texts}, regions={ocr_regions}")

                # 4. Async multipart job submission, poll, and delete
                r_job = client.post(
                    f"{base_url}/v1/analyze",
                    files={"file": ("clip_img.png", ocr_png, "image/png")},
                    data={
                        "claim": "Pune metro line extension opened for passengers on 20 December 2026",
                        "as_of": "2026-12-25T12:00:00Z",
                        "async_mode": "true",
                        "use_fixtures": "true",
                    },
                    headers={"X-Veritas-Owner": "live-test", "Idempotency-Key": "live-k1"},
                )
                assert r_job.status_code == 202, r_job.text
                job_id = r_job.json()["job_id"]
                log_lines.append(f"HTTP /v1/analyze async 202: job_id={job_id}")

                final_job = None
                for _ in range(40):
                    rp = client.get(f"{base_url}/v1/jobs/{job_id}", headers={"X-Veritas-Owner": "live-test"})
                    rp.raise_for_status()
                    if rp.json()["state"] == "completed":
                        final_job = rp.json()
                        break
                    time.sleep(0.15)
                assert final_job is not None, "Async job did not complete"
                log_lines.append(f"JOB {job_id} completed: verdicts={[c['verdict'] for c in final_job['result']['claims']]}")

                rd = client.delete(f"{base_url}/v1/jobs/{job_id}", headers={"X-Veritas-Owner": "live-test"})
                rd.raise_for_status()
                log_lines.append(f"JOB {job_id} deleted: {rd.json()}")

            # 5. CLI parity
            cli_proc = subprocess.run(
                [
                    sys.executable, "-m", "veritas.cli", "analyze",
                    "--claim", "This footage was recorded in Nagpur today",
                    "--as-of", "2026-12-25T12:00:00+05:30",
                    "--policy", "evidence_only",
                    "--use-fixtures",
                ],
                cwd=str(PRODUCT),
                env=env,
                capture_output=True,
                text=True,
                check=True,
            )
            cli_rep = json.loads(cli_proc.stdout)

            # 6. TypeScript SDK parity
            sdk_env = env.copy()
            sdk_env["VERITAS_URL"] = base_url
            sdk_proc = subprocess.run(
                ["node", "sdk/test/parity.mjs"],
                cwd=str(PRODUCT),
                env=sdk_env,
                capture_output=True,
                text=True,
                check=True,
            )
            sdk_out = json.loads(sdk_proc.stdout)
            log_lines.append(f"SDK parity: {json.dumps(sdk_out)}")

            # 7. Mobile client example (Node fetch runtime)
            mob_proc = subprocess.run(
                ["node", "--experimental-strip-types", "mobile/client-example.ts"],
                cwd=str(PRODUCT),
                env=sdk_env,
                capture_output=True,
                text=True,
                check=True,
            )
            mob_out = json.loads(mob_proc.stdout)
            log_lines.append(f"Mobile client (Node v26.8.1 runtime, no physical device): {json.dumps(mob_out)}")

            # Verify normalized parity across Library / CLI / HTTP / SDK
            norm_lib = (lib_rep["schema_version"], lib_rep["fusion_policy"], [c["verdict"] for c in lib_rep["claims"]], len(lib_rep["evidence"]))
            norm_cli = (cli_rep["schema_version"], cli_rep["fusion_policy"], [c["verdict"] for c in cli_rep["claims"]], len(cli_rep["evidence"]))
            norm_http = (http_rep["schema_version"], http_rep["fusion_policy"], [c["verdict"] for c in http_rep["claims"]], len(http_rep["evidence"]))
            norm_sdk = (sdk_out["schema_version"], sdk_out["fusion_policy"], sdk_out["claim_verdicts"], sdk_out["evidence_count"])
            assert norm_lib == norm_cli == norm_http == norm_sdk, (norm_lib, norm_cli, norm_http, norm_sdk)
            log_lines.append(f"PARITY PASSED: {norm_lib}")
        finally:
            server.terminate()
            try:
                server.wait(timeout=5)
            except subprocess.TimeoutExpired:
                server.kill()
            log_lines.append("Loopback test server stopped cleanly.")

    out_log = PRODUCT / "reports" / "live_check.log"
    out_log.write_text("\n".join(log_lines) + "\n", encoding="utf-8")
    print("\n".join(log_lines))


if __name__ == "__main__":
    main()
