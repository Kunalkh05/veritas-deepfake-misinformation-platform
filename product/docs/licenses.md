# Dependencies & Licenses Inventory

## Python Core
| Package | License | Purpose |
|---|---|---|
| `fastapi` | MIT | HTTP API & OpenAPI schema |
| `uvicorn` | BSD-3-Clause | ASGI loopback server |
| `pydantic` | MIT | Schema validation & JSON Schema export |
| `python-multipart` | Apache-2.0 | Multipart file uploads |
| `numpy` | BSD-3-Clause | Numerical arrays & FFT/mel features |
| `pillow` | HPND / MIT-CMU | Safe image decoding & EXIF handling |
| `scipy` | BSD-3-Clause | DCT perceptual hashing |
| `scikit-learn` | BSD-3-Clause | Evaluation metrics (ROC-AUC, PR-AUC, F1) |
| `torch` | BSD-3-Clause | Original PyTorch models & training |
| `opencv-python-headless` | Apache-2.0 | Video frame sampling & Haar face track |
| `jsonschema` | MIT | Contract JSON Schema validation |
| `httpx` | BSD-3-Clause | Opt-in public fetch & API testing |
| `pytesseract` | Apache-2.0 | Local Tesseract OCR wrapper |
| `pytest` (dev) | MIT | Automated test suite |

## System Tools
- `ffmpeg` / `ffprobe` (LGPL/GPL depending on build; invoked as external subprocess).
- `tesseract` (Apache-2.0; installed packs: `eng`, `osd`, `snum`).

## Frontend & SDK
- `react`, `react-dom` (MIT), `typescript` (Apache-2.0), `vite` (MIT).

## Notes
- Research papers in the harness archive are used strictly for engineering decisions and citations — never bundled or redistributed with `product/`.
