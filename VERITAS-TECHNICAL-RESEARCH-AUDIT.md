# VERITAS — Comprehensive Technical & Academic Research Audit

**Project Title:** AI-Powered Deepfake and Misinformation Detection Platform Using Python (internal working name: *Veritas*)  
**Audit Date:** 2026-12-26 (IST, UTC+05:30)  
**Audit Mode:** Strictly read-only inspection (no source code, config, weights, or harness files modified; no dependencies installed; no training initiated)  
**Repository Root:** `/Users/kunalkhande/Project /AI-Powered Deepfake and Misinformation Detection Platform`  
**Product Root:** `/Users/kunalkhande/Project /AI-Powered Deepfake and Misinformation Detection Platform/product`  
**Harness Audit Status (`python3 audit.py`):** Exit code `2` — `0` structural errors, `6` honestly declared `blocked` capabilities (`capabilities.image`, `capabilities.video`, `capabilities.audio`, `capabilities.extraction`, `capabilities.claims`, `capabilities.real_evaluation`).  
**Automated Test Suite (`pytest -v`):** `24 passed, 0 failed, 1 warning` in `7.20s` (logged in `product/reports/check.log`).

> **Executive Truth Statement for the Research Advisor:**  
> Veritas is a **working, well-engineered, end-to-end software prototype and experimental testbed** (~5,732 lines of Python in `product/veritas/` plus FastAPI service, SQLite background worker, TypeScript SDK, React/Vite web UI, and mobile fetch client). It implements **real media safety/decoding, real Tesseract OCR (English), real SQLite+BM25 time-bounded retrieval with deduplication, real exact/perceptual provenance matching, real rule-based structured fact verification, three runnable fusion policies, strict split-leakage checks, and five original lightweight PyTorch model architectures**.  
> However, **NO real-world trained deepfake, video-forgery, audio-spoofing, or NLI checkpoint exists in this repository**. Only procedural-fixture smoke checkpoints (`21 KB–818 KB` inside `product/.cache/experiments/`) exist for verifying forward/backward/reload plumbing. Therefore, **real-world model accuracy across every ML task is strictly `NOT YET EVALUATED`**.

---

## 1. Project Overview

### 1.1 What Exactly Has Been Developed
Veritas is a local-first, offline-default Python monorepo (`product/`) paired with an immutable research/verification harness at the workspace root (`audit.py`, `contract.json`, `papers.py`, `research/`). It enforces **three separate analytical axes** on every submission rather than collapsing results into a single opaque "fake percentage":

1. **Media Forensics (`media`):** Tracks for image synthesis, video facial edits, audio speech spoofing, AV alignment, and descriptive metadata (`manipulation_indicated | no_signal_detected | inconclusive`).
2. **Contextual Fit (`context`):** Evaluates `who`, `what`, `when`, `where`, `event`, `source`, and `possible_omission` against exact/perceptual provenance matches and claimed entities (`consistent | misleading | insufficient_evidence | not_applicable`).
3. **Evidence-Grounded Claim Verification (`claims` + `evidence`):** Decomposes text into atomic assertions, retrieves dated deduplicated evidence strictly before `as_of`, runs structured fact comparison (plus an optional neural verifier when weights exist), and binds verdicts to passage IDs (`supported | refuted | conflicting_evidence | insufficient_evidence | not_checkable`).

### 1.2 Problems Solved vs. Problems Not Yet Solved
- **Currently solved (verified at software/algorithm level):** Safe media validation & decoding; English OCR with bounding boxes; deterministic video frame sampling with PTS preservation; audio VAD/silence/clipping diagnostics; Unicode-preserving EN/HI/MR/Hinglish normalization, claim splitting, negation/quote/date/location/quantity extraction; strict `as_of` cutoff & syndication collapsing in BM25 retrieval; perceptual/exact provenance matching (with a known flat-image collision bug noted in Section 10); independent vs. always-included vs. relevance-gated fusion routing; job lifecycle persistence with idempotency, ownership, retry, restart recovery, and TTL cleanup; split-leakage enforcement.
- **Not yet solved (requires real weights/data/models):** Accurate real-world synthetic image detection, face-forgery detection, audio anti-spoofing, lip-sync anomaly detection, multilingual ASR transcription, Devanagari OCR (`hin`/`mar` tessdata missing), dense semantic/multilingual embedding retrieval, pretrained NLI entailment, out-of-fold learned adaptive fusion, and real-world benchmark evaluation.

### 1.3 Supported Inputs and Outputs
- **Inputs:** Standalone text claims (`str`), local file paths or raw bytes for images (`PNG`, `JPEG`, `WEBP`, `BMP`, `TIFF`, `GIF`), short videos (`MP4`, `MOV`, `WEBM`, `AVI`, `MKV`, `M4V`, default max 60 s), and audio (`WAV`, `MP3`, `M4A`, `OGG`, `FLAC`, `OPUS`, `AAC`, default max 120 s); optional `caption`, `language` hint, `as_of` ISO 8601 timestamp, `fusion_policy`, inline `evidence[]`, and `use_fixtures` flag.
- **Outputs:** Versioned `AnalysisReport` JSON conforming to `product/schemas/report.v1.schema.json` (schema version `1.0.0`), containing `request_id`, `created_at`, `as_of`, `provenance_tag` (`live | sample_fixture | test_corpus`), `profile`, `fusion_policy`, `model_revisions`, `timings_ms`, `capabilities`, `modules[]`, `limitations[]`, `warnings[]`, `media`, `context`, `claims[]`, `evidence[]`, `excluded_evidence[]`, and `summary`.

### 1.4 Current Implementation Status vs. Original Instructions (`Veritas-Build.md` & `contract.json`)

| Category | Items |
|---|---|
| **Genuinely functional** | `veritas.Engine` server-free library; CLI (`veritas.cli`); FastAPI service (10 required endpoints); SQLite store & background worker; `MultiBranchImageCNN`/`FrozenEncoderLinearHead`/`TemporalPoolingHead`/`TemporalAttentionHead`/`SpectrogramCNN`/`EvidencePairClassifier` forward-backward-reload code; safe magic-byte validation; Pillow/FFmpeg/OpenCV decoders; Tesseract `eng` OCR; BM25 retrieval with `as_of` cutoff & dedup; exact/dHash/pHash matcher; rule-based structured comparator; 3 fusion policies; `assert_no_leakage()`; `@veritas/sdk`; React/Vite web build; Node fetch mobile client; all 18 `contract.json` integration tests; 112-row `research.csv`. |
| **Partially implemented** | Multilingual extraction (rule/marker-based; Devanagari short clauses can fall back to `hi`); context `who` field (biometrics disabled by design); `possible_omission` (coarse flag triggered only by existing conflicts); `public_fetch.py` (SSRF-safe helper exists, disabled by default, not wired into `Engine.analyze()`); `train.py` (contains procedural smoke trainers, **no real-dataset DataLoader/training loop**); `metrics.py` (implemented metrics functions, **not run on real labels**); web UI (built cleanly with `tsc`/`vite`, **not screenshot-QA'd in a real browser**); mobile client (verified in Node `v26.8.1`, **no iOS/Android device or simulator**). |
| **Experimental** | `relevance_gated` and `always_included` fusion policies (tested only with stub detector scores and fixture corpus). |
| **Unavailable (missing weights/packages)** | Real-world image synthesis weights (`image_cnn.pt`); real-world video forgery weights (`video_temporal.pt`); real-world audio spoof weights (`audio_cnn.pt`); real-world NLI entailment weights (`text_verifier.pt`); `faster-whisper` ASR; Tesseract `hin`/`mar` tessdata; trained lip-sync anomaly detector; optional Hugging Face `transformers`/`safetensors` stack (`pretrained` extra not installed). |
| **Requested but never implemented** | Real-world dataset ingestion & DataLoader training CLI (`evaluate`, `compare`, `calibrate`, `resume`, `export`, `infer` subcommands in CLI); dense multilingual embedding retrieval/reranking; real-time/live `HFImageDetectorAdapter` loader registration inside `Engine._build_default_registry()`; out-of-fold trainable adaptive fusion classifier; interactive browser E2E tests (Playwright/Cypress) and screenshot inspection at `360px/768px/1440px`; `what` field check in `evaluate_context()` (schema allows `"what"` at `schemas.py:86`, but `context.py` never appends a `what` check!); `uv.lock` (uses `requirements.lock` freeze instead). |

---

## 2. Complete System Architecture

### 2.1 Repository Directory Structure
*(Excluding `node_modules/`, `.venv/`, `__pycache__/`, `.pytest_cache/`, `dist/`)*

```text
/Users/kunalkhande/Project /AI-Powered Deepfake and Misinformation Detection Platform/
├── README.md, Veritas-Build.md, audit.py, contract.json, papers.py, run.py, test_harness.py
├── .local/pages.sqlite                    # Pre-indexed 65 PDFs / 1,023 pages (FTS5)
├── research/
│   ├── sources.json                       # 112 catalogue records (S01-S65, X01-X11, N01-N34, P01-P02)
│   ├── notes.md                           # Screening notes for all 112 IDs
│   └── extra.bib                          # BibTeX entries for supplemental references
└── product/
    ├── README.md, Makefile, pyproject.toml, requirements.lock, WORKLOG.md, .env.example, .gitignore
    ├── schemas/report.v1.schema.json      # Exported JSON Schema Draft 2020-12 (v1.0.0)
    ├── veritas/                           # 5,732 total LOC across 28 Python files
    │   ├── __init__.py                    # Engine, Settings, detect_*, verify_* convenience API
    │   ├── config.py                      # Frozen Settings dataclass & env parsing
    │   ├── contracts.py                   # Typed Protocols & output dataclasses
    │   ├── schemas.py                     # Pydantic v2 AnalysisReport & JobStatusResponse
    │   ├── registry.py                    # AssetManifest, SHA-256 verification, lazy load, rollback
    │   ├── engine.py                      # Unified Engine.analyze() single inference path (667 LOC)
    │   ├── cli.py                         # CLI: analyze, ingest, serve, export-schema, train-smoke, provision
    │   ├── api/{app.py, auth.py, worker.py}
    │   ├── media/{safety.py, image.py, video.py, audio.py, extraction.py}
    │   ├── models/{image_forensics.py, video_forensics.py, audio_forensics.py, text_verifier.py}
    │   ├── text/{language.py, normalize.py, claims.py}
    │   ├── retrieval/{store.py, ingest.py, bm25.py, matcher.py, public_fetch.py}
    │   ├── verification/{structured.py, entailment.py, context.py, fusion.py, explain.py}
    │   ├── training/{manifest.py, metrics.py, train.py}
    │   └── fixtures/test_corpus.jsonl     # 10 isolated test-corpus JSONL records (5.3 KB)
    ├── sdk/                               # @veritas/sdk (TypeScript -> dist/, test/parity.mjs)
    ├── web/                               # React 18 + Vite 6 + TypeScript client
    ├── mobile/                            # Node/RN/Expo compatible fetch example
    ├── docs/                              # architecture, model-cards, data, api-usage, deployment, licenses
    ├── scripts/                           # build_research_csv.py, generate_reports.py, run_experiments.py, verify_live.py
    ├── tests/                             # test_unit.py, test_models_training.py, test_contract_cases.py, test_api_worker.py
    ├── reports/                           # research.csv, experiments.md, run.json, openapi.json, example.json, check.log, live_check.log, web_build.log
    └── .cache/experiments/                # 7 procedural fixture .pt files + summary.json + train_smoke.json
```

### 2.2 Languages, Frameworks, and Verified Installed Versions
- **Python runtime:** CPython `3.13.2` (`arm64` native venv inside `product/.venv`; host shell defaults to Rosetta `x86_64`, invoked via `arch -arm64`).
- **Core Python packages (measured via `importlib.metadata`):**
  - `fastapi==0.168.5`, `uvicorn==0.58.0`, `pydantic==2.14.4`, `python-multipart==0.0.37`, `httpx==0.29.0`, `jsonschema==4.26.0`
  - `torch==2.16.0` (`mps_built=True`, `mps_avail=True`, `cuda=False`), `numpy==2.5.5`, `scipy==1.18.1`, `scikit-learn==1.10.0`
  - `pillow==12.3.0`, `opencv-python-headless==4.14.0.94`, `pytesseract==0.3.13`, `pytest==8.4.2`
- **Frontend / SDK / Mobile:** TypeScript (`@veritas/sdk`, `veritas-web`), React `^18.3.1`, Vite `^6.0.5` (`v6.4.6` installed), Node.js `v26.8.1`, npm `11.19.0`.
- **System binaries:** `ffmpeg` / `ffprobe` `8.1.2`, `tesseract` (`/usr/local/bin/tesseract`; packs: `eng`, `osd`, `snum`), `pdftotext`.

### 2.3 Database Architecture (`veritas/retrieval/store.py`)
Durable local SQLite database (`WAL` mode, `foreign_keys=ON`, `timeout=15.0`, thread-safe via `threading.RLock()`). Default path: `product/.cache/veritas/veritas.sqlite`.

- **`documents`:** `source_id (PK)`, `title`, `canonical_url`, `publisher`, `published_at`, `retrieved_at`, `language`, `source_family`, `origin`, `is_fixture`, `metadata_json`.
- **`passages`:** `passage_id (PK)`, `source_id (FK -> documents CASCADE)`, `text`, `content_hash`, `duplicate_group`, `structured_json`, `is_fixture`. Indexes on `source_id`, `content_hash`.
- **`media_provenance`:** `asset_id (PK)`, `sha256`, `dhash`, `phash`, `earliest_published_at`, `source_url`, `publisher`, `original_caption`, `original_event`, `original_location`, `is_fixture`, `metadata_json`. Index on `sha256`.
- **`jobs`:** `job_id (PK)`, `owner_token_hash`, `idempotency_key`, `state`, `progress`, `payload_json`, `upload_path`, `result_json`, `error`, `attempts`, `max_retries`, `created_at`, `updated_at`, `expires_at`. Indexes on `state`, `(idempotency_key, owner_token_hash)`.

### 2.4 API Endpoints (`veritas/api/app.py`)
- `GET /health` (line 117) — liveness, schema version, profile, store counts
- `GET /v1/models` (line 127) — active/available model manifests from `ModelRegistry`
- `POST /v1/verify/claim` (line 135) — synchronous JSON text verification
- `POST /v1/analyze` (line 163) — JSON claim OR multipart media+claim (`200` sync for text/image, `202` async for video/audio/`async_mode=true`)
- `POST /v1/detect/image` (line 241) — synchronous multipart image forensics + OCR
- `POST /v1/detect/video` (line 251) — async `202` video job
- `POST /v1/detect/audio` (line 279) — async `202` audio job
- `POST /v1/verify/context` (line 307) — synchronous multipart media + caption context verification
- `GET /v1/jobs/{id}` (line 334) — owner-scoped job status/result poll
- `DELETE /v1/jobs/{id}` (line 342) — owner-scoped `?cancel=true` or hard delete (+ upload file unlink)

Middleware (`app.py:67`): optional `Bearer` token auth when `VERITAS_API_TOKEN` is set (exempts `/health`), in-memory sliding-window rate limiter (`60 req/min/IP`), `X-Content-Type-Options: nosniff`, `Referrer-Policy: no-referrer`.

### 2.5 System Architecture Diagram (Actual Implementation)

```mermaid
flowchart TD
    subgraph Clients["Clients (All Consume Schema v1.0.0)"]
        PY["Python Library\nveritas.Engine / detect_* / verify_*"]
        CLI["CLI\nveritas/cli.py"]
        WEB["React/Vite Web UI\nweb/src/App.tsx"]
        SDK["TypeScript SDK\n@veritas/sdk"]
        MOB["Mobile Fetch Example\nmobile/client-example.ts"]
    end

    subgraph API["FastAPI Service (127.0.0.1:8000)"]
        APP["veritas/api/app.py\nAuth + Rate Limit + Magic Sniff"]
        WRK["BackgroundWorker Thread\nveritas/api/worker.py"]
    end

    subgraph Core["Single Inference Path: Engine.analyze() (veritas/engine.py)"]
        SAFE["Safety & Decode\nsafety.py / image.py / video.py / audio.py"]
        REG["ModelRegistry\nregistry.py (SHA-256, Lazy Load, Offline Guard)"]
        OCR["Tesseract OCR (eng)\nextraction.py"]
        ASR["ASR Adapter (unavailable)\nfaster-whisper optional"]
        PROV["Provenance Matcher\nSHA-256 + dHash/pHash"]
        TXT["Text Pipeline\nlanguage.py -> normalize.py -> claims.py"]
        RET["BM25 Retriever\nbm25.py (as_of cutoff + dedup + leak filter)"]
        VER["Claim Verifier\nstructured.py + optional neural Verifier"]
        FUS["Fusion Policy Router\nfusion.py (evidence_only / always_included / relevance_gated)"]
        CTX["Context Evaluator\ncontext.py (when/where/event/who/source/omission)"]
        EXP["Explanation Builder\nexplain.py"]
    end

    subgraph Storage["Local Durable Persistence"]
        DB[("SQLite (WAL)\ndocuments, passages, media_provenance, jobs")]
        FS[("Model Dir\n.cache/models/ (EMPTY)")]
    end

    WEB --> APP
    SDK --> APP
    MOB --> APP
    CLI --> Core
    PY --> Core
    APP -->|sync| Core
    APP -->|202 async| DB
    WRK <-->|poll / recover / expire| DB
    WRK --> Core

    SAFE --> OCR
    SAFE --> ASR
    SAFE --> PROV
    SAFE --> REG
    REG -.->|currently missing| FS
    PROV <--> DB
    OCR --> TXT
    TXT --> RET
    RET <--> DB
    RET --> VER
    REG -.->|currently missing| VER
    VER --> FUS
    SAFE --> FUS
    FUS --> EXP
    PROV --> CTX
    VER --> CTX
    EXP --> REP["AnalysisReport JSON (v1.0.0)"]
    CTX --> REP
```

### 2.6 Execution Flow (`Engine.analyze()`, `veritas/engine.py:290-667`)
1. Initialize `req_id`, validate `fusion_policy` (defaults to `evidence_only`, falling back to `evidence_only` on unknown values, lines 293–295).
2. If `media` is present: enforce path safety (`ensure_safe_path`), size limit (`25 MB` default), and magic-byte signature (`validate_media_bytes`, rejecting extension mismatches).
   - **Image:** EXIF-orient decode (`<=16M px`), SHA-256, dHash, pHash, descriptive Laplacian stats → `match_media_provenance` → lazy lookup `image_synthesis` (returns `unavailable`/`inconclusive` when `.pt` missing) → append descriptive `metadata` track → run Tesseract OCR (`hin` requested for `hi`/`mr`, falls back to `eng` if missing).
   - **Video:** `ffprobe` validation (`<=8` streams, `<=60 s`) → OpenCV deterministic uniform frame sample (`<=16` frames) preserving `CAP_PROP_POS_MSEC` PTS, Bhattacharyya shot-change flag, Haar frontal face detection → perceptual match across sampled frames → lazy lookup `video_forgery` → if audio stream exists, decode via `ffmpeg` (`16 kHz` mono `f32le`) & lookup `audio_spoof` → run `assess_av_alignment_heuristic`.
   - **Audio:** `ffmpeg` mono `16 kHz` PCM decode → energy VAD (`200 ms` windows), silence/clipping/RMS stats → lazy lookup `audio_spoof` → `av_alignment` marked `unsupported` → optional ASR (`enable_asr=False` by default).
3. Compute `media.overall_assessment` excluding `track == "metadata"` (`engine.py:42-50`).
4. Claim extraction: from `claim`, else `caption`, else OCR/ASR segments (`>=8` chars). Split on punctuation & conjunctions (`and`/`but`/`while`/`और`/`आणि`/`पर`/`लेकिन`), detect language, extract structured entities & relative date window anchored to `as_of`, flag opinions and manipulation assertions.
5. For each claim: run BM25 retrieval (`limit=6`, with contradictory query expansion, `as_of` cutoff, prompt-injection quarantine, and duplicate/syndication collapsing) → run `verify_claim_against_evidence` (structured comparator + optional neural verifier) → run `apply_fusion_policy` → build passage-linked explanation.
6. Run `evaluate_context` across `when`, `where`, `event`, `who`, `source`, `possible_omission` and assemble final `AnalysisReport`.

---

## 3. Complete AI and ML Model Inventory

### 3.1 Inventory of Every Neural Architecture (PyTorch)

*All parameter counts, buffer counts, and FP32 sizes were measured directly by instantiating each class in `product/.venv` (`torch 2.16.0`, `arm64`).*

| Model Class (`file:line`) | Parameters (Trainable) | Buffers | FP32 Size | Input → Output Shape | Activations | Feature Extraction / Preprocessing | Real-World Weights | Training Status | Calibration | Inference Status |
|---|---:|---:|---:|---|---|---|---|---|---|---|
| **`MultiBranchImageCNN`** (`rgb+fft+hp`) (`image_forensics.py:75`) | **18,482** (18,482) | 294 | 73.34 KB | `(B,3,128,128)` + `(B,1,128,128)` + `(B,3,128,128)` → `(B,2)` | `ReLU`, `BatchNorm2d`, `LayerNorm`, `Dropout(0.2)` | Resize `128×128` bilinear; RGB `(x/255-0.5)/0.5`; centered `log1p(|FFT2|)` z-scored; fixed 3×3 Laplacian high-pass clipped `[-3,3]` | **NONE** (`.cache/models/image_cnn.pt` absent) | **UNTRAINED** (smoke fixture only: `fixture_image_full.pt`, 89 KB) | `uncalibrated` | `unavailable` in default profile |
| **`MultiBranchImageCNN`** (`rgb+fft`) (`image_forensics.py:75`) | **12,258** (12,258) | 196 | 48.65 KB | RGB + FFT → `(B,2)` | same | RGB + FFT | **NONE** | **UNTRAINED** (`fixture_image_fft.pt`, 60 KB) | `uncalibrated` | Not registered as active |
| **`MultiBranchImageCNN`** (`rgb_only`) (`image_forensics.py:75`) | **6,322** (6,322) | 98 | 25.08 KB | RGB → `(B,2)` | same | RGB only | **NONE** | **UNTRAINED** (`fixture_image_rgb.pt`, 32 KB) | `uncalibrated` | Not registered as active |
| **`FrozenEncoderLinearHead`** (`image_forensics.py:125`) | **1,026** (`d=512`) / **130** (`d=64`) | 0 | 4.01 KB / 0.51 KB | `(B,D)` → `(B,2)` | L2 norm + linear | Expects external frozen encoder embeddings (**no encoder bundled**) | **NONE** | **UNTRAINED** (smoke test only, no file saved) | `uncalibrated` | Not registered in `Engine` |
| **`TemporalPoolingHead`** (`video_forensics.py:14`) | **4,450** (4,450) | 0 | 17.38 KB | `(B,T,64)` + mask `(B,T)` → `(B,2)` | `LayerNorm`, `ReLU` | Masked mean+max pooling over `FrameStatEncoder` 64-dim vectors | **NONE** | **UNTRAINED** (`fixture_video_pool.pt`, 21 KB) | `uncalibrated` | `unavailable` |
| **`TemporalAttentionHead`** (`video_forensics.py:37`) | **6,467** (6,467) | 0 | 25.26 KB | `(B,T,64)` + mask `(B,T)` → logits `(B,2)`, weights `(B,T)` | `LayerNorm`, `Tanh`, `softmax`, `ReLU` | Masked additive attention + mean L1 temporal difference `|x_t - x_{t-1}|` | **NONE** | **UNTRAINED** (`fixture_video_attn.pt`, 30 KB) | `uncalibrated` | `unavailable` in default profile |
| **`SpectrogramCNN`** (`audio_forensics.py:63`) | **4,914** (4,914) | 98 | 19.58 KB | `(B,1,40,128)` → `(B,2)` | `BatchNorm2d`, `ReLU`, `Dropout(0.2)` | 16 kHz mono, Hann `n_fft=512`, `hop=160`, 40-bin triangular mel filterbank, `log1p` z-scored | **NONE** | **UNTRAINED** (`fixture_audio_cnn.pt`, 25 KB) | `uncalibrated` | `unavailable` in default profile |
| **`EvidencePairClassifier`** (`text_verifier.py:41`) | **208,371** (208,371) | 0 | 813.95 KB | `claim_ids (B,64)`, `ev_ids (B,64)` → `(B,3)` | `Tanh`, `ReLU`, `Dropout(0.1)` | `HashingMultilingualTokenizer` (`vocab=4096`, `blake2b` word + 3-char prefix/suffix hashing), masked mean pool, `[c, e, |c-e|, c*e]` | **NONE** | **UNTRAINED** (`fixture_text_pair.pt`, 818 KB) | `uncalibrated` | `unavailable` in default profile |

*Smoke-training hyperparameters (`veritas/training/train.py`):* All use `nn.CrossEntropyLoss()`, full-batch (no mini-batch `DataLoader`), deterministic seed `42`, **no validation set**, **no early stopping**:
- `MultiBranchImageCNN` (`train.py:32-70`): `Adam(lr=3e-3)`, `4` epochs, `24` procedural checkerboard/noise samples (`64×64`).
- `FrozenEncoderLinearHead` (`train.py:113-124`): `SGD(lr=0.1)`, `5` epochs, `20` Gaussian vectors (`d=64`).
- `TemporalAttentionHead`/`TemporalPoolingHead` (`train.py:136-152`): `Adam(lr=5e-3)`, `4` epochs, `16` random sequences (`T=6, D=64`).
- `SpectrogramCNN` (`train.py:177-188`): `Adam(lr=5e-3)`, `4` epochs, `16` random spectrograms (`40×64`).
- `EvidencePairClassifier` (`train.py:209-231`): `Adam(lr=1e-2)`, `6` epochs, `8` hard-coded claim-passage pairs.

*Source / License:* All 5 architectures are **independently authored original code** (MIT), PyTorch `2.16.0`, CPU/MPS compatible, negligible RAM (<64 MB each).

### 3.2 Classification by Autonomy & Model Type

| Category | Components Actually in Repository |
|---|---|
| **1. Independently trained models (real data)** | **NONE.** |
| **2. Fine-tuned pretrained models** | **NONE.** |
| **3. Pretrained third-party models (actually runnable locally)** | **Tesseract OCR** (`eng`, `osd`, `snum`, Apache-2.0) and **OpenCV Haar Cascade** (`haarcascade_frontalface_default.xml`, Apache-2.0, bundled with `opencv-python-headless`). |
| **4. Custom architectures with untrained/missing or fixture-only weights** | `MultiBranchImageCNN`, `FrozenEncoderLinearHead`, `TemporalPoolingHead`, `TemporalAttentionHead`, `SpectrogramCNN`, `EvidencePairClassifier`. |
| **5. Rule-based / classical algorithmic components** | `magic` byte sniffing; EXIF extraction; Laplacian variance stats; `dHash`/`pHash` (DCT); Bhattacharyya shot-change detector; energy-based VAD; `BM25` lexical retrieval (`k1=1.5, b=0.75`); multilingual regex/marker language ID; Unicode NFC & entity/negation/quote/date/quantity extractors; compound claim splitter; structured fact comparator; context checker; fusion router; passage-linked explanation template. |
| **6. External API-based AI intelligence** | **NONE.** Zero calls to OpenAI, Anthropic, Gemini, or cloud fact-checking APIs. (`public_fetch.py` is disabled by default.) |
| **7. Adapter wrappers / placeholders awaiting external deps** | `HFImageDetectorAdapter` (`image_forensics.py:185`, never registered in `Engine`), `run_local_asr` (`extraction.py:87`, requires optional `faster-whisper`), `assess_av_alignment_heuristic` (`audio.py:107`, always returns `inconclusive` — no lip-sync checkpoint). |

**Independence from external AI providers:** **100% independent at runtime** — zero mandatory cloud APIs, zero network calls on import, strict `offline` profile enforcement (`registry.py:114-115`). The trade-off is that without local trained checkpoints or downloaded open weights, **all ML forensic and NLI decisions are currently unavailable/inconclusive**.

---

## 4. Image Deepfake Detection

| Technique | Implemented? | Contributes to Verdict? | Trained Weights? | Algorithmic Operation & Path | Key Limitations |
|---|---|---|---|---|---|
| **CNN architecture** | Yes | Only when `image_cnn.pt` exists (currently absent) | No (smoke only) | 2-conv-layer `_ConvBranch` (`3→16→32`, `3×3`, BN, ReLU, MaxPool2d(2), AdaptiveAvgPool) + MLP (`→32→2`) (`image_forensics.py:57-122`) | Tiny capacity (18.5K params); 128×128 resize destroys fine high-res artifacts |
| **Vision Transformer (ViT)** | No | No | No | — | Not implemented |
| **CLIP embeddings** | Partial (head only) | No | No | `FrozenEncoderLinearHead` applies L2 norm + `nn.Linear(D,2)` (`image_forensics.py:125-135`); **no CLIP backbone included** | Requires external encoder provisioning |
| **Spatial feature extraction** | Yes | Only with weights | No | RGB branch normalized to `[-1, 1]` | Untrained |
| **FFT frequency analysis** | Yes | Only with weights | No | Centered 2D FFT log-magnitude `log1p(|fftshift(fft2(Y))|)` z-scored per image (`image_forensics.py:14-25`) | Sensitive to resizing/JPEG shifts; untrained head |
| **DCT analysis** | Yes (for provenance hashing only) | Context matching, **not** manipulation scoring | N/A | 32×32 `scipy.fft.dct` top-left 8×8 median-thresholded `pHash` (`image.py:37-47`) | Collides on flat/uniform images (proven in Section 10) |
| **Wavelet transform** | No | No | No | — | Not implemented |
| **High-pass noise residuals** | Yes | Only with weights + descriptive stats | No | Fixed 3×3 Laplacian kernel `[0,-1,0;-1,4,-1;0,-1,0]`, clipped `[-3,3]` (`image_forensics.py:28-41`); descriptive Laplacian var/abs-mean (`image.py:85-94`) | Descriptive track explicitly never drives verdicts (`engine.py:377-386`) |
| **Facial landmark analysis** | No | No | No | — | Not implemented |
| **Texture / lighting / shadow analysis** | No | No | No | — | Not implemented |
| **Metadata analysis (EXIF)** | Yes | Descriptive only | N/A | Extracts tags `271, 272, 305, 306, 274` (`Make`, `Model`, `Software`, `DateTime`, `Orientation`) (`image.py:66-76`) | Easily stripped by social apps; never used as proof |
| **GAN / diffusion-specific detectors** | No (generic binary head only) | No | No | `HFImageDetectorAdapter` exists (`image_forensics.py:185`) but is unregistered and `transformers` is uninstalled | No generator-specific calibration or taxonomy |
| **Manipulated region localization** | No | No | No | — | Explicitly avoided without mask labels (per S06/X05/N30) |
| **Ensemble learning** | No (single active asset per task) | No | No | `ModelRegistry` holds 1 active detector per task (`registry.py:62`) | Multi-model fusion not built |

---

## 5. Video and Audio Deepfake Detection

### 5.1 Video Pipeline (`veritas/media/video.py`, `veritas/models/video_forensics.py`)
- **Decoding & validation (`video.py:44-103`):** `ffprobe -v error -print_format json -show_format -show_streams` via `shell=False` subprocess; rejects `>8` streams, missing video stream, duration `>60 s`, or invalid dims.
- **Frame sampling (`video.py:113-155`):** `cv2.VideoCapture` deterministic `np.linspace(0, total-1, min(max_frames, total))` (`max_frames=16` default in `Settings`, `12` default in function signature), preserves real PTS (`CAP_PROP_POS_MSEC / 1000.0`, fallback `idx/fps`). Flags `"shot_change"` when HSV hue-histogram Bhattacharyya distance `> 0.45`.
- **Face detection & multiple/missing faces (`video.py:61-69`, `166-170`):** OpenCV `haarcascade_frontalface_default.xml` (`scaleFactor=1.15`, `minNeighbors=4`, `minSize=(32,32)`). Counts frames with `>=1` face; **no cross-frame identity tracking or multi-face alignment**. When `face_tracks_detected == 0`, `engine.py:428` forces `assessment="inconclusive"` and emits warning `"no_face_track_detected"`.
- **Quality handling:** Laplacian variance `blur_score` recorded per frame; flags `very_short_clip` (`<0.8 s`), `silent_video_no_audio_stream`, `no_faces_detected`, `partial_face_coverage_X_of_Y`.
- **Temporal modeling (`video_forensics.py:14-104`):** `FrameStatEncoder` computes a deterministic 64-dim hand-crafted vector (4×4 pooled RGB mean, FFT mag, HP abs-mean + RGB mean/std + texture stats). Two heads consume `(B, T, 64)` + binary mask: `TemporalPoolingHead` (masked mean + max) and `TemporalAttentionHead` (additive attention + mean L1 temporal difference `|x_t - x_{t-1}|`). **No LSTM, GRU, Transformer, or optical flow is implemented.**
- **Video-level prediction:** Currently **unavailable** (`video_temporal.pt` absent → `status="unavailable"`, `assessment="inconclusive"`). Even when loaded, the whole-clip score is attached as a single `TimeRange(0, duration_sec)` — explicitly **not** a localized edit interval.

### 5.2 Audio & AV Alignment Pipeline (`veritas/media/audio.py`, `veritas/models/audio_forensics.py`)
- **Audio extraction (`audio.py:28-56`):** `ffmpeg -v error -i <tmp> -t 120 -vn -ac 1 -ar 16000 -f f32le pipe:1` (`shell=False`, bounded stdout).
- **Signal diagnostics & VAD (`audio.py:57-90`):** Computes RMS energy, clipping ratio (`|x| >= 0.99`), and `200 ms`-window energy VAD (`RMS < 0.01` → silence). Flags `mostly_silent_audio` (`>0.9`), `audio_clipping_detected` (`>0.02`), `very_short_audio` (`<0.5 s`).
- **Spectrogram anti-spoofing (`audio_forensics.py:13-84`):** Pure NumPy STFT (`n_fft=512`, `hop=160`, Hann window) → 40-bin triangular mel filterbank → `log1p`, padded/resampled to `(1, 40, 128)`, z-scored → `SpectrogramCNN` (`2` conv layers, `4,914` params). Currently **unavailable** (`audio_cnn.pt` absent).
- **Speech recognition (`extraction.py:87-113`):** `run_local_asr` wraps `faster_whisper.WhisperModel("tiny", device="cpu", compute_type="int8")`, but `faster-whisper` is **not installed** and `enable_asr=False` by default.
- **Lip sync / AV consistency (`audio.py:107-127`):** `assess_av_alignment_heuristic` **always** returns `assessment="inconclusive"`. Distinguishes `unsupported` (audio-only), `inconclusive` (silent / no face / mostly silent), and `unavailable` (face+speech present, explicitly warning that authentic dubbing or encoding lag creates disagreement). **No neural lip-sync model exists.**

---

## 6. Misinformation and Fact-Checking Engine

### 6.1 Implemented Pipeline vs. Capabilities
- **Genuine evidence-based verification?** **Partially (lexical + rule-based).** Veritas genuinely retrieves dated passages from a local SQLite store, enforces an `as_of` cutoff, deduplicates syndicated reprints, checks entity/date/location/quantity/negation conflicts, refuses to invent citations when evidence is absent, and separates media forensics from event truth. It **does not** yet perform open-web search, neural dense retrieval, or real-world pretrained NLI entailment.
- **NLP / Claim Extraction (`text/claims.py:12-100`):** Regex sentence/conjunction splitting (`SPLIT_RE`), Unicode NFC normalization (`normalize.py:78`), opinion marker filtering (`OPINION_MARKERS`, skipped if string contains `\d{2,}`), and manipulation-claim keyword flagging (`MANIPULATION_CLAIM_MARKERS`, EN + Hindi).
- **Named Entity Recognition (`text/normalize.py:96-249`):** Dictionary + regex gazetteer — **not** spaCy/NER model: ~26 hardcoded Indian/global cities (`KNOWN_LOCATIONS`, EN/HI/MR), ~22 event keywords (`EVENT_TERMS`), capitalized 2–3 word Latin sequences (`extract_people`, no Devanagari person names), regex quotes with speaker verbs, numeric quantities with unit regex (explicitly stripping ISO/DMY dates first), and negation tokens (EN/HI/MR/Hinglish).
- **OCR / STT:** Tesseract `eng` OCR genuinely works with word-grouped line bounding boxes (`extraction.py:15-84`). Devanagari OCR (`hin`/`mar`) is **missing** (falls back to `eng` with notice). STT (`faster-whisper`) is **unavailable**.
- **Retrieval (`retrieval/bm25.py:40-185`):** Classical BM25 (`k1=1.5, b=0.75`) over SQLite passages. Dual-query expansion (`s_base` and `s_contra` adding negation/debunk terms, ranked by `max(s_base[i], 0.85 * s_contra[i])`, threshold `s_base >= 0.35`). **Strict protections:**
  1. Future cutoff (`published_at > as_of` → `excluded_reason="published_after_as_of_cutoff"`).
  2. Prompt-injection / verdict-leak quarantine (`VERDICT_LEAK_RE` → `excluded_reason="untrusted_instruction_or_verdict_leak"`).
  3. Syndication/duplicate collapse (by `duplicate_group` / `content_hash` AND `(source_family, first 18 words)`).
- **No search engine / RAG / external DB:** No Google/Bing/FactCheck API, no ClaimBuster/Snopes/AltNews database, no LLM generation. `public_fetch.py` is disabled by default (`VERITAS_ALLOW_PUBLIC_FETCH=0`) and **not called by `Engine.analyze()`**.
- **Source credibility:** Tracked only via `source_family` deduplication (independent source families counted once in `entailment.py:58-65`); **no domain reliability scoring or publisher blacklist**.
- **Reverse image retrieval & image-caption consistency (`retrieval/matcher.py`, `verification/context.py`):** Local SQLite archive lookup only — exact SHA-256 or perceptual `dHash`/`pHash` Hamming distance `<= 10` (near matches flagged `corroboration_required=True`). **No global web reverse-image search and no CLIP/VLM image-caption semantic encoder.**
- **Multilingual support (`text/language.py:27-68`):** Marker- and script-based detection for `en`, `hi`, `mr`, `hi-Latn`.
  - **Strength:** Preserves Devanagari Unicode, matras, and digits (`०-९` mapped to `0-9` only in lookup view).
  - **Weakness observed in Section 10 probe:** Short Marathi clauses without tokens from the 24-word `MARATHI_MARKERS` list (or `ळ`/`ऱ`) fall back to `hi` (`devanagari_default_hi_ambiguous_with_mr`). No cross-lingual translation or embedding alignment exists (`hi` query only matches `hi` text tokens).

### 6.2 How Evidence Is Selected, Validated, and Presented
In `entailment.py:44-96`: every accepted passage is evaluated against the claim by `compare_claim_and_passage()` (`structured.py:33-151`). Only if `comp.stance == "neutral"` AND a neural `Verifier` is loaded AND `raw_score >= 0.72` can neural NLI override `neutral` to `supports`/`refutes`. Supporting and refuting **independent `source_family` counts** determine the verdict: both > 0 → `conflicting_evidence`; refuting only → `refuted`; supporting only → `supported`; neither → `insufficient_evidence`. `explain.py` emits deterministic passage-linked strings referencing `[ev_id: publisher, YYYY-MM-DD, stance=...]` and never fabricates citations.

---

## 7. Multimodal Fusion — HIGHEST PRIORITY

### 7.1 Direct Answers to All 12 Research Questions

1. **Are media authenticity and factual accuracy evaluated independently?** **Yes.** `media` tracks (`engine.py:310-550`) and evidence verification (`engine.py:583-621`) execute as strictly separate stages and populate separate report sub-objects (`media`, `context`, `claims`).
2. **Does a high deepfake probability automatically increase misinformation probability?** **No under default `evidence_only` policy.** There is no global misinformation probability at all (`limitations` explicitly forbids it). Under the non-default `always_included` comparator, `manipulation_indicated` converts `supported → conflicting_evidence` and `insufficient_evidence → refuted`.
3. **Can it recognize a genuine image presented with a false caption?** **Yes (via local provenance archive)** — proven in `test_reused_clip` and Section 10 (`genuine_photo_false_claim`: `context.status="misleading"`, earliest bound `2021-09-12`).
4. **Can it recognize an AI-generated illustration accompanying a factually correct claim?** **Yes under `evidence_only` and `relevance_gated`** — proven in `test_illustration` (stub detector `0.95` sets `media="manipulation_indicated"`, while claim verdict stays `supported`). Under `relevance_gated`, line 49 of `fusion.py` explicitly checks `"illustration" in claim.text.lower() and evidence_verdict == "supported"`.
5. **Can it detect old media presented as a recent event?** **Yes (within the local provenance archive)** — `context.py:68-80` flags `field="when"`, `status="misleading"` when `bound_dt.date() < c_start_dt.date()`.
6. **Can it distinguish insufficient evidence from false information?** **Yes.** Empty retrieval, unresolved relative dates without `as_of`, and neutral passages return `insufficient_evidence`, never `refuted` (`entailment.py:20-35, 91-96`).
7. **Does it understand whether a claim actually depends on media authenticity?** **Partially (keyword heuristic only).** `claims.py:20-26, 44-46` checks substring membership in a static 28-term list `MANIPULATION_CLAIM_MARKERS`. Implicit visual dependency (e.g., *"Look at him signing this bill"* without words like `"deepfake"` or `"fake video"`) is **missed**!
8. **Does it implement adaptive fusion, relevance gating, confidence gating, or uncertainty-based routing?**
   - **Relevance gating:** **Yes (rule-based binary keyword gate)** via `relevance_gated` (`fusion.py:38-61`).
   - **Confidence gating / uncertainty-based routing:** **No.** It checks `status == "completed" and raw_score is not None` and `assessment == "inconclusive"`, **not** calibrated confidence intervals, entropy, or detector reliability!
   - **Learned adaptive fusion:** **No.**
9. **Are fusion weights static, learned, dynamic, or manually configured?** **Discrete manual branching rules** (`fusion.py:27-61`); there are **no continuous fusion weights** `w_i` at all.
10. **Can evidence override misleading forensic predictions?** **Yes** under `evidence_only` (always ignores forensics) and under `relevance_gated` when `not claim.is_manipulation_claim` or when `"illustration"` appears with `supported` evidence.
11. **Can changing an unrelated forensic score change an event-related factual verdict?** **No** under `evidence_only` and `relevance_gated` (proven by `test_event_invariance` sweeping score `0.0 → 1.0`). **Yes** under `always_included`.
12. **Are evidence-only, always-combined, and adaptive-fusion configurations independently executable and comparable?** **Yes.** All three (`evidence_only`, `always_included`, `relevance_gated`) are selectable per call via `fusion_policy=` across Python, CLI (`--policy`), HTTP, SDK, and Web UI, and compared in `scripts/run_experiments.py`.

### 7.2 Exact Implemented Equations & Decision Logic

Let:
- $C = \{c_1, \dots, c_m\}$ be extracted claims; $E = \{e_1, \dots, e_n\}$ be accepted evidence passages with `published_at <= as_of` and deduplicated `source_family` $f(e)$.
- $T_{\text{comp}} = \{t \in T : \text{status}(t) = \text{completed} \land \text{raw\_score}(t) \neq \text{null}\}$.
- $m_{\text{any}} = \mathbb{I}[\exists t \in T_{\text{comp}} : \text{assessment}(t) = \text{manipulation\_indicated}]$.
- $r(c) = \mathbb{I}[\exists w \in \mathcal{M}_{\text{manip}} : w \subseteq \text{lower}(c)]$ (`claims.py:44-46`).

**Lexical Overlap (`structured.py:25-30`):**
$$\text{overlap}(c, e) = \frac{|\text{tok}(c) \cap \text{tok}(e)|}{|\text{tok}(c)|}$$
*(after stripping `STOP_CONTENT` and tokens with length `< 2`).*

**BM25 Retrieval (`bm25.py:40-58`), $k_1=1.5, b=0.75$:**
$$\text{BM25}(Q, d) = \sum_{q \in Q} \ln\!\left(1 + \frac{N - df(q) + 0.5}{df(q) + 0.5}\right) \cdot \frac{tf(q, d)(k_1 + 1)}{tf(q, d) + k_1\left(1 - b + b \frac{|d|}{\text{avgdl}}\right)}$$
Ranking key: $\max(\text{BM25}(Q_{\text{base}}, d),\, 0.85 \cdot \text{BM25}(Q_{\text{contra}}, d))$, accepted iff $\text{BM25}(Q_{\text{base}}, d) \ge 0.35$.

**Evidence Verdict (`entailment.py:66-96`):**
Let $S = \{f(e) : \text{stance}(c, e) = \text{supports}\}$ and $R = \{f(e) : \text{stance}(c, e) = \text{refutes}\}$.
$$v_E(c) = \begin{cases}
\text{not\_checkable} & \text{if } \text{is\_opinion}(c) \\
\text{insufficient\_evidence} & \text{if } \text{unresolved\_relative\_date}(c) \lor E = \emptyset \\
\text{conflicting\_evidence} & \text{if } |S| > 0 \land |R| > 0 \\
\text{refuted} & \text{if } |R| > 0 \land |S| = 0 \\
\text{supported} & \text{if } |S| > 0 \land |R| = 0 \\
\text{insufficient\_evidence} & \text{otherwise}
\end{cases}$$

**Fusion Policy Function (`fusion.py:7-61`):**
$$v_F(c, \pi) = \begin{cases}
v_E(c) & \text{if } \pi = \text{evidence\_only} \\
\text{conflicting\_evidence} & \text{if } \pi = \text{always\_included} \land m_{\text{any}} \land v_E(c)=\text{supported} \\
\text{refuted} & \text{if } \pi = \text{always\_included} \land m_{\text{any}} \land v_E(c)=\text{insufficient\_evidence} \\
v_E(c) & \text{if } \pi = \text{always\_included} \text{ (otherwise)} \\
v_E(c) & \text{if } \pi = \text{relevance\_gated} \land \neg r(c) \\
v_E(c) & \text{if } \pi = \text{relevance\_gated} \land r(c) \land (T_{\text{comp}} = \emptyset) \\
v_E(c) & \text{if } \pi = \text{relevance\_gated} \land r(c) \land (\text{"illustration"} \in c) \land v_E(c)=\text{supported} \\
\text{supported} & \text{if } \pi = \text{relevance\_gated} \land r(c) \land m_{\text{any}} \land \text{aff\_word}(c) \\
\text{refuted} & \text{if } \pi = \text{relevance\_gated} \land r(c) \land m_{\text{any}} \land \neg \text{aff\_word}(c) \\
\text{insufficient\_evidence} & \text{if } \pi = \text{relevance\_gated} \land r(c) \land \neg m_{\text{any}} \land (\exists t \in T:\text{inconclusive}) \\
v_E(c) & \text{otherwise}
\end{cases}$$
where $\text{aff\_word}(c) = \text{"fake"} \in c \lor \text{"synthetic"} \in c \lor \text{"ai"} \in c \lor \text{"manipulated"} \in c$ (**note audit bug:** `"ai" in claim.text.lower()` matches substrings like `"said"`, `"claim"`, `"rain"`, `"again"`, `"details"`!).

### 7.3 Verbatim Source Excerpt (`product/veritas/verification/fusion.py:22-61`)
```python
    path = [f"policy={policy}", f"evidence_verdict={evidence_verdict}"]
    completed_media = [t for t in media_tracks if t.status == "completed" and t.raw_score is not None]
    any_manip = any(t.assessment == "manipulation_indicated" for t in completed_media)
    max_score = max((float(t.raw_score or 0.0) for t in completed_media), default=None)

    if policy == "evidence_only":
        path.append("forensic_signal_excluded_by_default_S43")
        return evidence_verdict, path

    if policy == "always_included":
        if any_manip and evidence_verdict in ("supported", "insufficient_evidence"):
            path.append(f"detector_override_triggered(max_score={max_score})")
            return ("conflicting_evidence" if evidence_verdict == "supported" else "refuted"), path
        path.append("no_manip_signal_kept_evidence_verdict")
        return evidence_verdict, path

    # relevance_gated (N03/N33)
    if not claim.is_manipulation_claim:
        path.append("gate_closed:claim_is_not_about_media_manipulation")
        return evidence_verdict, path

    if not completed_media:
        path.append("gate_abstain:no_completed_detector_for_manipulation_claim")
        return "insufficient_evidence" if evidence_verdict == "insufficient_evidence" else evidence_verdict, path

    path.append(f"gate_open:manipulation_claim_with_{len(completed_media)}_completed_track(s)")
    # Disclosed synthetic illustration check: if evidence supports the event and context says illustration, keep evidence verdict
    if "illustration" in claim.text.lower() and evidence_verdict == "supported":
        path.append("disclosed_illustration_does_not_overturn_supported_event")
        return evidence_verdict, path

    if any_manip:
        path.append(f"forensic_supports_manipulation_assertion(max_score={max_score})")
        return ("supported" if "fake" in claim.text.lower() or "synthetic" in claim.text.lower() or "ai" in claim.text.lower() or "manipulated" in claim.text.lower() else "refuted"), path
    # When low quality or inconclusive, do not force verdict
    if any(t.assessment == "inconclusive" for t in media_tracks):
        path.append("gate_abstain:inconclusive_media_quality")
        return "insufficient_evidence", path
    path.append("forensic_no_signal_detected")
    return evidence_verdict, path
```

**Additional Subtle Audit Findings in Fusion:**
- `engine.py:614` passes a coarse `ctx_hint = "misleading" if provenance_matches else "insufficient_evidence"`, **and `apply_fusion_policy()` never even reads the `context_status` parameter**!
- `fusion.py:55` uses naive substring matching (`"ai" in claim.text.lower()`, `"fake"`, `"synthetic"`, `"manipulated"`), which misfires on words like `"rain"`, `"claim"`, `"said"`, and **ignores negation** (e.g., *"This image is **not** AI-generated"* still triggers `"supported"` if `any_manip` is True!).
- `fusion.py:57` checks `any(t.assessment == "inconclusive" for t in media_tracks)` — for images, the descriptive-only `metadata` track **always** has `assessment="inconclusive"` (`engine.py:381`), so whenever `any_manip` is `False`, **image manipulation claims will always abstain to `insufficient_evidence` instead of reporting `no_signal_detected`!** (Great real bug caught by read-only audit!)

---

## 8. Datasets and Training

| Dataset / File | Size | Samples | Splits | Purpose / License | Actually Used for Training? |
|---|---|---:|---|---|---|
| `product/veritas/fixtures/test_corpus.jsonl` | 5.3 KB | **10** JSONL docs (EN: 7, HI: 1, MR: 1, hostile: 1) | None (isolated fixture) | Synthetic software testing (`is_fixture: true`) | **No** (retrieval & contract tests only) |
| Procedural tensors in `train.py` | In-memory | 8–24 per model | Train only (**no val/test/cal**) | Plumbing smoke tests (`seed=42`) | **Smoke only** (7 `.pt` files in `.cache/experiments/`) |
| Research PDFs (`.local/pages.sqlite`) | 65 PDFs / 1,023 pp. | 112 catalogue records | N/A | Engineering citations only | **Never** (strictly excluded) |
| **Any real-world deepfake / claim dataset** (FF++, DFDC, Celeb-DF, GenImage, MMFakeBench, DGM4, FEVER, AVeriTeC, IndicClaimBuster) | **0 bytes** | **0** | None | Required for publication | **NOT PRESENT / NOT USED** |

- **Leakage prevention (`veritas/training/manifest.py:73-102`):** `assert_no_leakage()` checks disjointness across `train/val/calibration/test/external_test` on `hash`, `parent_media_id`, `identity_group`, `event_group`, `translation_group`, `source_group`, and optional `generator`. Verified via `test_leakage`, **not yet executed on any real manifest**.
- **Existing checkpoints (`product/.cache/experiments/`):** All 7 `.pt` files (`21 KB–818 KB`) are marked `is_fixture_model: True`, trained on 8–24 procedural samples in `<1 s` on CPU, with **no validation loss, no early stopping, no calibration split, and no production registration**.
- **Unimplemented training infrastructure:** No `torch.utils.data.Dataset`/`DataLoader`, no checkpoint-resume CLI, no real-data augmentation (JPEG/blur/resize matching per N29/S19), no temperature-scaling calibration script (helper `temperature_scale()` exists in `metrics.py:103-118` unused).

---

## 9. Actual Experimental Results

### 9.1 Real-World Model Evaluation
- **Accuracy, Precision, Recall, F1, Macro-F1, ROC-AUC, PR-AUC, Confusion Matrix, FPR, FNR, ECE/Brier, Cross-Dataset Generalization:** **`NOT YET EVALUATED`** across every modality (image, video, audio, NLI, AV alignment).

### 9.2 Software Plumbing, Fixture & Controlled Sweep Measurements
*(Source: `product/.cache/experiments/summary.json`, `product/reports/check.log`, `product/reports/live_check.log` — **NOT real-world model accuracy**)*

1. **Automated Test Suite (`pytest -v`):** `24 passed, 0 failed, 1 StarletteDeprecationWarning` in `7.20s` (covers unit, training smoke, API/worker, security, and all 18 `contract.json` cases).
2. **Procedural Training/Reload Plumbing (`train_smoke.json`, CPU, seed=42):**
   - `image_rgb_fft_hp`: loss `0.7215 → 0.1044` (4 epochs, `743.26 ms`), reload max diff `0.0`.
   - `image_rgb_only`: loss `0.7321 → 0.2383` (4 epochs, `52.96 ms`), reload max diff `0.0`.
   - `image_rgb_fft`: loss `0.7484 → 0.2583` (4 epochs, `94.30 ms`), reload max diff `0.0`.
   - `clip_linear_probe`: loss `0.7620 → 0.7273` (5 epochs).
   - `video_attention`: loss `0.6932 → 0.5728` (4 epochs), reload max diff `0.0`.
   - `video_pooling`: loss `0.7255 → 0.5693` (4 epochs), reload max diff `0.0`.
   - `audio_spectrogram_cnn`: loss `0.8185 → 0.3137` (4 epochs), reload max diff `0.0`.
   - `text_evidence_pair_nn`: loss `1.1168 → 0.3273` (6 epochs), reload max diff `0.0`.
3. **Controlled Fusion Policy Matrix (4 synthetic scenarios, stub detector, fixture corpus):**
   - `event_supported_real` (score `0.10`): all 3 policies → `supported`.
   - `event_supported_false_alarm` (score `0.90`): `evidence_only` → `supported`, `always_included` → `conflicting_evidence`, `relevance_gated` → `supported`.
   - `event_refuted` (score `0.10`): all 3 policies → `refuted`.
   - `manipulation_claim_high` (score `0.92`): `evidence_only` → `insufficient_evidence`, `always_included` → `refuted`, `relevance_gated` → `supported`.
4. **Fixture Retrieval Recall@5:** `1.0` (4 hand-picked queries over 10 fixture docs — **statistically meaningless** as a real retrieval benchmark).
5. **Measured Local Latency (Apple M1 CPU):** Text-only/OCR-disabled sweep: `p50 = 2.98 ms`, `p95 = 3.86 ms`; image + Tesseract OCR: `156–342 ms`; 1 s H.264+AAC video decode/sample/Haar: `1,540 ms`; 1 s WAV decode: `78.6 ms`. Memory/CPU/GPU utilization profiling: **not measured**.

---

## 10. Live Functional Verification (Read-Only Probes, Temp SQLite Store)

Executed cleanly inside `tempfile.TemporaryDirectory()` using `test_corpus.jsonl` + one synthetic provenance record (`audit_prov_2021`, `2021-09-12`, Nagpur, `flood`). **No real external weights or real-world photographs were used.**

| Scenario | Actual Outcome (Observed) | Total Time | Key Audit Observation / Failure Reason |
|---|---|---:|---|
| Genuine photo + true claim | `media=inconclusive`, `claim=supported`, **`context=misleading`** | `341.51 ms` | **Bug exposed:** `"rainfall"` mapped to event `"rain"` vs provenance `"flood"` → false `"Event mismatch"` conflict! |
| Genuine photo + false claim (recent) | `media=inconclusive`, `context=misleading` (bound `2021-09-12`), `claim=refuted` (`ev_1, ev_2`) | `156.72 ms` | Works as designed via local provenance + debunk fixture. |
| AI-generated image + true claim | `media=inconclusive` (no weights), `claim=supported`, **`context=misleading`** | `174.32 ms` | **Bug exposed:** solid-color PNG `(20,140,80)` collided at Hamming distance `0` with solid-color `(60,110,160)` on `dHash`/`pHash`! (Flat-entropy hash collision.) |
| AI-generated image + false claim | **Not testable with real AI detector** | — | Missing `image_cnn.pt` weights; only stub-detector tests exist. |
| Old photo + misleading recent caption | `media=inconclusive`, `context=misleading` (date `2021-09-12` + location `Nagpur` vs `Mumbai`), `claim=insufficient_evidence` | `167.97 ms` | Cleanly separates misleading context from unresolved event claim. |
| Manipulated / genuine video | `media=inconclusive`, `facial_edits=unavailable`, `speech=unavailable`, `av_alignment=inconclusive` | `1,540.66 ms` | Missing `video_temporal.pt` & `audio_cnn.pt`; no real deepfake video samples. |
| Synthetic audio | `media=inconclusive`, `speech=unavailable`, `av_alignment=unsupported` | `78.61 ms` | Missing `audio_cnn.pt`; no real spoofed audio samples. |
| Insufficient factual evidence | `claim=insufficient_evidence`, `evidence_ids=[]` | `2.49 ms` | Correctly abstains with zero fabricated citations. |
| Conflicting factual evidence | `claim=conflicting_evidence` (`ev_1, ev_2`; 2 excluded incl. syndicated reprint) | `2.20 ms` | Independent source-family separation worked. |
| Hindi claim (`hi`) | `lang=hi`, `claim=supported` (`ev_1`) | `2.38 ms` | Unicode & negation preserved against Hindi fixture. |
| Marathi claim (`mr`) | Subclaim 1: `lang=mr`, `supported`; Subclaim 2: **`lang=hi`**, `supported` | `4.12 ms` | **Minor bug exposed:** short Marathi clause `"१२ स्थानके सुरू झाली"` lacked marker words → defaulted to `hi`. |
| Hinglish claim (`hi-Latn`) | `lang=hi-Latn`, `claim=insufficient_evidence` | `1.89 ms` | Correctly detected `hi-Latn`; no cross-lingual Hindi/English match in BM25. |

---

## 11. Research Paper and Literature Alignment

*Access honesty:* Of the 112 records in `product/reports/research.csv`, **`6`** had specific local PDF pages directly checked (`S08`, `S09`, `S19`, `S20`, `S43`, `S57`), **`104`** are notes-only, and **`2`** (`P01`, `P02`) are abstract-only leads. Decisions break down to `adopt=56`, `caution=26`, `compare=23`, `exclude=7`.

| Paper (Local ID & Access) | Published Methodology | Veritas Implementation | Similarities | Differences / Gaps | Source Code Ref |
|---|---|---|---|---|---|
| **Fact or Fake?** (Sagar et al., IEEE Access 2026) · `S43`, *page checked pp. 21–22* | MCTS-guided tool retrieval + Multi-Agent Debate vs. 5 image detectors (Tables 1–2: evidence-only F1 `0.81` vs hybrid `0.74` on MMFakeBench; `0.55` vs `0.51` on DGM4) | Default `evidence_only` fusion policy + 2 comparable policies | Tests hypothesis that blind detector injection hurts factual verdicts | No MCTS retrieval, no Multi-Agent Debate, no MMFakeBench/DGM4 eval yet | `verification/fusion.py` |
| **DeepfakeBench** (NeurIPS 2023) · `S08`, *page checked p. 2* | Unified evaluation protocol across 15 detectors & 9 datasets | Shared `ffprobe`/OpenCV sampling & metric helpers | Shared preprocessing & scoring protocol principle | Zero of the 15 benchmarked detectors implemented or run | `media/video.py`, `training/metrics.py` |
| **MMFakeBench** (ICLR 2025) · `N04`, *notes only* | 12-subcategory benchmark separating text, visual, and cross-modal errors | 3-axis schema (`media`, `context`, `claims`) | Orthogonal error taxonomy | Benchmark dataset not loaded/evaluated | `schemas.py` |
| **HAMMER & DGM4** (CVPR 2023) · `X05`, *notes only* | Manipulated region box + token grounding & classification | Refuses to show ungrounded saliency as verified masks | Respects supervision requirement for grounding | No grounding model or box/token outputs | `media/image.py`, `schemas.py` |
| **SNIFFER** (CVPR 2024) · `S32`, *notes only* | MLLM explainable out-of-context detection with external evidence | Field-level context checks (`when`, `where`, `event`, `source`) | Explicit field-level mismatch explanations | No MLLM, no open-web visual search | `verification/context.py` |
| **NewsCLIPpings** (EMNLP 2021) · `S30`, *notes only* | Unchanged image paired with mismatched caption | `test_same_image` invariant media score + changing context | Decouples media score from caption context | No CLIP cross-modal similarity backbone | `tests/test_contract_cases.py:129` |
| **AVeriTeC** (FEVER 2024/2025, NeurIPS 2023) · `S57` (*checked pp. 4–5,8,10–11*), `S58`, `X07` | Time-bounded real-world claims with evidence-quality-gated scoring | Strict `as_of` cutoff + passage-cited verdicts + latency tracking | Joint provenance/cutoff discipline | No QA-based retrieval, no AVeriTeC metric or split eval | `retrieval/bm25.py`, `training/metrics.py` |
| **AMuFC** | *Not in corpus!* | — | — | **Explicitly absent** from `research/sources.json` and `.local/pages.sqlite`. Closest local analogue is **`N03`** (*Visual Evidence Necessity*, MOCHEG: macro-F1 `0.495 → 0.393` with retrieved images). | `verification/fusion.py` (`N03`) |
| **D-SECURE** · `N33`, *notes only (provisional)* | Conditional DEFAME + HAMMER dual-source combination | `relevance_gated` rule-based branch | Conditional forensic invocation principle | Provisional paper; keyword gate instead of learned uncertainty gate | `verification/fusion.py:38-61` |
| **Universal Fake Image Detectors** (Ojha et al., CVPR 2023) · `S20`, *checked pp. 1–2,4,6,8* | Frozen CLIP:ViT + nearest-neighbor / linear probe | `FrozenEncoderLinearHead` class only | L2-normalized embedding + linear layer | No frozen CLIP encoder or NN baseline implemented | `models/image_forensics.py:125` |

---

## 12. Originality and Research Gap Analysis

### 12.1 Strict Academic Reviewer Breakdown
- **Genuinely original/novel in current repo:** Almost none *yet* as a validated research contribution — **the clean architectural separation + reproducible policy-comparison harness (`evidence_only` vs `always_included` vs `relevance_gated` with strict leakage checks and joint provenance logging)** is a strong *systems* foundation, and the **`relevance_gated` claim-dependency framing** points toward a viable research paper once upgraded from keyword rules to a learned, calibrated, benchmarked algorithm.
- **Standard implementation / software integration:** FastAPI, SQLite WAL job queue, BM25, Pydantic schemas, React/Vite UI, TypeScript SDK, Tesseract wrapper, Haar cascade, standard `dHash`/`pHash`.
- **Reproduced concepts (untrained):** Multi-branch RGB+FFT+high-pass CNN (cf. S22/S27), linear probe head (cf. S20), Siamese embedding pair classifier.
- **Academically indefensible claims right now:**
  1. Claiming any deepfake detection accuracy, robustness, or generalization.
  2. Claiming outperformance over S43, SNIFFER, HAMMER, or D-SECURE.
  3. Claiming Indic multilingual verification effectiveness without real Hindi/Marathi/Hinglish benchmarks.
  4. Presenting `relevance_gated` substring matching (`"ai" in text`) as an intelligent adaptive fusion algorithm.
- **Critical technical gaps blocking publication:** (1) Zero real trained weights; (2) zero real-world evaluation on MMFakeBench / DGM4 / NewsCLIPpings / M4FC / IndicClaimBuster / Deepfake-Eval-2024; (3) no dense semantic or cross-lingual retriever; (4) naive keyword gate misses implicit visual dependency and fails under negation; (5) no calibrated probability/uncertainty estimation (Brier/ECE/temperature scaling); (6) no statistical significance tests (paired event-level bootstrap CIs across real datasets).

### 12.2 Feasibility of Adding Claim-Relevance-Based Forensic Fusion (Without Rebuilding)
**Verdict: HIGHLY FEASIBLE.** The existing codebase was cleanly decoupled specifically for this upgrade:
- **Reusable as-is:** `Engine.analyze()` (`engine.py`), `AnalysisReport` / `ClaimReport` schemas (`schemas.py`), `ModelRegistry` (`registry.py`), `FusionPolicy` protocol (`contracts.py`), `BM25EvidenceProvider`, `assert_no_leakage()`, `metrics.py` (`paired_bootstrap_ci`, `temperature_scale`, `selective_risk`, `expected_calibration_error`).
- **Integration points (no architecture rewrite needed):**
  1. Replace binary `is_manipulation_assertion()` (`text/claims.py:44`) with a **continuous claim-visual-dependency estimator** $g_\theta(c, \text{media\_meta}) \in [0, 1]$ (e.g., classifying *manipulation-dependent*, *provenance/date-dependent*, *visual-content-dependent*, and *event-only* assertions).
  2. Replace `apply_fusion_policy()` (`verification/fusion.py:7`) with a **calibrated, uncertainty-aware relevance gate** combining $g_\theta$, calibrated detector probability $\hat{p}_{\text{cal}}$, detector quality/coverage $q(t)$ (e.g., face ratio, blur, silence), and evidence confidence $u_E(c)$ — fitted strictly **out-of-fold** (`event_group`-disjoint).
  3. Fix the 3 concrete bugs noted during this audit: `metadata` track triggering `inconclusive` abstention (`fusion.py:57`), `"ai"` substring & negation misfire (`fusion.py:55`), and unused `ctx_hint` (`engine.py:614`).
  4. Register real pretrained/trained detectors (e.g., CLIP ViT linear probe + fine-tuned face detector + multilingual NLI + multilingual dense embeddings) inside `Engine._build_default_registry()`.

---

## 13. Hardware and Resource Requirements

- **Measured Machine Specs:** Apple M1 (`8` CPU cores, `arm64`), **`8 GiB` unified RAM** (`8,589,934,592` bytes), macOS `27.2.1`, **`118 GiB` available disk** (`/System/Volumes/Data`).
- **Acceleration:** PyTorch `2.16.0` reports `mps_built=True`, `mps_avail=True`, `cuda=False`. *(Current smoke runs and inference default to CPU via `Settings.device="cpu"`.)*
- **Local Feasibility:**
  - *Inference:* **Comfortable** for lightweight models (CLIP-ViT-B/32 ~600 MB, MiniLM/DeBERTa-small ~200–550 MB, `faster-whisper tiny` ~150 MB, all original CNNs `<1 MB`). Running >1–2 GB models simultaneously risks swapping on 8 GB unified RAM.
  - *Training:* **Feasible** for linear probing, small custom CNNs, temporal heads, and out-of-fold fusion classifiers (minutes on MPS/CPU). **Infeasible** for full fine-tuning of 7B+ LVLMs (SNIFFER/Llama-3.2-V), large diffusion-inversion baselines (DIRE/X04), or million-scale video backbones (GenImage/DFDC full).
- **Estimated Cloud GPU Needs *(assumptions, not measurements)*:** For reproducing S43/MMFakeBench/DGM4/GenImage baselines with frozen ViT-L/14 or LoRA-tuned DeBERTa-large + fine-tuned Xception/Effort/ProDet detectors, assume **1× NVIDIA A100/L40S/RTX 4090 (24–48 GB VRAM)** and **100–300 GB SSD** for ~10–40 GPU-hours per benchmark sweep.

---

## 14. Complete Implementation Status Matrix

| Component | Expected Functionality | Actual Functionality | Implementation Status | Training Status | Testing Status | Evidence | Limitations | Required Improvements |
|---|---|---|---|---|---|---|---|---|
| **Core Library (`Engine`)** | Server-free analysis returning v1.0.0 schema | Full orchestration of media, context, claims, fusion | `IMPLEMENTED AND VERIFIED` | N/A | `24/24 pytest` + parity | `reports/live_check.log` | `ctx_hint` coarse; unused in fusion | Wire continuous relevance & context signals |
| **Image CNN (`MultiBranchImageCNN`)** | Real/synthetic image detection w/ RGB+FFT+HP | Architecture + adapter + ablation flags | `UNTRAINED` | Smoke only (`24` proc.) | `test_all_original_models_train_and_reload` | `.cache/experiments/train_smoke.json` | No real weights; 128×128 resize | Train on GenImage/matched-JPEG + calibrate |
| **CLIP Linear Probe (S20)** | Frozen encoder + linear probe baseline | Head class only; **no backbone** | `PARTIALLY IMPLEMENTED` | Smoke only (`20` rand.) | Shape/update test | `models/image_forensics.py:125` | Missing CLIP feature extractor | Integrate local OpenCLIP/HF ViT backbone |
| **Pretrained HF Image Adapter** | Swap-in self-hosted detector | Class written (`image_forensics.py:185`), unregistered | `EXTERNAL DEPENDENCY` | N/A | Unverified | `pyproject.toml` (`pretrained` extra) | `transformers` not installed | Install extra + register SHA-256 manifest |
| **Video Temporal Heads** | Face-forgery temporal scoring | `ffprobe` + Haar + pooling/attention heads | `UNTRAINED` | Smoke only (`16` rand.) | `test_speech` + reload | `media/video.py`, `train_smoke.json` | No real weights; no face ID tracking | Train on actor-disjoint DFDC/Celeb-DF |
| **Audio Anti-Spoof CNN** | Log-mel spoof detection | `ffmpeg` + VAD + `SpectrogramCNN` | `UNTRAINED` | Smoke only (`16` rand.) | `test_speech` + reload | `media/audio.py`, `train_smoke.json` | No real weights | Train on ASVspoof / WaveFake / In-the-Wild |
| **AV Lip-Sync Alignment** | Audio-visual anomaly w/ dubbing control | Conservative rule returning `inconclusive` | `PLACEHOLDER` | None | `test_speech` | `media/audio.py:107` | No neural sync model | Add lip-sync encoder + dubbing controls |
| **OCR Extraction** | Text + region bounding boxes | Tesseract `eng` working live | `IMPLEMENTED AND VERIFIED` | Pretrained external | `verify_live.py` | `reports/live_check.log` | `hin`/`mar` tessdata missing | Install Devanagari tessdata |
| **ASR Extraction** | Local speech-to-text w/ timestamps | Optional `faster-whisper` wrapper | `EXTERNAL DEPENDENCY` | N/A | Unverified | `media/extraction.py:87` | Package + weights missing | Install `faster-whisper` tiny/base |
| **BM25 Retrieval + Store** | Dated, deduped, cutoff-safe retrieval | SQLite WAL + BM25 + cutoff + leak filter | `IMPLEMENTED AND VERIFIED` | Rule-based | `test_conflict`, `test_time_cutoff` | `reports/check.log` | Lexical only; no cross-lingual dense search | Add multilingual bi-encoder + reranker |
| **Public URL Fetcher** | Opt-in SSRF-safe web retrieval | Implemented (`public_fetch.py`), disabled, unwired | `IMPLEMENTED BUT UNVERIFIED` | N/A | URL blocklist tested | `test_hostile_content` | Not integrated into `Engine.analyze()` | Wire opt-in adapter with rate/cache limits |
| **Structured Fact Comparator** | Date/location/qty/negation comparison | Working rule comparator | `IMPLEMENTED AND VERIFIED` | Rule-based | Contract suite | `verification/structured.py` | `rain`≠`flood` synonym gap; no Devanagari NER | Add ontology/synonym map + neural NLI |
| **Neural Entailment (`EvidencePairClassifier`)** | 3-class multilingual stance | Siamese hashing NN + adapter | `UNTRAINED` | Smoke only (`8` pairs) | Reload check | `train_smoke.json` | No real NLI weights | Train on IndicClaimBuster/FEVER/VitaminC |
| **Provenance Matcher** | Exact + perceptual media reuse check | SHA-256 + `dHash`/`pHash` in SQLite | `IMPLEMENTED AND VERIFIED` | Algorithmic | `test_reused_clip`, `test_same_image` | `retrieval/matcher.py` | **Flat-image hash collision (Section 10)** | Guard with entropy/variance check + embeddings |
| **Context Evaluator** | `who/what/when/where/event/source/omission` | Evaluates 6 of 7 fields (`what` omitted!) | `PARTIALLY IMPLEMENTED` | Rule-based | `test_reused_clip`, `test_same_image` | `verification/context.py` | `what` missing; coarse `possible_omission` | Implement `what` check + omission diffs (S44) |
| **Fusion Policies (3)** | `evidence_only`, `always_included`, `relevance_gated` | All 3 runnable & comparable | `IMPLEMENTED AND VERIFIED` | Rule-based | `test_event_invariance`, `run_experiments.py` | `reports/experiments.md` | `"ai"` substring/negation bug; `metadata` bug | Upgrade to learned OOF calibrated gate |
| **Multilingual Support** | EN / HI / MR / Hinglish | Script/marker ID + Unicode NFC | `PARTIALLY IMPLEMENTED` | Rule-based | `test_language` | `text/language.py`, Section 10 | Short Marathi clause → `hi`; no cross-lingual match | Add Indic language ID + XLM-R/LaBSE |
| **Leakage Guard & Metrics** | Split validation + pub metrics | `assert_no_leakage()`, AUC/F1/ECE/CI | `IMPLEMENTED BUT UNVERIFIED` | N/A | `test_leakage` (metrics untested on real data) | `training/manifest.py`, `metrics.py` | Not executed on real dataset manifests | Build CLI eval runner over real splits |
| **FastAPI + Worker + Security** | 10 routes, jobs, auth, redaction | Full local service verified live | `IMPLEMENTED AND VERIFIED` | N/A | `test_api_worker.py`, `verify_live.py` | `reports/live_check.log` | In-memory rate limiter (non-distributed) | Add persistent limits for network mode |
| **TS SDK & Mobile Client** | Parity w/ Python & HTTP | `@veritas/sdk` built & verified; Node fetch ok | `IMPLEMENTED AND VERIFIED` | N/A | `verify_live.py` | `reports/live_check.log` | No physical iOS/Android test | Run on Expo simulator/device |
| **React/Vite Web UI** | Responsive, accessible UI | Builds cleanly (`tsc` + `vite`) | `IMPLEMENTED BUT UNVERIFIED` | N/A | Build only | `reports/web_build.log` | No Playwright/screenshot QA run | Run browser E2E at 360/768/1440 px |
| **Real-World Evaluation** | Cross-domain real benchmarks | Blocked (no datasets/weights) | `BLOCKED` | None | None | `reports/run.json` | Zero real labels available | Acquire licensed benchmarks & run sweeps |

---

## 15. Final Research Advisor Handoff

1. **Project Summary:** Veritas is an offline-first, single-path Python platform separating **media forensics**, **contextual provenance**, and **evidence-grounded claim verification**. It delivers a clean, auditable software foundation with 24/24 passing integration/contract tests and 0 structural audit errors — but **zero real-world trained weights or benchmark evaluations**.
2. **Actual Working Architecture:** `Python Engine` / `CLI` / `FastAPI + SQLite Worker` → `magic/decode safety` → parallel branches (`ModelRegistry` forensic tracks, `SHA-256/dHash/pHash` provenance, `Tesseract OCR`, `BM25` time-bounded retrieval with dedup & prompt-injection quarantine) → `structured comparator` → `fusion router` → `context evaluator` → versioned `AnalysisReport v1.0.0`.
3. **Working AI Models Right Now:** Only **Tesseract OCR (`eng`)** and **OpenCV Haar Cascade** run with real pretrained parameters. All 5 PyTorch architectures (`MultiBranchImageCNN`, `FrozenEncoderLinearHead`, `TemporalPoolingHead`/`TemporalAttentionHead`, `SpectrogramCNN`, `EvidencePairClassifier`) have **no real-world trained checkpoints**.
4. **Independently Developed Algorithms:** Multi-branch RGB+FFT+high-pass CNN (18,482 params); masked attention temporal head with L1 delta features (6,467 params); log-mel spectrogram CNN (4,914 params); Unicode-safe hashing Siamese pair classifier (208,371 params); dual-query contradictory BM25 wrapper with strict `as_of` & syndication collapsing; structured fact comparator; 3-policy fusion router; split-leakage validator.
5. **Existing Fusion Mechanism:** Purely discrete rule branching (`fusion.py:7-61`). Default `evidence_only` guarantees 100% invariance to forensic scores. `always_included` overrides `supported`/`insufficient_evidence` on any `manipulation_indicated`. `relevance_gated` uses a 28-keyword substring check (`is_manipulation_claim`). Three real bugs were found (Section 7.3).
6. **Mathematical Formulations:** Exact BM25, lexical overlap, source-family verdict function $v_E$, and piecewise fusion function $v_F$ are documented in Section 7.2.
7. **Available Datasets:** Only `test_corpus.jsonl` (10 fixture docs, 5.3 KB) and procedural tensors. **No real-world training or evaluation dataset exists.**
8. **Verified Experimental Results:** **None on real data (`NOT YET EVALUATED`).** Fixture-only plumbing passes (reload diff `0.0`, Recall@5 `1.0` on 4 fixture queries, `p50=2.98 ms` text sweep).
9. **Major Technical Weaknesses:** (a) Untrained neural models; (b) zero real benchmark evaluations; (c) lexical-only retrieval & marker-based language/entity extraction; (d) brittle keyword relevance gate with negation & substring bugs (`"ai"`); (e) flat-image perceptual hash collisions; (f) `metadata` track `inconclusive` leaking into `relevance_gated` abstention; (g) missing `what` field in `context.py`; (h) `rain`/`flood` synonym mismatch.
10. **Potential Research Contributions (once trained & benchmarked):**
    - A **calibrated, claim-dependency-aware selective fusion gate** predicting *when* forensic detector signals should inform factual veracity vs. be suppressed (directly extending S43, N03, and N33).
    - Controlled ablations quantifying **when** detectors help, hurt, or stay neutral across *authentic-reused-media*, *AI-illustration-with-true-fact*, *explicit-deepfake-assertion*, and *implicit-visual-claim* slices.
    - **Indic multilingual** (`en`/`hi`/`mr`/`hi-Latn`) evidence-grounded claim verification with explicit curation provenance (extending N20).
11. **Unresolved Research Gaps:** Learning claim-visual-dependency without leaking verdict priors; calibrating cross-generator forensic uncertainty under real social-media compression; handling implicit visual claims & authentic dubbing controls; separating topic-match retrieval from contradiction-aware verification in Devanagari & code-mixed text.
12. **Recommended Controlled Experiments (Priority Order):**
    1. Fix the 3 audit bugs in `fusion.py` / `context.py` / `matcher.py` and re-freeze baseline.
    2. Provision real pretrained baselines (frozen CLIP ViT-B/32 or ViT-L/14 + linear probe per S20; a real face-forgery checkpoint; a real multilingual NLI model; a multilingual dense retriever).
    3. Assemble **licensed, leakage-checked** real subsets of **MMFakeBench** (N04), **DGM4** (X05), **NewsCLIPpings** (S30), **M4FC** (N01), and **IndicClaimBuster** (N20) — holding out generators, identities, events, and newer dates.
    4. Compare **4 fusion regimes** on identical evidence snapshots: `evidence_only`, `always_included`, `keyword relevance_gated`, and **`learned calibrated uncertainty-aware gate` (out-of-fold)**.
    5. Report event-clustered paired bootstrap 95% CIs (`paired_bootstrap_ci`), macro-F1, ROC-AUC/PR-AUC, selective risk-coverage curves, Brier/ECE, and per-subcategory breakdowns (disclosed illustration, reused real photo, tiny local edit, missing face, Hindi/Marathi/Hinglish).
13. **Exact Files to Modify in Future Research Phase:**
    - `product/veritas/text/claims.py` (upgrade `is_manipulation_assertion` → typed/continuous visual-dependency scorer)
    - `product/veritas/verification/fusion.py` (fix bugs + add OOF calibrated adaptive fusion policy)
    - `product/veritas/engine.py` (pass real context/uncertainty signals + register real pretrained backbones)
    - `product/veritas/retrieval/matcher.py` (add entropy guard for low-entropy hashes + dense visual embedding option)
    - `product/veritas/retrieval/bm25.py` (optional hybrid BM25 + multilingual dense reranker)
    - `product/veritas/verification/context.py` (implement `what` check + event synonym normalization)
    - `product/veritas/training/train.py` & new `evaluate.py` (real `DataLoader` loops, augmentation, calibration, benchmark CLI)
14. **Critical Source Excerpts:** Verbatim `fusion.py:22-61` is embedded in Section 7.3; companion critical logic lives in `engine.py:583-633`, `entailment.py:44-96`, `structured.py:33-151`, and `context.py:68-238`.
15. **Honest Publication Readiness Assessment:** **NOT publication-ready today (`~15–20%` of the way to an empirical paper).** The engineering skeleton, experimental discipline (leakage assertions, fixed-snapshot policy runner, honest abstention, literature map), and reproducible API/schema layer are genuinely strong. What remains is the **actual scientific core**: real pretrained/trained models, real benchmark datasets, the learned calibrated claim-relevance fusion method, and statistically rigorous experimental evidence comparing against published baselines.

---
*End of read-only audit report. No source code, configuration, weight file, or harness asset was modified during this audit.*
