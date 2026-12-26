# Veritas Architecture

## Single Inference Path
`Python Library (veritas.Engine)` ← `CLI (veritas.cli)` ← `FastAPI Service (veritas.api.app)` ← `SQLite Background Worker` ← `TypeScript SDK / Web UI / Mobile Client`.

All interfaces emit and validate `AnalysisReport` (`schemas/report.v1.schema.json`, v1.0.0).

## Subsystems
1. **Safety & Decoding (`veritas/media/safety.py`, `image.py`, `video.py`, `audio.py`)**
   - File signature magic sniffing rejects misleading extensions, empty files, oversized payloads, and path traversal.
   - Images preserve original bytes separately from EXIF-oriented RGB arrays; perceptual dHash/pHash and descriptive Laplacian noise stats are computed deterministically.
   - Videos are validated via `ffprobe`, sampled deterministically across duration plus bounded shot changes (Bhattacharyya histogram delta), preserving PTS and Haar face-track coverage.
   - Audio is decoded via bounded `ffmpeg` subprocess argument arrays (`shell=False`) with energy-based speech segmentation, clipping, and silence metrics.
2. **Modular Model Registry (`veritas/contracts.py`, `registry.py`)**
   - Explicit `AssetManifest` with SHA-256 verification, memory budget accounting, lazy loading, offline enforcement, and task rollback.
   - Original CPU-friendly PyTorch architectures:
     - `MultiBranchImageCNN` (RGB + optional log-FFT magnitude + optional Laplacian high-pass residual branches)
     - `FrozenEncoderLinearHead` (S20 linear probe baseline)
     - `TemporalPoolingHead` & `TemporalAttentionHead` (masked video temporal heads with second-order delta features, N25)
     - `SpectrogramCNN` (log-mel audio anti-spoof CNN)
     - `EvidencePairClassifier` (multilingual hashing tokenizer + Siamese pair interaction classifier)
3. **Multilingual Claim Processing & Retrieval (`veritas/text/`, `veritas/retrieval/`)**
   - Unicode NFC-preserving normalization for English (`en`), Hindi (`hi`), Marathi (`mr`), and Hinglish (`hi-Latn`).
   - Preserves negation, quotes/speakers, quantities/units, locations, and explicit/relative date anchoring to `as_of`.
   - Sparse lexical BM25 with supporting + contradictory query expansion (N15), strict `as_of` cutoff (X07), and syndication/duplicate collapsing (S40).
   - Opt-in public URL fetching (`public_fetch.py`) is **disabled by default** and rejects loopback/private/link-local IPs and unsafe schemes/redirects.
4. **Verification & Fusion (`veritas/verification/`)**
   - Structured fact comparator (dates, quantities, units, locations, people, negation polarity) + optional pluggable neural `Verifier`.
   - Default fusion policy is `evidence_only`, motivated by **S43** Tables 1–2 (PDF pp. 21–22), where adding detector outputs lowered F1 on MMFakeBench (0.81 → 0.74) and DGM4 (0.55 → 0.51). `always_included` and `relevance_gated` (N03/N33) are implemented as runnable experimental policies.
5. **Excluded / Deferred Approaches**
   - **X04 (DIRE)** exceeds local Apple Silicon 8 GB runtime budget.
   - **X09–X11 (AI-text authorship detection)** are kept strictly outside factual truth scoring.
   - **S46 (comment-tree social propagation)** is absent at upload time.
   - **P01 (RamDG++)** is an abstract-only lead (distinct from RamDG); noted as future grounded retrieval work.
