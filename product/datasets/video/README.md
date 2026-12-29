# Video Forensics Dataset Status: `BLOCKED`

**Status:** `BLOCKED` (as of 2026-12-26)  
**Local real videos present:** `0`  
**Shared new-asset budget:** `8.0 GiB` total across all 4 tasks (`15 GiB` disk reserve)  
**Policy enforced:** Zero gate bypassing, zero accepting Terms of Use on the owner's behalf, zero unauthorized mirrors, zero synthetic fixtures counted as real benchmarks.

## Why Video Is Blocked

After auditing the workspace (0 video files found) and inspecting 20 authoritative and Hugging Face dataset repositories via live read-only API checks, **no provenance-verified, non-gated, open-license real+manipulated video deepfake dataset with ≥100 clips** was available within the local budget:

| Source | Access | Declared License | Size / Content | Decision |
|---|---|---|---|---|
| **FaceForensics++ (+ Google DFD)** | Gated request form (`ondyari/FaceForensics`) | FaceForensics TOS (code MIT) | c23 tens of GB; raw >100 GB | **BLOCKED** — requires owner approval |
| **Celeb-DF (v2)** | Gated request form (`yuezunli/celeb-deepfakeforensics`) | Terms to Use Celeb-DF (academic) | 5,639 fake + 590 real | **BLOCKED** — requires owner approval |
| **DFDC (Meta)** | Meta/Kaggle account + terms | DFDC Research Terms | >470 GB full; >5 GB preview | **BLOCKED** — terms & size |
| **FakeAVCeleb** | Gated request form (`DASH-Lab/FakeAVCeleb`) | Academic research license | Multi-GB AV deepfakes | **BLOCKED** — requires owner approval |
| **FFIW10K** | Gated request form (`tfzhou/FFIW`) | Terms to Use (.edu preferred) | Multi-GB | **BLOCKED** — requires owner approval |
| **KoDF** | Application form / AI-Hub | Research application | Large multi-GB | **BLOCKED** — requires owner approval |
| **ControlNet/LAV-DF** | HF `gated: auto` | `cc-by-nc-4.0` (card) | 100K<n<1M | **BLOCKED** — gated, not bypassed |
| **SynthForensics (full)** | HF `gated: auto` | `cc-by-nc-4.0` (code MIT) | 20,445 synthetic; reals from FF++/DFD | **BLOCKED** — gated + external reals |
| **SynthForensics_sample** | Open, non-gated | `cc-by-nc-4.0` (code MIT) | 10 videos × 15 T2V/I2V generators | **REJECTED** — synthetic-only (0 real clips) |
| **belkhir-nacim/deepfake-videos** | HF `gated: manual` | `cc-by-4.0` tag | 100K<n<1M | **BLOCKED** — gated manual |
| **tikultra/tiktok-ai-generated-videos-c2pa** | Open metadata; control slice `gated: manual` | `cc-by-nc-4.0` | Parquet + external URLs | **REJECTED** — no local MP4 & control gated |
| **GenVideo / GenVideo-100K (DeMamba)** | ModelScope external | Apache-2.0 code; Kinetics/Youku/MSR-VTT reals | 10K/category, >>8 GiB | **REJECTED** — exceeds asset budget |
| **UniDataPro/deepfake-videos-dataset** | Open, non-gated | `cc-by-nc-nd-4.0` | 5 real + 5 fake (~69 MB) | **REJECTED** — commercial teaser, <100 clips |
| **angads24/deepfake-video** | Open, non-gated | Claimed `cc-by-sa-4.0` (33-byte README) | 200 real + 200 fake (~2.93 GB); Google DFD filenames (`01_02__...__YVGY8LOK.mp4`) | **REJECTED** — unauthorized re-upload of gated DFD |
| **gonnerthetooner/deepfake_video_data** | Open, non-gated | None | `celebdf_v2/`, `google_dfd/` | **REJECTED** — unauthorized mirror, no license |
| **not-human-s1/DeepTrust-AI-...-v1** | Open, non-gated | `mit` tag (21-byte README) | 27.17 GB zip | **REJECTED** — oversized & unverified provenance |
| **sshaiton/GenVideo-50k-shard** | Open, non-gated | `mit` tag (24-byte README) | 87 × ~1 GB (~87 GB) | **REJECTED** — oversized & unverified provenance |
| **Sarim-Hash/video_DEEPFAKE_dataset** | Open, non-gated | None | 4 real + 2 fake | **REJECTED** — too small, no license |
| **KhangTruong/face-forgery-domain-eval** | Open, non-gated | `mit` (FF++/Celeb-DF/CelebA) | 36 images (not videos) | **REJECTED** — images, <100 items |
| **yueying-117/ai-generated_video** | Open, non-gated | `cc-by-nc-sa-4.0` | 76 VQA clips (~1.06 GB zip) | **REJECTED** — VQA task, no binary labels |

Machine-readable ledger: [acquisition_status.json](file:///Users/kunalkhande/Project%20/AI-Powered%20Deepfake%20and%20Misinformation%20Detection%20Platform/product/datasets/video/acquisition_status.json).

## Exact Acquisition Instructions (Owner Action)

Choose **one** authorized primary source and an optional held-out external source:

1. **Option A — FaceForensics++ (+ Google DFD) (face-edit scope):**
   - Submit the official Google Request Form linked from `https://github.com/ondyari/FaceForensics` and read/accept the FaceForensics Terms of Use yourself.
   - Download **only** a small balanced `c23` subset (e.g., 200 authentic + 200–400 manipulated clips keeping original source video and derived fakes in the SAME split via `parent_media_id` and `identity_group`) using the emailed official download script (`--compression c23 --type videos`).
2. **Option B — Celeb-DF (v2) (face-edit scope; recommended external transfer test):**
   - Submit the official request form from `https://github.com/yuezunli/celeb-deepfakeforensics` and download authorized `Celeb-real`, `YouTube-real`, and `Celeb-synthesis` clips.
3. **Option C — ControlNet/LAV-DF (audio-visual localized edits):**
   - Log into Hugging Face directly, read and accept the dataset card terms at `https://huggingface.co/datasets/ControlNet/LAV-DF`, then download a bounded identity-disjoint subset.
4. **Option D — SynthForensics (whole synthetic video scope, distinct from face edits!):**
   - After obtaining approved FF++/DFD authentic clips (Option A), accept the dataset card terms at `https://huggingface.co/datasets/SynthForensics/SynthForensics` (`cc-by-nc-4.0`) and download paired synthetic clips. Keep `evidence_scope="whole_synthetic_video"` separate from `evidence_scope="face_edits"`!

## Required Layout & Ready-to-Run Commands

Place downloaded clips under `product/datasets/video/clips/` and create `product/datasets/video/manifest.jsonl` (one JSON row per complete clip; NEVER split frames or derivatives of the same source video or actor across splits):

```json
{"id":"vid_0001","task":"video","label":"authentic","split":"train","groups":["parent:ffpp_001","identity:actor_001","source:ffpp_c23"],"sha256":"<64 lowercase hex>","source":"FaceForensics++/c23/original/001.mp4","rights":"FaceForensics TOS (research)","kind":"real_benchmark","path":"clips/authentic/001.mp4","evidence_scope":"face_edits"}
{"id":"vid_0002","task":"video","label":"manipulated","split":"train","groups":["parent:ffpp_001","identity:actor_001","source:ffpp_c23"],"sha256":"<64 lowercase hex>","source":"FaceForensics++/c23/Deepfakes/001_002.mp4","rights":"FaceForensics TOS (research)","kind":"real_benchmark","path":"clips/manipulated/001_002.mp4","evidence_scope":"face_edits"}
```

Then run (native arm64 venv):

```bash
PY="arch -arm64 product/.venv/bin/python"

# 1. Validate schema, SHA-256 digests, and zero cross-split leakage
$PY -m veritas.training.train_video validate-manifest \
  --manifest product/datasets/video/manifest.jsonl \
  --root product/datasets/video \
  --verify-sha256

# 2. Stream clips (PTS preserved, bounded 16 frames), align faces, cache compact .npz embeddings
$PY -m veritas.training.train_video cache-embeddings \
  --manifest product/datasets/video/manifest.jsonl \
  --root product/datasets/video \
  --cache-dir product/.cache/video_embeddings \
  --max-frames 16 \
  --crop-faces \
  --missing-face-policy mask_missing_faces

# 3. Train seeds 17, 43, 89 (coordinate single-process lock with coordinator; compare mean_pool vs attention vs tconv)
for SEED in 17 43 89; do
  $PY -m veritas.training.train_video train \
    --manifest product/datasets/video/manifest.jsonl \
    --root product/datasets/video \
    --cache-dir product/.cache/video_embeddings \
    --out-dir product/.cache/video_runs/attention_seed${SEED} \
    --arch attention --epochs 12 --patience 3 --batch-size 8 --seed ${SEED} \
    --evidence-scope face_edits --missing-face-policy mask_missing_faces
done

# 4. Emit BENCHMARK.md test predictions (one row per complete clip)
for SEED in 17 43 89; do
  $PY -m veritas.training.train_video predict-benchmark \
    --manifest product/datasets/video/manifest.jsonl \
    --root product/datasets/video \
    --cache-dir product/.cache/video_embeddings \
    --checkpoint product/.cache/video_runs/attention_seed${SEED}/best.pt \
    --out-jsonl product/reports/local90/benchmark/video-${SEED}.jsonl \
    --report-json product/reports/local90/benchmark/video-${SEED}-report.json \
    --seed ${SEED}
done

# 5. Score with unchanged harness scorer
python3 -B Veritas-Agent/score.py score product/reports/local90/benchmark
```

## Encoder Pretraining Overlap Audit

- Built-in `FrameStatEncoder` (`veritas_frame_stat_v1`, 64-dim): **non-pretrained**, hand-crafted deterministic RGB/FFT/Laplacian statistics. **Zero pretraining overlap risk**, zero external weights, MIT-licensed code.
- Limitation: coarse spatial/frequency statistics alone may fall below 90% on subtle modern face swaps or high-compression (`c40`) videos. If a frozen pretrained visual encoder (e.g., CLIP/DINOv2) is added later under the opt-in pretrained profile, audit its pretraining data overlap and report it separately from the strict own-weights profile.
- Evidence scope disclosure: **face edits** (FaceForensics++, Celeb-DF, DFDC) and **whole synthetic video** (SynthForensics, GenVideo) must always be reported separately.
