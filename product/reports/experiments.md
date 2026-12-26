# Veritas Experiment & Plumbing Report

> **Scope notice:** All measurements below come from procedural CPU fixtures and the isolated local test corpus (`veritas/fixtures/test_corpus.jsonl`). They validate training plumbing, checkpoint reload, retrieval ranking, and policy logic. **They are NOT real-world accuracy benchmarks.**

## Prior literature anchor (never presented as our scores)
- **S43** (Sagar et al., local PDF pp. 21–22, Tables 1–2): evidence-only vs hybrid F1 of **0.81 vs 0.74** on MMFakeBench and **0.55 vs 0.51** on DGM4. This motivates keeping `evidence_only` as our default policy.
- **N03**: on MOCHEG, adding retrieved images lowered Llama-3.2-V macro-F1 from 0.495 to 0.393, motivating `relevance_gated` testing.
- **S09**: open deepfake detectors showed sharp AUC declines in-the-wild (pp. 6–7, 16–17).

## Original model training/reload plumbing (CPU, procedural fixtures)
| Model | Weights Changed | Initial Loss | Final Loss | Reload Max Diff |
|---|---:|---:|---:|---:|
| `image_rgb_fft_hp` | True | 0.7215 | 0.1044 | 0.0 |
| `image_rgb_only` | True | 0.7321 | 0.2383 | 0.0 |
| `image_rgb_fft` | True | 0.7484 | 0.2583 | 0.0 |
| `clip_linear_probe` | True | 0.762 | 0.7273 | — |
| `video_attention` | True | 0.6932 | 0.5728 | 0.0 |
| `video_pooling` | True | 0.7255 | 0.5693 | 0.0 |
| `audio_spectrogram_cnn` | True | 0.8185 | 0.3137 | 0.0 |
| `text_evidence_pair_nn` | True | 1.1168 | 0.3273 | 0.0 |

## Controlled fusion policy comparison (fixed corpus + stub detector)
| Scenario | Detector Score | Expected | `evidence_only` | `always_included` | `relevance_gated` |
|---|---:|---|---|---|---|
| `event_supported_real` | 0.10 | `supported` | `supported` | `supported` | `supported` |
| `event_supported_false_alarm` | 0.90 | `supported` | `supported` | `conflicting_evidence` | `supported` |
| `event_refuted` | 0.10 | `refuted` | `refuted` | `refuted` | `refuted` |
| `manipulation_claim_high` | 0.92 | `supported` | `insufficient_evidence` | `refuted` | `supported` |

## Retrieval & Latency (local fixture corpus, Apple Silicon M1 CPU)
- **Recall@5 (4 multilingual fixture queries):** `1.0`
- **End-to-end controlled analysis latency:** p50 = `2.98 ms`, p95 = `3.86 ms` (OCR disabled during sweep)

## Real-world evaluation status
- **Blocked** until permitted labeled real-world datasets (e.g., licensed deepfake video/image/audio sets + human-verified multilingual claim pairs) and optional pretrained checkpoints are provisioned locally.
