# Veritas local inference changes

This patch targets the original repository at commit `167a935`. It changes the existing Python engine used by the SDK, CLI, API and worker. All measurements below use local files. It does not install weights, retrain a network, use an external detector or start a download.

## Check the patch on the Mac

Run from the project root after applying the patch. Use the existing project environment.

```sh
cd product
export PYTHONPATH="$PWD"
.venv/bin/python -m pytest -q tests/test_checkpoint_compatibility.py tests/test_local_engine.py
.venv/bin/python scripts/benchmark_original.py
```

The benchmark reads the original three model.pt files under `.cache/image_runs/dw_rgb_fft_hp_s{17,43,89}` and the existing image manifests and ZIP under `datasets/image`. It prints the checkpoint hashes, accuracies, false positives, false negatives and median single-model times. It stops on a mismatch between fused and unfused seed 43 decisions or a large logit difference. Do not promote a checkpoint if that comparison fails. Run the complete project test suite before release.

## What changed

- The existing registry loads the image network architecture, input size, temperature and threshold saved at training time. It previously forced a legacy model. For inference, fixed batch normalization is folded into the corresponding convolutions in memory. Original FP32 checkpoint files and training architecture are preserved. The ensemble is a benchmark experiment only.
- The original CIFAKE checkpoint has a new warning for inputs outside its 32 × 32 training resolution. Its threshold decision is retained for diagnostics, while the calibrated probability is withheld for those inputs. A matching resolution alone does not establish that a new image comes from the training distribution.
- Audio loading honors the saved architecture, feature extraction settings, chunking and calibration. Video loading recognizes both checkpoint formats, temporal head settings, missing-face policy and calibration. The existing frame encoder supplies 64 features.
- Evidence search keeps one index per retriever and refreshes it when SQLite documents or passages change. Fixture changes invalidate the snapshot. Request-only evidence is scored separately and never added to the cache. A warm index trades memory for latency. The improvement requires reusing the same Engine instance.
- For mixed-source image training, pass `balance_sources=True` in the existing `train_one` config dictionary. Supply stable dataset or source_family names and synthetic generator names. Each training example still appears once per epoch. The loss gives more weight to rare generators with capped inverse-frequency factors before normalization. The default is unchanged. Start a new run directory for this experiment. Existing CIFAKE data alone cannot establish cross-generator robustness.

## Local results on December 31, 2026

The host aborted during PyTorch import. Image counts below are from an independent CPU NumPy FP32 replay of all branches and all layers using the original checkpoint weights and saved thresholds. The three single-model original test counts agree with the pre-existing project report. Native PyTorch fusion equivalence, latency and retraining remain unverified.

| Image set | Seed 17 | Seed 43 | Seed 89 | Equal mean of the three decision margins |
| --- | ---: | ---: | ---: | ---: |
| Original CIFAKE test, 2,000 | 93.95% | 93.85% | 92.75% | 94.55% |
| Additional CIFAKE, 2,000 | 94.85% | 95.05% | 92.45% | 95.10% |
| Previously evaluated GenImage, 211 | 43.60% | 44.55% | 43.60% | 44.55% |

The additional sample contains 1,000 images per class from the same CIFAKE source. It excludes numeric parent IDs and exact byte hashes present in the 21,000-row project manifest or an earlier 1,000-image diagnostic. The benchmark script reconstructs the selection deterministically. This is a same-source check, not independent evidence of performance on new generators. The three-model decision corrected 21 errors and introduced 20 relative to seed 43. False positives rose from 43 to 50. The single model remains the serving path.

On GenImage, seed 43 marked 116 of 120 real photos synthetic and detected 90 of 91 synthetic images. Do not use these scores as proof that a photo is fake. The main data gap is diverse real camera images matched to generator images by resolution, transformations and compression. Keep generators and original media groups disjoint across training and external evaluation. Reserve a new untouched test cohort before trying new preprocessing. Report false accusations and missed fakes separately for each generator and for compressed and resized images.

For evidence retrieval, the benchmark imported 8,664 existing passages into a temporary SQLite database. The first 25 development claims used their existing date cutoffs and a top-five limit. Accepted and excluded records matched the original code on all 25. First query times were 435.19 ms and 396.85 ms. The next 24 had median times of 428.13 ms and 1.12 ms, respectively. These are retrieval times only. They measure neither full request latency nor verdict accuracy.

Locally, 31 tests passed across API, contracts, text, retrieval, source weighting and loader routing. The PyTorch-dependent news case was deselected. The added native checkpoint compatibility tests still require a working PyTorch runtime. Earlier project tests reported best single-run audio accuracy of 87.34% on InTheWild and four-way news accuracy of 56.91% on AVeriTeC. No labeled video test was available. A 90% claim across the platform is unsupported.
