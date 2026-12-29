# Veritas Local-90 Final Verification Report

- **Benchmark Folder:** `product/reports/local90/benchmark/`
- **Lock Verification:** `lock.json` verified (`manifest.jsonl` SHA-256 `fa5b253585c8ac5e9e431703f9ccb6a72450c7aa9a98e717c7670aaba1452f5d`, `protocol.json` SHA-256 `693f7878cde7cca095ec16dbbcf6aaf2eeb24274cf8829eee0d6568cad4a11d4`, 0 cross-split leakage).
- **Full Test Suite (`cd product && arch -arm64 .venv/bin/pytest -v`):** **58 passed**, 1 warning in 17.45s.
- **Scoring Script (`arch -arm64 product/.venv/bin/python Veritas-Agent/score.py score product/reports/local90/benchmark`):**
  - `all_four_met`: `false` (exit code `2`; 0 schema/integrity errors).

## Task Results Summary

| Task | Status | Selected Model / Pipeline | Test N | Seed 17 Acc (F1) | Seed 43 Acc (F1) | Seed 89 Acc (F1) | Notes |
| --- | --- | --- | --- | --- | --- | --- | --- |
| **Image** | `MET` | `dw_rgb_fft_hp` | 2,000 | **0.9395** (0.9395) | **0.9385** (0.9385) | **0.9275** (0.9275) | All 3 seeds >= 90% on CIFAKE test; GenImage external (n=211): 0.4360 / 0.4455 / 0.4360 |
| **Audio** | `BELOW_TARGET` | `audio_c2_dw_res_mel` | 458 | **0.7707** (0.7580) | **0.8472** (0.8447) | **0.8734** (0.8717) | Speaker-disjoint InTheWild test; DFADD external (n=1,050): 0.7286 / 0.5457 / 0.5105 |
| **News** | `BELOW_TARGET` | `hybrid_claim_evidence_net` | 376 | **0.5319** (0.2944) | **0.5691** (0.2896) | **0.5266** (0.2873) | AVeriTeC 4-class test with `evidence_ids`; 100% coverage |
| **Video** | `BLOCKED` | `N/A` (pipeline ready, 8/8 tests) | 0 | — | — | — | No un-gated redistributable real-benchmark test data |

## Detailed Per-Task Breakdown

### 1. Image (`MET`)
- **Dataset:** CIFAKE (21,000 deduped rows: 16k train / 2k dev / 1k cal / 2k test) + external `jhutter2/281_Genimage` (n=211 evaluated).
- **Winner (`dw_rgb_fft_hp`, 48,458 params):**
  - Seed 17: 1,879/2,000 (`0.9395`, macro-F1 `0.9395`, Wilson 95% `[0.9282, 0.9491]`, camera recall `0.941`, synthetic recall `0.938`)
  - Seed 43: 1,877/2,000 (`0.9385`, macro-F1 `0.9385`, Wilson 95% `[0.9271, 0.9482]`, camera recall `0.938`, synthetic recall `0.939`)
  - Seed 89: 1,855/2,000 (`0.9275`, macro-F1 `0.9275`, Wilson 95% `[0.9153, 0.9381]`, camera recall `0.905`, synthetic recall `0.950`)
- **Predictions:** `product/reports/local90/benchmark/image-{17,43,89}.jsonl`
- **Results:** `product/reports/local90/image_results.json`

### 2. Audio (`BELOW_TARGET`)
- **Dataset:** InTheWild (speaker-disjoint 53 speakers: 1,787 train / 453 dev / 323 cal / 458 test) + external DFADD (1,050 rows).
- **Winner (`audio_c2_dw_res_mel`, dev acc `0.8653`, AUC `0.9132`, EER `0.1630`):**
  - Seed 17: 353/458 (`0.7707`, macro-F1 `0.7580`, Wilson 95% `[0.7301, 0.8069]`, bona_fide recall `0.8876`, spoof recall `0.6200`)
  - Seed 43: 388/458 (`0.8472`, macro-F1 `0.8447`, Wilson 95% `[0.8113, 0.8772]`, bona_fide recall `0.8643`, spoof recall `0.8250`)
  - Seed 89: 400/458 (`0.8734`, macro-F1 `0.8717`, Wilson 95% `[0.8398, 0.9007]`, bona_fide recall `0.8760`, spoof recall `0.8700`)
- **Predictions:** `product/reports/local90/benchmark/audio-{17,43,89}.jsonl` (copied from `product/reports/local90/audio_preds/`)
- **Results:** `product/reports/local90/audio_results.json`

### 3. News (`BELOW_TARGET`)
- **Dataset:** AVeriTeC (3,441 claims / 8,664 source-only passages / 376 test) + auxiliary VitaminC (6,000 pairs).
- **Submitted (`hybrid_claim_evidence_net`):**
  - Seed 17: 200/376 (`0.5319`, macro-F1 `0.2944`, Wilson 95% `[0.4814, 0.5818]`)
  - Seed 43: 214/376 (`0.5691`, macro-F1 `0.2896`, Wilson 95% `[0.5186, 0.6183]`)
  - Seed 89: 198/376 (`0.5266`, macro-F1 `0.2873`, Wilson 95% `[0.4761, 0.5765]`)
- **Predictions:** `product/reports/local90/benchmark/news-{17,43,89}.jsonl` (copied from `product/reports/local90/news_preds/`)
- **Results:** `product/reports/local90/news_results.json`

### 4. Video (`BLOCKED`)
- **Status:** `BLOCKED` (`no test data` in `benchmark/manifest.jsonl`; 20 public benchmarks audited, all gated or unauthorized re-uploads).
- **Pipeline:** Full temporal/face-track/calibration pipeline implemented and verified (`tests/test_video_local90.py`: 7 passed).
