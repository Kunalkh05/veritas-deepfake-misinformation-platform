# Veritas Local-90 STATE

- **Revision:** `main` (`10d47ad`) + swarm edits in `product/` (verified 2026-12-29)
- **Hardware:** Apple M1 (8 cores, 8 GiB unified RAM, ~118 GiB free disk), PyTorch 2.16.0 (`mps=True`, `arm64` venv)
- **Lock Status:** **LOCKED** (`product/reports/local90/benchmark/lock.json`)
  - Total rows: **28,512** (0 cross-split leakage via `Veritas-Agent/score.py`)
  - `manifest.jsonl` SHA-256: `fa5b253585c8ac5e9e431703f9ccb6a72450c7aa9a98e717c7670aaba1452f5d`
  - `protocol.json` SHA-256: `693f7878cde7cca095ec16dbbcf6aaf2eeb24274cf8829eee0d6568cad4a11d4`
- **Data Sources & Benchmark Status (`Veritas-Agent/score.py score product/reports/local90/benchmark`):**
  - **Image (`MET`):** CIFAKE (21,000 deduped rows: 16k train / 2k dev / 1k cal / 2k test) + external `jhutter2/281_Genimage` (n=211 eval). `dw_rgb_fft_hp` test accuracy: **0.9395** (s17), **0.9385** (s43), **0.9275** (s89).
  - **Audio (`BELOW_TARGET`):** InTheWild (speaker-disjoint 53 speakers: 1,787/453/323/458) + external DFADD (1,050 rows). `audio_c2_dw_res_mel` test accuracy: **0.7707** (s17), **0.8472** (s43), **0.8734** (s89).
  - **News (`BELOW_TARGET`):** AVeriTeC (3,441 claims / 8,664 source-only passages / 376 test) + auxiliary VitaminC (6,000 pairs); IndicClaimBuster BLOCKED. `hybrid_claim_evidence_net` test accuracy: **0.5319** (s17), **0.5691** (s43), **0.5266** (s89).
  - **Video (`BLOCKED`):** 20 public benchmarks audited (all gated or unauthorized re-uploads); complete pipeline + acquisition guide ready (`0` test rows in `manifest.jsonl`).
- **Verification:**
  - Full pytest suite (`cd product && arch -arm64 .venv/bin/pytest -v`): **58 passed**, 1 warning in 17.45s.
  - Final benchmark scoring (`arch -arm64 product/.venv/bin/python Veritas-Agent/score.py score product/reports/local90/benchmark`): exited 2 (`all_four_met: false`), 0 schema/integrity errors; all prediction files (`image-{17,43,89}.jsonl`, `audio-{17,43,89}.jsonl`, `news-{17,43,89}.jsonl`) present in `product/reports/local90/benchmark/`.
  - Final report written to `product/reports/local90/FINAL.md`.
