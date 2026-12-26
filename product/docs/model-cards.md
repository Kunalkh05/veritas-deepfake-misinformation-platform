# Model Cards

> **Honest Status:** None of the original PyTorch architectures ship with real-world trained production checkpoints in this offline workspace. Missing weights return `status="unavailable"` and `assessment="inconclusive"` explicitly.

## 1. `veritas_multibranch_cnn_v1` (`MultiBranchImageCNN`)
- **Task:** Synthetic image detection (binary: `no_signal_detected` vs `manipulation_indicated`).
- **Inputs:** RGB `(3,128,128)` + optional centered log-FFT `(1,128,128)` + optional 3×3 Laplacian high-pass residual `(3,128,128)`.
- **Inspiration:** S22 (frequency cues), S27 (dual-branch fusion with ablations).
- **Training Provenance:** Architecture only; procedural fixture smoke test verifies forward/backward/weight update/reload. Real dataset training **blocked** pending licensed image datasets (e.g., GenImage S19 / matched JPEG controls N29).
- **Calibration:** `uncalibrated` (`calibrated_probability: null`).
- **Limitations:** Cannot certify edited regions without localization labels (S06/X05). Vulnerable to compression shifts unless matched during training (S04/N29).

## 2. `FrozenEncoderLinearHead` (S20 Baseline)
- **Task:** Linear probe over L2-normalized frozen visual embeddings.
- **Inspiration:** S20 (Ojha et al., local PDF pp. 1–2, 4, 6, 8).
- **Status:** Runnable training head; requires locally provisioned frozen encoder weights.

## 3. `veritas_temporal_attention_v1` & `TemporalPoolingHead`
- **Task:** Video frame-sequence forgery scoring over deterministic uniform + shot-change frame samples with validity masks.
- **Inspiration:** S08 (unified frame budget), N25 (second-order temporal differences).
- **Limitations:** Frame-level score is **not** a validated temporal edit mask (S06). Face-only analysis cannot certify landscape footage. Missing faces emit `inconclusive` (N26).

## 4. `veritas_spectrogram_cnn_v1` (`SpectrogramCNN`)
- **Task:** Audio anti-spoofing over 40-bin log-mel spectrograms at 16 kHz, independent of ASR.
- **Limitations:** Transcripts or AV sync lags never prove synthetic voice; authentic dubbing/latency are explicit controls (X02/N27/P02).

## 5. `veritas_evidence_pair_nn_v1` (`EvidencePairClassifier`)
- **Task:** 3-class claim-passage stance (`supports`, `refutes`, `neutral`) using Unicode-safe `HashingMultilingualTokenizer` (English, Hindi, Marathi, Hinglish).
- **Limitations:** Procedural fixture smoke test only; real multilingual training requires curated human-verified claim/evidence splits (e.g., N20 IndicClaimBuster with evidence origin tags).

## 6. Local OCR (`tesseract`)
- **Version:** System binary at `/usr/local/bin/tesseract`.
- **Installed Packs:** `eng`, `osd`, `snum` (Devanagari `hin`/`mar` tessdata packs not currently installed; engine falls back to `eng` and reports this explicitly).
