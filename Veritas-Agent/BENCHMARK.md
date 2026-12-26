# Fixed evaluation contract

The target is 90% ordinary accuracy for EACH task on EACH of three runs with independently initialized training seeds 17, 43, 89. Do not average away a failure. Replaying a single checkpoint only checks determinism. Keep every failure, abstention and unsupported input in the denominator. A valid insufficient_evidence prediction is a factual class. It is different from a technical abstention. Report per-class recall, macro F1, balanced accuracy, confusion matrices and a majority-class baseline to expose shortcuts. Include a held-out alternative source or generator where possible and clearly separate external results. Do not claim general real-world 90% from one corpus. A poor minority-class score is a serious limitation even when the target is met.

## Lock before fitting

Create a fresh product/reports/local90/benchmark directory D. Reuse this directory after interruptions. Predeclare the eligible original items, class mapping, collection window, split algorithm, grouping, candidate spaces, stopping rules, named datasets, seeds and metrics in protocol.json. Use a script to assemble manifest.jsonl from trusted annotations without showing test labels to trainers. Example format only, with placeholders to replace:

    {"id":"img_001","task":"image","label":"camera","split":"train","groups":["parent:001","event:unique_event"],"sha256":"<64 lowercase hex characters>","source":"<actual dataset/version/item>","rights":"<licence record>","kind":"real_benchmark"}

Use image labels camera/synthetic, video authentic/manipulated, audio bona_fide/spoof, news supported/refuted/insufficient_evidence/conflicting_evidence. Use train/dev/calibration/test/external. Give every item a globally unique ID and joined group keys for original source item, near duplicates, identities, speakers, events, translations and derivatives as relevant. Use identical keys for related examples across modalities. Compute the digest of the input bytes or canonical unlabelled claim record. Enforce one original decision unit per test row. Independently verify byte hashes and duplicate test samples. Do not assign group IDs arbitrarily to avoid leakage checks. Fit vocabulary, normalizers and learned features only on training data. Calibrate on a separate partition. A minimum of 100 held-out items and 10 per target class per task is a screening rule for this kit, not a guarantee of statistical power. Do not discard difficult examples to balance a test.

Run python3 -B Veritas-Agent/score.py lock D once before development, replacing D with the actual path. Use original unmodified scorer. If one task has no eligible data, lock the others. Never recreate the lock to erase failed scores. Preserve prior cohorts. The lock detects accidental edits. It cannot prove data authenticity or prevent deliberate tampering.

## Run final evaluation

Train/develop with test labels and examples hidden. Once model configs, thresholds and data are final, save their hashes and three distinct training records per task. Generate predictions for all seeds BEFORE seeing any held-out scores. Use a separate scoring process. Never send gold labels, source IDs or file names to models. Produce D/image-17.jsonl, D/image-43.jsonl and so on for each of the four task names. Each file must include exactly one row for every corresponding test ID, including errors.

    {"id":"img_001","input_sha256":"<same input digest>","model_id":"<checkpoint digest>","seed":17,"prediction":"camera"}

Also allow abstain and error. For decisive news predictions include a nonempty evidence_ids array. Independently validate passage support, time cutoff, and opposing sources for conflicts. Record separately how many correct verdicts have valid evidence. Checkpoint provenance, semantic evidence quality and actual training independence require review beyond the scorer.

Run python3 -B Veritas-Agent/score.py score D and save stdout to product/reports/local90/scores.json. Exit 0 means every numeric screen passed, 2 means below or incomplete, 1 means invalid inputs. Do not lose output on code 2. With no benchmark data report BLOCKED rather than inventing rows. Preserve partial results. The scorer uses descriptive Wilson intervals. Add paired cluster bootstrap intervals by independent group where supported. Software fixtures in test_score.py only exercise the file schema in temporary paths. Never use them as real data. Once results are revealed, further model changes require a new untouched evaluation cohort. No endless test-set hunting.
