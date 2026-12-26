# Data Documentation & Split Discipline

## Local Isolated Test Corpus (`veritas/fixtures/test_corpus.jsonl`)
- Clearly tagged `is_fixture: true` and `origin: "local_fixture"`.
- Excluded from normal queries unless `use_fixtures=true` is explicitly requested.
- Covers: Nagpur 2021 reused-clip scenario, post-cutoff 2026 exclusion test, conflicting independent sources + syndicated duplicate copy, disclosed synthetic illustration event, Hindi (`hi`), Marathi (`mr`), and hostile prompt-injection HTML sample.
- **Research PDFs are NEVER ingested into the evidence store or used for training.**

## Split & Leakage Rules (`veritas/training/manifest.py`)
Mandatory manifest fields: `sample_id, split, hash, license, source_group, label`.
`assert_no_leakage()` rejects overlaps across `train`, `val`, `calibration`, `test`, and `external_test` for:
- Exact file `hash`
- `parent_media_id` (original video and derivative frames, S01/X01)
- `identity_group` (actor/subject isolation, S03/S14/N28)
- `event_group` (shared news event isolation, S37/N19)
- `translation_group` (cross-lingual variants)
- `source_group` (publisher/dataset isolation, S38/S51)
- Optional `generator` (generator-disjoint external testing, S07/S19/X03)

## Real-World Dataset Requirements (Pending Owner Acquisition)
- **Video/Face Forensics:** e.g., DFDC (S03, consent limits), Celeb-DF (S02), DF40 (S07) — verify dataset license and research-only terms before downloading.
- **AI-Generated Images:** GenImage (S19) with matched JPEG/resolution settings (N29).
- **Multilingual Evidence Verification:** IndicClaimBuster (N20, tag curated vs generated evidence), MMCFND (N34, provisional — news classification only, not dated evidence retrieval).
- **WhatsApp India Note (N19):** ~34% reused-context rate applies only to the sampled 2019 political groups; never generalize to all Indian WhatsApp traffic.
