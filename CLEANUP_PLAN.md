# Cleanup Plan for MediScan 2.0

## Baseline
- Git commit: `de4b2a8` (System in working state)
- Tests: 81 passed
- Pre-existing uncommitted change: `tests/test_b2.py` (user-owned, left untouched)

## Completed Changes

### Archived (moved to local `archive/`, not committed to git)
`archive/` is listed in `.gitignore`, so the archive lives only in the working tree.
Git history records only the removal of these files from their original paths.

- `scripts/medicine_dataset_cleaner.ipynb`
- `scripts/composition_usage_verified.csv`
- `scripts/composition_usage_split_cold_allergy.csv`
- `data/reference_db.csv` (superseded by `data/ingredients.csv`)
- `data/brand_reference_db.csv` (superseded by `data/brands.csv`)
- `data/visual_train_labels.csv.bak`
- `data/siamese_train_split.csv`, `data/siamese_train_split_s0.csv`
- `data/siamese_val_split.csv`, `data/siamese_val_split_s0.csv`
- `results/siamese_A.pth`, `results/siamese_B.pth`, `results/siamese_C.pth`
- `results/siamese_patch.pth`
- `results/_smoke_test.pth`, `results/_smoke_test.config.json`, `results/_smoke_test.loss.csv`
- `results/siamese_model.config.json`, `results/siamese_model.loss.csv`
- `results/eval_real_7.csv`, `results/eval_real_7.json`
- `results/ocr_test_log_*.txt`

**Kept in place (production artifacts):**
- `results/siamese_model.pth`
- `results/gatekeeper.pth`
- `results/vision_embeddings.npz`

### Python import cleanup
- `scripts/eval_e2e.py` — removed unused `CANONICAL` import
- `scripts/ocr_only_batch.py` — removed unused `_read` import
- `__future__.annotations` imports left intact (protected by rules)

### Config cleanup
- `config.yaml` — added `# UNUSED — see cleanup commit` above keys not read by any code:
  `seed`, `categories`, `ocr.primary_engine`, `ocr.secondary_engine`, `ocr.psm`,
  `ocr.parallel_voting`, `preprocess`, `matcher.min_len`, `embedder`, `fusion`.
  No keys were removed.

## Notes
- No commented-out code blocks were found in `src/` or `scripts/`.
- No `HANDOFF.md` exists; `README.md` is empty and was left unchanged.
