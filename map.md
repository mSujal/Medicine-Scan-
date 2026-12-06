# MediScan 2.0 — Codebase Map

A complete index of every meaningful path in this repository, what it contains, and how the
pieces connect.

> Run everything from the repository root. `src/config.py` resolves relative paths against
> `PROJECT_ROOT = Path(__file__).resolve().parents[1]` (the repo root), not the current
> working directory.

---

## 1. What the project does

Medicine-package identification from photos of a medicine box/strip:

```
                  ┌─────────────────────────────────────────────┐
  image(s)  ───▶  │ (optional) Gatekeeper: front / back / junk  │
                  └─────────────────────────────────────────────┘
                        │                            │
                        ▼                            ▼
            ┌───────────────────────┐    ┌───────────────────────────┐
            │ TEXT BRANCH           │    │ VISION BRANCH             │
            │ EasyOCR → variants →  │    │ Siamese MobileNetV2 →     │
            │ ingredient matcher    │    │ embedding → cosine vs     │
            │ (reference_db.csv)    │    │ vision_embeddings.npz     │
            └───────────────────────┘    └───────────────────────────┘
                        │                            │
                        └────────────┬───────────────┘
                                     ▼
                     ┌─────────────────────────────────┐
                     │ DECISION LAYER (ingredient-first)│
                     │ fuse · cross-validate · abstain │
                     └─────────────────────────────────┘
                                     ▼
                {brand, composition, strengths, uses, use_case, confidence}
```

The text branch is the primary evidence. The vision branch supplies a brand guess that is only
accepted when its reference composition is consistent with the printed ingredients.

---

## 2. Repository tree (annotated)

```
Mediscan-2.0/
├── AGENTS.md                    Agent/onboarding notes (git-ignored)
├── README.md                    Empty placeholder
├── requirements.txt             Empty placeholder (deps installed manually)
├── config.yaml                  All thresholds, OCR/preprocess settings, paths
├── app.py                       Streamlit UI entry point
├── map.md                       This file
│
├── src/                         Core library
│   ├── __init__.py              Empty (makes src a package)
│   ├── config.py                YAML loading, path resolution, file checks
│   ├── preprocess.py            Crop/warp foil, upscale, glare/sharpness, OCR variants
│   ├── pipeline.py              Orchestration: resources → branches → decision
│   ├── decision.py              Fusion / cross-validation / abstention logic
│   ├── text_branch/
│   │   ├── ocr.py               EasyOCR multi-variant + multi-rotation voting
│   │   └── matcher.py           OCR text → canonical active ingredients
│   └── vision_branch/
│       ├── siamese.py           SiameseNetwork (MobileNetV2 → 128-d embedding)
│       ├── gatekeeper.py        GatekeeperModel (MobileNetV2 → front/back/junk)
│       ├── embedder.py          Cached model loading + get_embedding() (serving)
│       ├── gatekeeper_inference.py  Cached gatekeeper + classify_image_side()
│       ├── transforms.py        THE shared image→tensor pipeline (train/eval/serve)
│       └── weights.py           Strict state_dict loader with loud failures
│
├── scripts/                     Training / indexing / evaluation / data prep
│   ├── train_siamese.py         Train embedding network (patch-based, A/B/C configs)
│   ├── eval_siamese.py          Retrieval benchmark on held-out splits
│   ├── build_vision_index.py    Build results/vision_embeddings.npz
│   ├── train_gatekeeper.py      Train front/back/not-medicine classifier
│   ├── medicine_dataset_cleaner.ipynb   Dataset cleaning/usage-labeling notebook
│   ├── composition_usage_verified.csv           Intermediate usage table
│   └── composition_usage_split_cold_allergy.csv Intermediate usage table
│
├── tests/                       Standalone scripts (mostly not pytest tests)
│   ├── check_pipeline.py        Main integration checker (full / OCR-only / quality)
│   ├── test_fixes.py            pytest regression suite for the current refactor
│   ├── test_text_branch2.py     pytest ingredient-matcher tests
│   ├── test_text_branch.py      Batch EasyOCR vs PaddleOCR comparison harness
│   ├── parallel_test.py         Parallel micro-rotation OCR experiment
│   ├── test_ocr.py              Single-image EasyOCR/PaddleOCR smoke test
│   ├── test_gatekeeper.py       Single-image gatekeeper classifier test
│   ├── test_siamese.py          Legacy retrieval accuracy test
│   ├── diagnose_ocr.py          Legacy EasyOCR debug script (stale import, see §9)
│   └── images.txt               Sample image list for test_text_branch.py
│
├── data/                        CSV knowledge bases + raw photos
│   ├── reference_db.csv         REQUIRED: ingredient → strength/category/aliases
│   ├── brand_reference_db.csv   Brand → ingredients/strength/category/aliases
│   ├── composition_usage.csv    Composition → use case (usage, usage_prim, usage_both)
│   ├── visual_train_labels.csv  Training labels (path, class_id, face, …)
│   ├── siamese_train_split.csv  Generated train split (default split seed)
│   ├── siamese_val_split.csv    Generated held-out split (default split seed)
│   ├── siamese_train_split_s0.csv  Alternate split (--split-tag _s0)
│   ├── siamese_val_split_s0.csv    Alternate split (--split-tag _s0)
│   ├── products.csv             Curated strip metadata (brand, ingredients, category)
│   ├── brands.csv               Brand-level review/curation table
│   ├── categories.csv           Supported category taxonomy
│   ├── category_map.csv         Strip → category decision audit table
│   ├── combinations.csv         Ingredient-combination → usage lookup
│   ├── ingredients.csv          Ingredient knowledge base (aliases, class, strengths)
│   ├── filtered_medicines.csv   Cleaned name/composition/usage subset
│   ├── indian_medicines.csv     Raw source dataset (~254k rows)
│   ├── indian_medicines_cleaned.csv        Deduplicated source dataset
│   ├── indian_medicines_with_usage_full.csv Source dataset + usage labels
│   └── raw/                     Photos (git-ignored)
│       ├── collected/           37 phone photos of physical packs
│       ├── online/              65 web product images
│       ├── real/                45 real-world pack photos
│       ├── not_medicine/        65 negative examples (boxes, faces, wrappers…)
│       └── straightner_data/
│           ├── blister_side/    53 cropped front/blister images
│           └── text_side/       56 cropped back/ingredient-text images
│
└── results/                     Generated artifacts (mostly git-ignored)
    ├── siamese_model.pth        Served Siamese weights
    ├── siamese_A.pth            Experiment A (full view, no patches)
    ├── siamese_B.pth            Experiment B (patch-based)
    ├── siamese_C.pth            Experiment C (patch + cross-face positives)
    ├── siamese_patch.pth        Intermediate/last patch-trained checkpoint
    ├── gatekeeper.pth           Served gatekeeper weights
    ├── vision_embeddings.npz    Vision index: embeddings, strip_ids, paths
    ├── debug/text_branch/…      Per-image preprocessing + OCR debug dumps
    └── ocr_test_log_*.txt       Timestamped OCR test logs
```

Excluded from the tree: `.git/`, `.venv/`, `.pytest_cache/`, `__pycache__/`.

---

## 3. Entry points

| Entry point | Command | What happens |
|---|---|---|
| Streamlit UI | `streamlit run app.py` | Upload front/back → `load_resources()` → `predict()` → result card |
| CLI pipeline test | `python tests/check_pipeline.py front.jpg back.jpg` | Full pipeline, JSON output |
| OCR debug | `python tests/check_pipeline.py back.jpg --ocr-only --debug-dir debug_out` | Text branch only + saved variants |
| Quality check | `python tests/check_pipeline.py back.jpg --quality` | Glare/blur/strip-detection only |
| Programmatic | `from src.pipeline import predict_from_paths` | Loads images + cached resources, returns decision dict |

---

## 4. Core modules — file by file

### `app.py` (85 lines)
Streamlit front end.

- `get_models()` — `@st.cache_resource` wrapper around `pipeline.load_resources()`.
- Builds two upload widgets, converts to RGB `PIL.Image`, calls
  `predict(back_img, front_img, cfg, ref_db, brand_db, vis_emb, vis_ids)`.
- Renders brand / composition / use case and a safety disclaimer.
- Note: it does **not** pass `comp_db` (6th positional argument), so composition→usage lookup
  is disabled in the UI path.

### `src/config.py` (49 lines)
Config + path plumbing.

| Symbol | Purpose |
|---|---|
| `PROJECT_ROOT` | Repo root, used to anchor every relative path |
| `load_config(path="config.yaml")` | YAML load; tries `PROJECT_ROOT` then CWD; clear `FileNotFoundError` |
| `cfg_get(cfg, section, key, default)` | Safe nested lookup for missing sections |
| `resolve_path(cfg, key)` | `cfg["paths"][key]` → absolute `Path`; raises `KeyError` if key absent |
| `require_file(path, what, hint)` | Loud `FileNotFoundError` for required artifacts |

### `src/pipeline.py` (343 lines)
Top-level orchestration. Heavy imports (`torch`, EasyOCR) are lazy so the module imports
cheaply and tests can stub the branches.

| Symbol | Purpose |
|---|---|
| `_extract_text`, `_get_embedding`, `_gatekeeper_label` | Lazy branch wrappers (monkeypatched by tests) |
| `load_resources(cfg=None)` | Returns `(cfg, ref_db, brand_db, vis_embeddings, vis_strip_ids, comp_db)` |
| `get_resources(reload=False)` | Process-level cache around `load_resources` |
| `_run_vision_branch(...)` | Embed front image, cosine-rank index, one best row per brand, return brand/confidence/top-k/margin |
| `_pick_back(results, sides)` | Chooses the ingredient-carrying image via gatekeeper, then ingredient/text counts |
| `_run_text_branch(img_A, img_B, cfg, ref_db, sides)` | OCRs provided images, merges `brand_text`, returns `(best_text, front_img, back_img)` |
| `predict(...)` | Gatekeeper → text branch → vision branch → `make_decision` |
| `predict_from_paths(path_a, path_b=None)` | File-path convenience wrapper using cached resources |

`load_resources` requires `data/reference_db.csv`; brand DB, composition table and vision
index are optional and only warn when missing.

### `src/decision.py` (433 lines)
Ingredient-first fusion, cross-validation and abstention.

Module defaults (all overridable via `config.yaml → decision.*`):

| Constant | Default | Meaning |
|---|---|---|
| `ABSTAIN_THRESHOLD` | `0.60` | Text confidence below this → abstain |
| `MIN_AGREEMENT` | `0.50` | Brand recipe overlap needed before accepting a brand |
| `BRAND_MIN_SCORE` | `0.88` | Fuzzy score for a brand name found in OCR text |
| `W_SUPPORT`, `W_OCR` | `0.7`, `0.3` | Confidence blend weights |
| `DEFAULT_SUPPORT`, `DEFAULT_OCR` | `0.8`, `0.6` | Fallbacks when OCR reports nothing |

| Symbol | Purpose |
|---|---|
| `_params(cfg)` | Reads policy values from `cfg["decision"]` |
| `_norm`, `_key` | Normalise names (strip strengths/alternatives/salt words) |
| `resolve_composition` | Canonical ingredient → category via `reference_db.csv` |
| `lookup_brand_reference` | Exact brand/alias → reference recipe |
| `match_brand_in_text` | Fuzzy brand search in the OCR text |
| `lookup_usage` | Jaccard match against `composition_usage.csv`, majority-vote ties |
| `printed_strengths` | Strength printed next to an ingredient name |
| `possible_other_actives` | Quantity-bearing names missing from `reference_db` |
| `validate_brand_against_text` | Agreement / missing / extra ingredients |
| `_text_confidence` | `w_support * mean(support) + w_ocr * ocr_conf` |
| `make_decision(...)` | Final result dict; abstains when no ingredient or confidence too low |

Output keys: `status`, `abstain_reason`, `brand`, `brand_source`, `composition`, `strengths`,
`uses`, `other_possible_actives`, `use_case`, `confidence`, `vision`, `text`, `best_guess`,
`evidence`, `warnings`.

### `src/preprocess.py` (207 lines)
OpenCV preprocessing utilities.

| Symbol | Purpose |
|---|---|
| `autocrop_saliency(img)` | Largest-contour rotate/crop (used only when `vision.autocrop`) |
| `clean_for_cnn(img, size)` | Plain resize to 224×224 |
| `crop_foil(img)` → `(rgb, found)` | Find and perspective-warp the strip/foil quad |
| `upscale(rgb, factor, max_side)` | 2.5× upscale with a 3200 px cap |
| `glare_fraction(rgb)` | Fraction of blown-out, low-saturation pixels |
| `sharpness(rgb)` | Laplacian variance on a 1000 px-wide copy |
| `check_quality(img)` | Returns `{ok, issues, glare, sharpness, crop_found}` |
| `prepare_foil(img)` | Pick least-glary frame, crop, upscale; returns `(rgb, info)` |
| `get_ocr_variants(rgb)` | `{rgb, flat (illumination-flattened), clahe}` |
| `get_hard_variants(flat)` | `{adaptive, adaptive_inv}` threshold images |
| `_flatten_illumination`, `_clahe_rgb`, `_find_foil_quad`, `_warp_quad`, `_order_points` | Internals |

### `src/text_branch/ocr.py` (172 lines)
EasyOCR voting pipeline.

| Symbol | Purpose |
|---|---|
| `get_easyocr_reader(languages)` | Process-level singleton, GPU auto-detect |
| `_read(reader, img, min_conf)` | OCR one array → `(text, length-weighted confidence)` |
| `_run(...)` | One variant × one rotation + ingredient extraction |
| `_collect(...)` | Fast orientation search then remaining variants, optional hard variants |
| `_select(runs, ...)` | Score = `0.5·dict coverage + 0.3·vote agreement + 0.2·OCR conf`; union ingredients with ≥ `min_votes` |
| `extract_text(img, cfg, ref_db)` | Main text-branch call → ingredients/category/raw_text/support/ocr_conf/backend |
| `extract_raw_text(img, cfg, engine)` | Debug call → per-variant text, best rotation, deskewed array |

### `src/text_branch/matcher.py` (129 lines)
OCR text → canonical active ingredients.

- Tokenises, repairs common OCR digit substitutions (`0→o`, `1→l`, `5→s`), builds 1–3-grams.
- `_strip_salts` removes generic salt words (`hydrochloride`, `sodium`, `maleate`, …).
- `_calculate_similarity` uses Damerau–Levenshtein; exact = 1.0, merged prefix = 0.95.
- `_build_index` groups reference rows per ingredient; `_get_index` caches by content fingerprint.
- `extract_composition(text, ref_db, cfg)` returns `{ingredients, category}` and drops nested
  hits (e.g. `cetirizine` when `levocetirizine` matched).

### `src/vision_branch/siamese.py` (38 lines)
`SiameseNetwork(embedding_dim=128, pretrained=True)`:
MobileNetV2 features → avgpool → 1280→512→ReLU→128, L2-normalised.
`forward_one(x)` returns one embedding; `forward(a, b)` returns a pair.

### `src/vision_branch/gatekeeper.py` (19 lines)
`GatekeeperModel`: MobileNetV2 features → avgpool → Linear(1280→3), classes
`0=front`, `1=back`, `2=not_medicine`.

### `src/vision_branch/embedder.py` (59 lines)
Serving-side embedding.

- `autocrop_enabled(cfg)` — single switch for `vision.autocrop`.
- `load_model(path=None, cfg=None)` — cached model, resolves `paths.siamese_model`.
- `get_embedding(img, model=None, autocrop=None)` — unit-normalised `(128,)` float32.

### `src/vision_branch/gatekeeper_inference.py` (58 lines)
- `LABELS = {0: front, 1: back, 2: not_medicine}`
- `load_model(...)` — cached, resolves `paths.gatekeeper_model`.
- `classify_with_confidence(img)` → `(label, probability)`.
- `classify_image_side(img)` → label only (used by the pipeline).

### `src/vision_branch/transforms.py` (55 lines)
Single source of truth for image → tensor. Plain `Resize((224, 224))` + ImageNet norm — **no**
center crop, because strips are long and thin.

- `INPUT_SIZE`, `IMAGENET_MEAN`, `IMAGENET_STD`, `NORM`
- `eval_transform(size)` / `_EVAL_TF`
- `prepare_image(img, autocrop)` — RGB + optional saliency crop
- `image_to_tensor(img, autocrop)` — `(3, 224, 224)` tensor

### `src/vision_branch/weights.py` (28 lines)
`load_weights(model, path, device, train_hint)` — strict `state_dict` load, `eval()` mode,
clear `FileNotFoundError`/architecture mismatch errors.

---

## 5. Data catalog

### Files read by production code

| File | Rows | Columns | Used by |
|---|---|---|---|
| `data/reference_db.csv` | 44 | `ingredient, strength, category, aliases` (`aliases` pipe-separated) | Text matcher + decision `resolve_composition` |
| `data/brand_reference_db.csv` | 56 | `brand, ingredient, strength, category, aliases, sources` | Vision name mapping, brand cross-validation |
| `data/composition_usage.csv` | 449 | `Unnamed: 0, short_composition1..4, usage, usage_prim, usage_both` | `decision.lookup_usage` |
| `data/visual_train_labels.csv` | 147 | `path, class_id, source, face, width, height, role, n_phone, n_online` | Siamese training, gatekeeper training, index build |
| `results/vision_embeddings.npz` | — | keys `embeddings`, `strip_ids`, `paths` | Vision branch index |
| `data/raw/not_medicine/*` | 65 images | — | Gatekeeper class 2 |

### Training / source datasets (offline, not read at inference)

| File | Rows | Purpose |
|---|---|---|
| `data/indian_medicines.csv` | 253,975 | Raw scraped dataset |
| `data/indian_medicines_cleaned.csv` | 160,640 | Deduplicated tablet/syrup subset |
| `data/indian_medicines_with_usage_full.csv` | 160,640 | Above + usage labels |
| `data/filtered_medicines.csv` | 14,623 | Name/composition/usage subset |
| `data/combinations.csv` | 442 | Combination → primary/all usage |
| `data/ingredients.csv` | 798 | Ingredient KB: class, aliases, strengths, confusables |
| `data/brands.csv` | 56 | Brand curation/review table |
| `data/products.csv` | 40 | Curated strip metadata |
| `data/categories.csv` | 7 | Supported category taxonomy |
| `data/category_map.csv` | 41 | Strip → category audit/decision table |
| `data/siamese_train_split*.csv` | 133 | Splits written by `train_siamese.py` |
| `data/siamese_val_split*.csv` | 15 | Held-out splits written by `train_siamese.py` |
| `scripts/composition_usage_verified.csv` | — | Hand-verified usage rows (`short_composition1, short_composition2, usage`) |
| `scripts/composition_usage_split_cold_allergy.csv` | — | Cold/allergy-specific usage split |

### Raw images (`data/raw/`, git-ignored)

| Folder | Count | Content |
|---|---|---|
| `collected/` | 37 | Phone photos of physical packs (`<brand>_front_N.jpg`, `<brand>.jpg`) |
| `online/` | 65 | Web product images |
| `real/` | 45 | Real-world pack photos |
| `not_medicine/` | 65 | Negatives: `blisterlike_*`, `box_*`, `face*_*`, `household_*`, `wrapper_*` |
| `straightner_data/blister_side/` | 53 | Cropped front/blister views |
| `straightner_data/text_side/` | 56 | Cropped back/ingredient-text views |

Filename convention: `<brand>_<face>_<index>.<ext>`, where `face` is `front`, `back`, or
`left` (a side panel).

---

## 6. Model artifacts (`results/`)

| File | Purpose |
|---|---|
| `siamese_model.pth` | Deployed Siamese weights |
| `siamese_A.pth` | Experiment A: full-view only, no patches, no cross-face positives |
| `siamese_B.pth` | Experiment B: patch crops |
| `siamese_C.pth` | Experiment C: patches + 30 % cross-face positives |
| `siamese_patch.pth` | Latest patch-trained checkpoint |
| `gatekeeper.pth` | Front/back/not-medicine classifier weights |
| `vision_embeddings.npz` | Index: `embeddings` (N×128), `strip_ids` (brand/class ids), `paths` |
| `debug/text_branch/<image-stem>/` | OCR debug: original, crop, variants, per-engine text, `run.log` |
| `ocr_test_log_<timestamp>.txt` | Output of `tests/test_text_branch.py` |
| `eval/` | Created by `eval_siamese.py`: per-model misses, `summary_per_model.csv`, `patch_by_eval_seed.csv` |

`.gitignore` excludes `*.npz`, `data/raw/` and `results/front_embeddings.npz`, but **not**
`*.pth`: the checkpoints in `results/` are committed to the repo. The `.npz` index and all raw
photos stay local.

---

## 7. Scripts

### `scripts/train_siamese.py` (307 lines)
Patch-based Siamese training with `CosineEmbeddingLoss(margin=0.3)`.

Key pieces:
- `MedicineDataset` — each image yields 1 full view + `n_patches` random crops per epoch;
  alternates positive/negative pairs; `p_cross_face` picks opposite-face positives.
- `split_df(df, seed, min_imgs)` — holds out one image per class, or a whole `pack_id` when
  available; writes `data/siamese_{train,val}_split<tag>.csv`.
- CLI: `--csv --epochs --total-pairs --batch-size --lr --p-cross-face --n-patches --freeze
  --seed --split-seed --split-tag --out --full`.
- Outputs `<out>.pth`, `<out>.loss.csv`, `<out>.config.json` (consumed by the evaluator).

### `scripts/eval_siamese.py` (246 lines)
Retrieval benchmark: builds an index from each model's training split only, then scores
held-out images as full view, random patches, and opposite-face retrieval.
- `ImageNetBaseline` — untrained MobileNetV2 pooled features baseline.
- Groups models named `X_s0.pth`, `X_s1.pth`, … and reports mean ± std.
- CLI: `--model ... --baseline --train-csv --val-csv --eval-seeds --n-patches --out-dir`.
- Writes `results/eval/*_misses.csv`, `summary_per_model.csv`, `patch_by_eval_seed.csv`.

### `scripts/build_vision_index.py` (82 lines)
Embeds training images (fronts only by default) with the shared transform, saves
`results/vision_embeddings.npz`. Must be re-run after any preprocessing change or retrain.
CLI: `--csv --model --out --all-faces`.

### `scripts/train_gatekeeper.py` (188 lines)
Trains the 3-class gatekeeper with `CrossEntropyLoss`, group-aware (pack-level) validation
split, best-validation checkpointing, CSV history.
CLI: `--csv --not-medicine-dir --epochs --batch-size --lr --val-frac --seed --workers --out --full`.

### `scripts/medicine_dataset_cleaner.ipynb`
Notebook that produced the cleaned datasets and usage labels: loads
`indian_medicines.csv`, drops discontinued/irrelevant rows, filters tablets/syrups,
deduplicates, derives usage labels, and writes `composition_usage.csv`-style tables.

---

## 8. Tests

| File | Type | What it covers |
|---|---|---|
| `tests/check_pipeline.py` | CLI checker | Full pipeline, `--ocr-only`, `--quality`, `--debug-dir`, `--no-fast`, `--hard` |
| `tests/test_fixes.py` | pytest suite | Config/path resolution; normalisation; usage lookup; decision thresholds/weights; matcher cache; vision ranking; text-branch back selection; gatekeeper rejection; end-to-end with stubs; resource loading errors; shared transform; pack-aware splits |
| `tests/test_text_branch2.py` | pytest suite | Matcher: exact name, OCR typo, concatenated words, multi-ingredient, unrelated text |
| `tests/test_text_branch.py` | CLI harness | Batch EasyOCR vs PaddleOCR over an image list, skew estimation/deskew, glare removal, foil variants, timestamped logs/JSON |
| `tests/parallel_test.py` | CLI experiment | EasyOCR at micro-rotation angles in parallel, voting by ingredient matches |
| `tests/test_ocr.py` | CLI smoke test | One image through EasyOCR and/or PaddleOCR |
| `tests/test_gatekeeper.py` | CLI smoke test | One image through the gatekeeper classifier |
| `tests/test_siamese.py` | CLI legacy test | Retrieval accuracy over `role=train_index` vs `role=query` |
| `tests/diagnose_ocr.py` | CLI legacy debug | Raw EasyOCR text and ingredient extraction for one image |

Run the pytest suites with:

```bash
python -m pytest tests -q
```

---

## 9. Config reference (`config.yaml`)

Current sections:

| Section | Keys | Consumed by |
|---|---|---|
| `seed` | `42` | General reproducibility |
| `categories` | Human-readable labels | Documentation only |
| `ocr` | `primary_engine`, `secondary_engine`, `psm`, `languages`, `parallel_voting.*` | `text_branch/ocr.py` reads `languages`; `check_pipeline.py` sets `fast_orientation`/`hard_mode` at runtime. `primary_engine`/`secondary_engine`/`psm`/`parallel_voting` are currently unused by the live code |
| `preprocess` | `clahe`, `upscale`, `min_long_side`, `denoise` | Not read by `src/preprocess.py` today (constants are hard-coded) |
| `matcher` | `min_ratio: 80`, `min_len: 4`, `max_ngram: 3` | `text_branch/matcher.py` (`min_len` unused) |
| `embedder` | `name`, `input_size` | Documentation only; size is fixed in `transforms.py` |
| `fusion` | `w_text`, `w_img` | Not used by the ingredient-first decision layer |
| `decision` | `min_score`, `possible_score`, `min_margin` | Present but **unused**; `decision.py` expects `abstain_threshold`, `min_agreement`, `brand_min_score`, `w_support`, `w_ocr`, `default_support`, `default_ocr` |
| `paths` | `reference_images`, `products`, `labels`, `reference_db`, `vision_embeddings`, `results` | `src/config.resolve_path` |

### ⚠️ Known config gap

The current code reads path keys the checked-in `config.yaml` does not define:

`paths.brand_db`, `paths.composition_usage`, `paths.siamese_model`,
`paths.gatekeeper_model`, `paths.visual_labels`, and `decision.abstain_threshold`.

Because `resolve_path` raises on a missing key, `pipeline.load_resources()` currently fails at:

```
KeyError: 'config.yaml is missing paths.brand_db'
```

To make the code run as written, `config.yaml` needs at least:

```yaml
decision:
  abstain_threshold: 0.60
  min_agreement: 0.50
  brand_min_score: 0.88
  w_support: 0.7
  w_ocr: 0.3
  default_support: 0.8
  default_ocr: 0.6

vision:
  top_k: 5
  autocrop: false

gatekeeper:
  enabled: false

paths:
  brand_db: data/brand_reference_db.csv
  composition_usage: data/composition_usage.csv
  siamese_model: results/siamese_model.pth
  gatekeeper_model: results/gatekeeper.pth
  visual_labels: data/visual_train_labels.csv
```

### Other inconsistencies worth knowing

- `tests/diagnose_ocr.py` and `tests/test_text_branch.py` import `get_foil_variants` from
  `src.preprocess`, but the module now exposes `get_ocr_variants` / `get_hard_variants`.
  Those two scripts will fail at import until updated.
- `tests/test_siamese.py` still uses `Resize(256) + CenterCrop(224)` and a `role` split,
  which no longer matches the shared `transforms.py` preprocessing or the current label CSV
  (which uses `face`, not `role`).
- `app.py` calls `predict()` without `comp_db`, disabling the composition→usage lookup.
- `requirements.txt` and `README.md` are empty; install dependencies manually
  (`torch`, `torchvision`, `easyocr`, `paddleocr`, `pytesseract`, `rapidfuzz`, `opencv-python`,
  `streamlit`, `pandas`, `numpy`, `scikit-learn`, `pyyaml`, `pillow`).

---

## 10. End-to-end data flow (detailed)

```
predict_from_paths(path_a, path_b)
  │
  ├─ get_resources()                         # once per process
  │    ├─ load_config()                      # config.yaml
  │    ├─ reference_db.csv                   # required
  │    ├─ brand_reference_db.csv             # optional → warns
  │    ├─ composition_usage.csv              # optional → warns
  │    └─ vision_embeddings.npz              # optional → warns, vision disabled
  │
  ├─ gatekeeper (if gatekeeper.enabled)
  │    └─ classify_image_side(img) → 0/1/2
  │         └─ label 2 → immediate abstain result
  │
  ├─ text branch for each supplied image
  │    └─ extract_text(img, cfg, ref_db)
  │         ├─ prepare_foil: crop/warp → upscale → pick least-glary frame
  │         ├─ get_ocr_variants → {rgb, flat, clahe} (+ adaptive hard variants)
  │         ├─ EasyOCR over rotations (fast orientation first)
  │         ├─ extract_composition per run (matcher + reference DB)
  │         └─ _select: score runs, union voted ingredients, compute support
  │    └─ _pick_back: gatekeeper label or ingredient/text count
  │    └─ brand_text = concatenated raw text of ALL images
  │
  ├─ vision branch (front image + index present)
  │    └─ get_embedding(front_img)
  │    └─ cosine similarities → best row per distinct brand → top_k
  │
  └─ make_decision(text_result, vision_result, ref_db, brand_db, comp_db, cfg)
       ├─ resolve_composition (ingredient → category)
       ├─ text confidence = 0.7·mean(support) + 0.3·ocr_conf
       ├─ brand from OCR text (fuzzy, ≥ brand_min_score)
       │    └─ accepted only if recipe agreement ≥ min_agreement
       ├─ else brand from vision if composition-consistent
       ├─ printed_strengths + possible_other_actives
       ├─ lookup_usage (composition_usage.csv, Jaccard ≥ 0.5) → category fallback
       └─ abstain if no ingredients or confidence < abstain_threshold
```

---

## 11. Conventions and gotchas

- **Paths are repo-root relative.** Always run from the repo root; `load_config` also accepts
  a CWD fallback, but `resolve_path` is always rooted at `PROJECT_ROOT`.
- **One preprocessing pipeline.** `src/vision_branch/transforms.py` is used by training,
  evaluation, index building and serving. Never add another Resize/Crop elsewhere.
- **Rebuild the index after changes.** Any change to the Siamese weights or preprocessing
  invalidates `results/vision_embeddings.npz` (`python -m scripts.build_vision_index`).
- **Artifact tracking.** `*.pth` checkpoints are tracked in git; `*.npz` and `data/raw/` are
  git-ignored. Rebuild the index locally after pulling.
- **GPU auto-selection.** `torch.device("cuda" if available else "cpu")` appears in each
  torch-importing module; CPU works but is slower.
- **EasyOCR is initialised once** (module singleton). First call downloads/initialises models.
- **PaddleOCR env var.** `tests/test_ocr.py` sets `PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK=True`;
  `tests/test_text_branch.py` sets `FLAGS_use_mkldnn=0` before importing Paddle.
- **Ingredient-first policy.** Vision results never overwrite or block the text result; a
  disagreement is only a warning.
- **Salt-insensitive matching.** `hydrochloride`, `sodium`, `maleate`, etc. are stripped before
  comparison so `chlorpheniramine maleate` matches `chlorpheniramine`.
- **Nested-name suppression.** `cetirizine` is dropped when `levocetirizine` matched.
