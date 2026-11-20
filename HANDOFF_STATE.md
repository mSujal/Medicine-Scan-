# MediScan handoff (generated 2026-11-17 14:19)
git HEAD: b681238 | branch: main
git status: 10 modified/deleted, 61 untracked

## files (static import analysis from app.py; dynamic imports are not seen)
-- KEEP
   src/B0_upscale_sharpen.py                    2202 B  on the app.py path
   src/B2_names.py                              2208 B  on the app.py path
   src/B3_composition.py                        3074 B  on the app.py path
   src/category.py                              1585 B  on the app.py path
   src/decision.py                               886 B  on the app.py path
   src/embedder.py                              1081 B  on the app.py path
   src/front.py                                 1374 B  on the app.py path
   src/fusion.py                                 516 B  on the app.py path
   src/matcher.py                               2632 B  on the app.py path
   src/ocr_multi.py                             2143 B  on the app.py path
   src/pipeline.py                              3750 B  on the app.py path
   src/text_final.py                            1792 B  on the app.py path
   scripts/audit_data.py                        5114 B  produced a reported result or is a data tool
   scripts/exp1_degradation.py                  6043 B  produced a reported result or is a data tool
   scripts/exp2_ablation.py                     4844 B  produced a reported result or is a data tool
   scripts/exp3_classifier.py                   3234 B  produced a reported result or is a data tool
   scripts/exp6_cnn_category.py                 2834 B  produced a reported result or is a data tool
   scripts/exp7_tflite.py                       4212 B  produced a reported result or is a data tool
   scripts/failure_table.py                     1278 B  produced a reported result or is a data tool
   scripts/front_calibrate.py                   2287 B  produced a reported result or is a data tool
   scripts/ing_evidence.py                      2778 B  produced a reported result or is a data tool
   scripts/ing_policy_check.py                  2372 B  produced a reported result or is a data tool
   scripts/map_categories.py                    4828 B  produced a reported result or is a data tool
   scripts/ocr_variants_check.py                3672 B  produced a reported result or is a data tool
   scripts/text_branch_eval.py                  9098 B  produced a reported result or is a data tool
   scripts/text_branch_final.py                 5329 B  produced a reported result or is a data tool
   scripts/text_branch_handoff.py              12039 B  produced a reported result or is a data tool
   scripts/text_final_check.py                  3012 B  produced a reported result or is a data tool
   tests/test_app_smoke.py                       244 B  test
   tests/test_category.py                        583 B  test
   tests/test_decision.py                       1181 B  test
   tests/test_decision_tiers.py                  605 B  test
   tests/test_degrade.py                        1048 B  test
   tests/test_embedder.py                        492 B  test
   tests/test_front_roundtrip.py                 758 B  test
   tests/test_fusion_pipeline.py                1750 B  test
   tests/test_map_categories.py                  719 B  test
   tests/test_matcher.py                        2715 B  test
   tests/test_names.py                          1488 B  test
   tests/test_ocr.py                             693 B  test
   tests/test_ocr_multi.py                       588 B  test
   tests/test_text_final.py                      820 B  test
   tests/test_textbranch.py                     1738 B  test
   tests/test_upscale.py                        1176 B  test
   tests/test_upscale_gray.py                    981 B  test
   app.py                                       2508 B  entry point
-- REVIEW
   src/B1_OCR.py                                 799 B  used only by: scripts/compare_preprocess.py, scripts/ocr_folder.py, src/textbranch.py, tests/test_ocr.py
   src/B4_confidence.py                          918 B  used only by: tests/test_decision.py
   src/config.py                                 494 B  used only by: scripts/compare_preprocess.py, scripts/diagnose_ocr.py, scripts/ocr_folder.py, scripts/text_branch_eval.py, tests/test_ocr.py
   src/degrade.py                               1981 B  used only by: scripts/exp1_degradation.py, tests/test_degrade.py
   src/preprocess.py                             722 B  used only by: scripts/compare_preprocess.py
   src/text_eval.py                              597 B  used only by: scripts/text_branch_eval.py, tests/test_textbranch.py
   src/textbranch.py                            1473 B  used only by: scripts/diagnose_ocr.py, scripts/text_branch_eval.py, tests/test_textbranch.py
   src/textbranch_multi.py                       677 B  used only by: scripts/text_branch_final.py
   scripts/compare_preprocess.py                2366 B  not classified: keep only if it reproduces a result you report
   scripts/diagnose_ocr.py                      5777 B  not classified: keep only if it reproduces a result you report
   scripts/embed_check.py                        631 B  not classified: keep only if it reproduces a result you report
   scripts/front_crop_check.py                  1761 B  not classified: keep only if it reproduces a result you report
   scripts/front_extra_eval.py                  1863 B  not classified: keep only if it reproduces a result you report
   scripts/ocr_folder.py                         908 B  not classified: keep only if it reproduces a result you report
   scripts/ocr_sweeps.py                        6230 B  not classified: keep only if it reproduces a result you report
   scripts/second_photo_check.py                1804 B  not classified: keep only if it reproduces a result you report
-- ARCHIVE
   src/split.py                                 1498 B  imported by nothing

## gates
config dead top-level keys (never referenced in code): ['categories', 'embedder']
config decision: {'min_score': 0.9, 'possible_score': 0.75, 'min_margin': 0.1} | front: {'temperature': 0.07} | fusion: {'w_text': 0.7, 'w_img': 0.3}
[PASS] G1 no empty or unparsable .py files: empty=[] syntax_errors=0
[PASS] G2 config sanity: ok
[PASS] G3 required data files: missing: none
[PASS] G5 OCR smoke test (real Tesseract run): r004: top=cetamol expected=cetamol 6.5s rotations=4 ingredients=['paracetamol']

## frozen text branch (settings are what the code does; numbers are read from results CSV)
B0 upscale: bicubic to min_long_side, max 2400, sharpen OFF on the OCR path
B1 OCR: Tesseract eng, psm 11, CLAHE clip 2.5 tile 8x8, 4 rotations in parallel, plus ONE gray psm-11 pass at the best rotation (ingredients)
B2 names: Damerau-Levenshtein n-grams, min_len 4, candidate floor 0.75
B3 composition: dictionary/rules. B4/decision: confident / possible / abstain tiers from config.yaml
bottle: images 8 | brand hit 2 | confident 0 | confident-wrong 0 | ingredients 6/20 (extra 0)
strip: images 20 | brand hit 14 | confident 10 | confident-wrong 0 | ingredients 20/29 (extra 0)
brand misses: r001(allegra), r003(armetro), b001(arsildx), b002(aryadine), r005(chymoral forte), r017(primol), r018(set), b003(tusqdm), b003(tusqdm), b004(tusqx), b004(tusqx), r020(zoxafen)
NOTE: results CSV came from the sequential early-exit version; parallel gave identical answers on 6 images only.
ALL NUMBERS ARE DEV, NOT HELD-OUT: 24 packs, one per brand, dictionary contains the eval packs.

## known limits (from your terminal outputs)
- unread brand text on: allegra, armetro, primol, set, zoxafen, chymoral forte, bottles tusqdm/tusqx; 'set' is blocked by min_len=4 and its OCR is noise
- b004 returns almox at 0.80 (possible-tier, wrong); synthetic r016@25% legibility returned pantop (exact token 'pantop')
- front branch only matches near-copies of stored photos (real second photo ranked 6th/8th of 21); F1 crop untested at scale
- ingredient evidence is NOT used for brand identity (5/28 open-set false accepts at 1.0; 5 pack pairs share identical ingredient sets)
- not done: learned fusion, BERT correction (exp 5), ESPCN/EDSR, Android app. Category TODOs unfilled by design.
- B1_OCR.read_text is not on the frozen path (ocr_multi calls pytesseract directly): decide after the demo

## dry run: would archive 1 files: ['src/split.py']

TEXT BRANCH GATE: PASS
