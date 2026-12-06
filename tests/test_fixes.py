import numpy as np
import pandas as pd
import pytest
from PIL import Image

from src import pipeline
from src.config import PROJECT_ROOT, load_config, require_file, resolve_path
from src.decision import _key, _norm, lookup_usage, make_decision, validate_brand_against_text
from src.text_branch import matcher


def test_load_config_independent_of_cwd(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    cfg = load_config()
    assert "decision" in cfg and "paths" in cfg


def test_load_config_missing_file_is_a_clear_error():
    with pytest.raises(FileNotFoundError, match="Config file not found"):
        load_config("does_not_exist.yaml")


def test_resolve_path_relative_absolute_and_missing_key(tmp_path):
    cfg = {"paths": {"a": "data/x.csv", "b": str(tmp_path / "y.csv")}}
    assert resolve_path(cfg, "a") == PROJECT_ROOT / "data/x.csv"
    assert resolve_path(cfg, "b") == tmp_path / "y.csv"
    with pytest.raises(KeyError, match="paths.zzz"):
        resolve_path(cfg, "zzz")


def test_require_file_raises_with_hint(tmp_path):
    with pytest.raises(FileNotFoundError, match="train it"):
        require_file(tmp_path / "nope.pth", "Weights", "train it")


def test_config_has_every_key_the_code_reads():
    cfg = load_config()
    for key in ("siamese_model", "gatekeeper_model", "vision_embeddings", "visual_labels",
                "reference_db", "brand_db", "composition_usage"):
        resolve_path(cfg, key)
    assert 0 < (cfg.get("decision") or {}).get("abstain_threshold", 0) < 1


def test_norm_alternative_names_and_strength():
    assert _norm("Paracetamol/Acetaminophen (325mg)") == "paracetamol"
    assert _norm("Chlorpheniramine Maleate (0.5mg/5ml)") == "chlorpheniramine maleate"
    assert _norm("Povidone-Iodine 5%") == "povidone iodine"


def test_key_ignores_salt_words():
    assert _key("Chlorpheniramine Maleate (2mg)") == _key("chlorpheniramine") == "chlorpheniramine"
    assert _key("Cetirizine Hydrochloride") == _key("cetirizine")


def test_validate_brand_is_salt_insensitive():
    ref = {"ingredients": ["chlorpheniramine maleate", "phenylephrine hydrochloride"]}
    out = validate_brand_against_text(ref, ["chlorpheniramine", "phenylephrine"])
    assert out["agreement"] == 1.0 and not out["missing_from_text"]


def _comp(rows):
    return pd.DataFrame(rows, columns=["short_composition1", "short_composition2",
                                       "short_composition3", "short_composition4", "usage_prim"])


def test_lookup_usage_tie_is_resolved_by_majority_not_row_order():
    comp = _comp([
        ["Cetirizine (10mg)", None, None, None, "Fever / Pain relief"],
        ["Cetirizine (5mg)", None, None, None, "Allergy"],
        ["Cetirizine (10mg)", None, None, None, "Allergy"],
        ["Cetirizine (10mg)", None, None, None, "Allergy"],
    ])
    assert lookup_usage(["cetirizine"], comp) == "allergy"


def test_lookup_usage_matches_salted_and_slashed_names():
    comp = _comp([["Paracetamol/Acetaminophen (500mg)", None, None, None, "Fever / Pain relief"]])
    assert lookup_usage(["paracetamol"], comp) == "fever_pain"
    comp2 = _comp([["Chlorpheniramine Maleate (4mg)", None, None, None, "Allergy"]])
    assert lookup_usage(["chlorpheniramine"], comp2) == "allergy"


def test_lookup_usage_below_half_overlap_returns_none():
    comp = _comp([["Paracetamol (500mg)", "Ibuprofen (400mg)", "Caffeine (30mg)", None, "Fever / Pain relief"]])
    assert lookup_usage(["paracetamol"], comp) is None

REF = pd.DataFrame([{"ingredient": "fexofenadine", "strength": "120mg", "category": "allergy", "aliases": ""}])
BRANDS = pd.DataFrame([{"brand": "Allegra", "ingredient": "fexofenadine", "strength": "120mg",
                        "category": "allergy", "aliases": ""}])
TEXT = {"ingredients": ["fexofenadine"], "category": "allergy", "support": {"fexofenadine": 1.0},
        "ocr_conf": 0.8, "backend": "stub", "raw_text": "each tablet contains fexofenadine 120 mg"}


def test_threshold_comes_from_config():
    low = make_decision(TEXT, None, REF, BRANDS, pd.DataFrame(), {"decision": {"abstain_threshold": 0.5}})
    high = make_decision(TEXT, None, REF, BRANDS, pd.DataFrame(), {"decision": {"abstain_threshold": 0.99}})
    assert low["status"] == "success"
    assert high["status"] == "abstain" and "below threshold 0.99" in high["abstain_reason"]


def test_weights_come_from_config():
    cfg = {"decision": {"abstain_threshold": 0.0, "w_support": 0.0, "w_ocr": 1.0}}
    assert make_decision(TEXT, None, REF, BRANDS, pd.DataFrame(), cfg)["confidence"] == pytest.approx(0.8)


def test_brand_printed_on_the_front_is_found_via_brand_text():
    only_back = make_decision(TEXT, None, REF, BRANDS, pd.DataFrame(), None)
    assert only_back["brand"] == "Not identified"
    with_front = dict(TEXT, brand_text=TEXT["raw_text"] + " allegra 120 allergy relief")
    res = make_decision(with_front, None, REF, BRANDS, pd.DataFrame(), None)
    assert res["brand"] == "Allegra" and res["brand_source"] == "text"


def test_matcher_index_is_cached_and_invalidated(monkeypatch):
    calls = []
    real = matcher._build_index
    monkeypatch.setattr(matcher, "_build_index", lambda db: (calls.append(1), real(db))[1])
    matcher._INDEX_CACHE.update(key=None, index=None)
    ref = pd.DataFrame([{"ingredient": "paracetamol", "category": "fever", "aliases": ""}])
    cfg = {"matcher": {"min_ratio": 80, "max_ngram": 3}}
    for _ in range(5):
        out = matcher.extract_composition("paracetamol tablets ip 500 mg", ref, cfg)
    assert out["ingredients"] == ["paracetamol"] and len(calls) == 1
    ref2 = pd.concat([ref, pd.DataFrame([{"ingredient": "ibuprofen", "category": "pain", "aliases": ""}])],
                     ignore_index=True)
    out2 = matcher.extract_composition("ibuprofen 400", ref2, cfg)
    assert out2["ingredients"] == ["ibuprofen"] and len(calls) == 2


def test_matcher_tolerates_missing_matcher_section():
    ref = pd.DataFrame([{"ingredient": "paracetamol", "category": "fever", "aliases": ""}])
    assert matcher.extract_composition("paracetamol", ref, {})["ingredients"] == ["paracetamol"]


def test_vision_ranking_dedupes_brands_and_maps_names(monkeypatch):
    emb = np.array([[1.0, 0.0], [0.8, 0.6], [0.0, 1.0]], dtype=np.float32)
    ids = np.array(["allegra", "allegra", "pantocid"])
    monkeypatch.setattr(pipeline, "_get_embedding", lambda img, cfg: np.array([1.0, 0.0], dtype=np.float32))
    brands = pd.DataFrame([{"brand": "Allegra", "aliases": ""}, {"brand": "Pantocid", "aliases": ""}])
    out = pipeline._run_vision_branch(Image.new("RGB", (8, 8)), brands, emb, ids, {}, top_k=5)
    assert [b for b, _ in out["top_k"]] == ["Allegra", "Pantocid"]
    assert out["brand"] == "Allegra" and out["similarity"] == 1.0
    assert out["margin"] == pytest.approx(1.0)


def _stub_ocr(monkeypatch, per_image):
    monkeypatch.setattr(pipeline, "_extract_text", lambda im, cfg, ref: per_image[id(im)])


def test_text_branch_picks_back_by_ingredients_and_merges_text(monkeypatch):
    front, back = Image.new("RGB", (8, 8)), Image.new("RGB", (8, 8))
    _stub_ocr(monkeypatch, {id(front): {"ingredients": [], "raw_text": "ALLEGRA"},
                            id(back): {"ingredients": ["fexofenadine"], "raw_text": "contains fexofenadine"}})
    best, f, b = pipeline._run_text_branch(front, back, {}, REF)
    assert b is back and f is front and best["ingredients"] == ["fexofenadine"]
    assert "ALLEGRA" in best["brand_text"] and "fexofenadine" in best["brand_text"]


def test_gatekeeper_overrides_ingredient_count_heuristic(monkeypatch):
    a, b = Image.new("RGB", (8, 8)), Image.new("RGB", (8, 8))
    _stub_ocr(monkeypatch, {id(a): {"ingredients": ["x", "y"], "raw_text": "a"},
                            id(b): {"ingredients": [], "raw_text": "b"}})
    _, front, back = pipeline._run_text_branch(a, b, {}, REF, sides={"A": 0, "B": 1})
    assert back is b and front is a


def test_single_image_defaults_to_back_unless_gatekeeper_says_front(monkeypatch):
    a = Image.new("RGB", (8, 8))
    _stub_ocr(monkeypatch, {id(a): {"ingredients": [], "raw_text": "a"}})
    assert pipeline._run_text_branch(a, None, {}, REF)[1:] == (None, a)
    assert pipeline._run_text_branch(a, None, {}, REF, sides={"A": 0})[1:] == (a, None)


def test_predict_rejects_non_medicine_when_gatekeeper_enabled(monkeypatch):
    a = Image.new("RGB", (8, 8))
    monkeypatch.setattr(pipeline, "_gatekeeper_label", lambda im: 2)
    monkeypatch.setattr(pipeline, "_extract_text", lambda *x: pytest.fail("OCR must not run"))
    cfg = {"gatekeeper": {"enabled": True}, "decision": {}}
    res = pipeline.predict(a, None, cfg, REF, BRANDS, None, None)
    assert res["status"] == "abstain" and "not look like a medicine" in res["abstain_reason"]


def test_predict_end_to_end_with_stubs(monkeypatch):
    front, back = Image.new("RGB", (8, 8)), Image.new("RGB", (8, 8))
    _stub_ocr(monkeypatch, {id(front): {"ingredients": [], "raw_text": "allegra 120"},
                            id(back): dict(TEXT)})
    monkeypatch.setattr(pipeline, "_get_embedding", lambda img, cfg: np.array([1.0, 0.0], dtype=np.float32))
    emb, ids = np.array([[1.0, 0.0]], dtype=np.float32), np.array(["allegra"])
    res = pipeline.predict(front, back, {"decision": {"abstain_threshold": 0.6}}, REF, BRANDS, emb, ids)
    assert res["status"] == "success" and res["brand"] == "Allegra"
    assert res["vision"]["predicted_brand"] == "Allegra"


def test_vision_setup_errors_are_not_swallowed(monkeypatch):
    front, back = Image.new("RGB", (8, 8)), Image.new("RGB", (8, 8))
    _stub_ocr(monkeypatch, {id(front): {"ingredients": [], "raw_text": ""}, id(back): dict(TEXT)})

    def boom(img, cfg):
        raise FileNotFoundError("Siamese weights not found")

    monkeypatch.setattr(pipeline, "_get_embedding", boom)
    emb, ids = np.array([[1.0, 0.0]], dtype=np.float32), np.array(["allegra"])
    with pytest.raises(FileNotFoundError):
        pipeline.predict(front, back, {"decision": {}}, REF, BRANDS, emb, ids)


def test_load_resources_requires_reference_db(tmp_path):
    cfg = {"paths": {k: str(tmp_path / f"{k}.csv") for k in
                     ("reference_db", "brand_db", "composition_usage", "vision_embeddings")}}
    with pytest.raises(FileNotFoundError, match="Ingredient reference DB"):
        pipeline.load_resources(cfg)


def test_load_resources_optional_parts_warn_not_crash(tmp_path, capsys):
    REF.to_csv(tmp_path / "ref.csv", index=False)
    cfg = {"paths": {"reference_db": str(tmp_path / "ref.csv"), "brand_db": str(tmp_path / "b.csv"),
                     "composition_usage": str(tmp_path / "c.csv"),
                     "vision_embeddings": str(tmp_path / "v.npz")}}
    _, ref_db, brand_db, emb, ids, comp = pipeline.load_resources(cfg)
    assert len(ref_db) == 1 and brand_db.empty and comp.empty and emb is None and ids is None
    assert "WARNING" in capsys.readouterr().out


def test_load_resources_rejects_inconsistent_index(tmp_path):
    REF.to_csv(tmp_path / "ref.csv", index=False)
    np.savez(tmp_path / "v.npz", embeddings=np.zeros((3, 4), np.float32), strip_ids=np.array(["a", "b"]))
    cfg = {"paths": {"reference_db": str(tmp_path / "ref.csv"), "brand_db": str(tmp_path / "b.csv"),
                     "composition_usage": str(tmp_path / "c.csv"), "vision_embeddings": str(tmp_path / "v.npz")}}
    with pytest.raises(ValueError, match="Corrupt vision index"):
        pipeline.load_resources(cfg)


def test_shared_transform_squashes_without_cropping():
    pytest.importorskip("torchvision")
    from src.vision_branch.transforms import INPUT_SIZE, image_to_tensor

    strip = Image.new("RGB", (900, 300), (255, 255, 255))
    for x in range(0, 900):
        if x < 20 or x >= 880:
            for y in range(300):
                strip.putpixel((x, y), (0, 0, 0))
    t = image_to_tensor(strip)
    assert tuple(t.shape) == (3, INPUT_SIZE, INPUT_SIZE)
    assert t[:, :, :3].mean() < t[:, :, 100:120].mean()
    assert t[:, :, -3:].mean() < t[:, :, 100:120].mean()


def _load_funcs(path, names, extra_ns=None):
    import ast
    import random as _random
    from pathlib import Path as _Path

    src = (PROJECT_ROOT / path).read_text(encoding="utf-8")
    tree = ast.parse(src)
    wanted = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in names]
    ns = {"pd": pd, "random": _random, "Path": _Path, "SPLIT_SEED": 42, "MIN_IMGS_FOR_VAL": 3,
          "IMG_EXT": {".jpg", ".jpeg", ".png", ".webp", ".bmp"}, **(extra_ns or {})}
    exec(compile(ast.Module(body=wanted, type_ignores=[]), path, "exec"), ns)
    return ns


def test_siamese_split_holds_out_whole_packs_when_pack_id_exists():
    split_df = _load_funcs("scripts/train_siamese.py", {"split_df"})["split_df"]
    rows = []
    for cls in ("a", "b"):
        for pack, n in (("p1", 2), ("p2", 2)):
            rows += [{"path": f"{cls}_{pack}_{i}.jpg", "class_id": cls, "pack_id": f"{cls}_{pack}"} for i in range(n)]
    train, val = split_df(pd.DataFrame(rows))
    assert set(val["pack_id"]).isdisjoint(set(train["pack_id"]))
    assert len(val) == 4 and val.groupby("class_id").pack_id.nunique().eq(1).all()


def test_siamese_split_without_pack_id_keeps_old_behaviour():
    split_df = _load_funcs("scripts/train_siamese.py", {"split_df"})["split_df"]
    rows = [{"path": f"{c}_{i}.jpg", "class_id": c} for c in ("a", "b", "tiny") for i in range(3 if c != "tiny" else 2)]
    train, val = split_df(pd.DataFrame(rows))
    assert len(val) == 2 and set(val["class_id"]) == {"a", "b"}


def test_gatekeeper_group_split_keeps_packs_together():
    split_groups = _load_funcs("scripts/train_gatekeeper.py", {"split_groups"})["split_groups"]
    rows = []
    for p in range(10):
        rows += [{"path": f"p{p}_front.jpg", "label": 0, "pack_id": f"p{p}"},
                 {"path": f"p{p}_back.jpg", "label": 1, "pack_id": f"p{p}"}]
    rows += [{"path": f"junk{i}.jpg", "label": 2, "pack_id": None} for i in range(10)]
    df = pd.DataFrame(rows)
    train, val = split_groups(df, 0.2, seed=1)
    assert len(train) + len(val) == len(df)
    assert set(val["pack_id"].dropna()).isdisjoint(set(train["pack_id"].dropna()))
    assert not (set(val["path"]) & set(train["path"]))
