import numpy as np
import pandas as pd

import src.vision.front as fr


def test_build_and_load_roundtrip(tmp_path, monkeypatch):
    from PIL import Image
    imgs = []
    for n in ("a", "b"):
        p = tmp_path / f"{n}.png"
        Image.new("RGB", (8, 8)).save(p)
        imgs.append(str(p))
    csv = tmp_path / "l.csv"
    pd.DataFrame({"id": ["a-front", "b-front"], "strip_id": ["r1", "r2"], "side": ["front", "front"],
                  "image_path": imgs}).to_csv(csv, index=False)
    monkeypatch.setattr(fr, "embed_batch", lambda im: np.array([[1.0, 0.0], [0.0, 1.0]]))
    out = tmp_path / "ref.npz"
    assert fr.build_front_ref(str(csv), str(out)) == 2
    X, sids = fr.load_front_ref(str(out))
    assert X.shape == (2, 2) and sids == ["r1", "r2"]
