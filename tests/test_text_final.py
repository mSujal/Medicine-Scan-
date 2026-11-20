import numpy as np

import src.text.text_final as tf

CFG = {"upscale": {"method": "none", "min_long_side": 100, "max_long_side": 2400, "max_scale": 3.0,
                   "sharpen": {"enabled": False, "amount": 0.6, "sigma": 1.2},
                   "sr_models": {}, "sr_scale": 3}}


def test_all_rotations_then_one_gray_pass(monkeypatch):
    calls = []

    def fake(g, k, psm=11):
        calls.append(k)
        return "zoxafen 500 mg tablets"

    monkeypatch.setattr(tf, "ocr_rotation", fake)
    r = tf.run_text_final(np.full((50, 80), 128, np.uint8), CFG,
                          {"zoxafen": "r1", "paracetamol": "r2"}, {"paracetamol": {"paracetamol"}})
    assert sorted(calls[:4]) == [0, 1, 2, 3] and len(calls) == 5
    assert r["rotations_used"] == 4
    assert r["brand_candidates"][0]["name"] == "zoxafen"
