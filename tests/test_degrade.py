import numpy as np
import pytest

from src.preprocess.degrade import degrade, rect_to_orig


@pytest.mark.parametrize("k", [0, 1, 2, 3])
def test_rect_mapping_matches_rot90(k):
    rng = np.random.RandomState(0)
    H, W = 37, 53
    rs = np.rot90(np.zeros((H, W), bool), k).shape
    for _ in range(20):
        x, y = rng.randint(0, rs[1] - 5), rng.randint(0, rs[0] - 5)
        w, h = rng.randint(1, rs[1] - x), rng.randint(1, rs[0] - y)
        m = np.zeros(rs, bool)
        m[y:y + h, x:x + w] = True
        r0, r1, c0, c1 = rect_to_orig(k, x, y, w, h, H, W)
        got = np.zeros((H, W), bool)
        got[r0:r1, c0:c1] = True
        assert (got == np.rot90(m, -k)).all()


def test_degrade_noop_at_100_and_nested():
    g = (np.random.RandomState(1).rand(60, 80) * 255).astype(np.uint8)
    boxes = [(0, 5 * i, 5 * i, 8, 8) for i in range(8)]
    assert (degrade(g, boxes, 100, 0) == g).all()
    c75, c25 = degrade(g, boxes, 75, 0) != g, degrade(g, boxes, 25, 0) != g
    assert c75.sum() > 0 and c25.sum() > c75.sum() and (c75 & ~c25).sum() == 0
