from src.preprocess.ocr_multi import scan

NAMES = ["zoxafen", "paracetamol"]


def test_early_exit_when_clear():
    pulled = []

    def gen():
        for t in ["zoxafen 500 mg tablets", "x", "y", "z"]:
            pulled.append(t)
            yield t

    sc, n = scan(gen(), NAMES)
    assert n == 1 and len(pulled) == 1 and sc["zoxafen"] >= 0.95


def test_uses_all_when_unclear():
    _, n = scan(iter(["qq", "qq", "qq", "qq"]), NAMES)
    assert n == 4


def test_merges_best_across_rotations():
    sc, n = scan(iter(["junk", "zoxafen"]), NAMES)
    assert n == 2 and sc["zoxafen"] >= 0.95
