"""Front calibration: softmax temperature vs open-set false accepts.
'own' side uses perturbed copies of the stored photo = UPPER BOUND. Open-set side uses real images. DEV."""
import numpy as np
import yaml
from PIL import Image, ImageEnhance, ImageFilter, ImageOps

from src.vision.embedder import embed_batch
from src.vision.front import _l2, front_images, load_front_ref, softmax_scores

cfg = yaml.safe_load(open("config.yaml"))
X, sids = load_front_ref("data/front_ref.npz")
df = front_images("data/labels.csv")
assert list(df["strip_id"]) == sids, "reference order differs from labels order"
PERT = [lambda im: im.rotate(10, expand=True),
        lambda im: ImageEnhance.Brightness(im).enhance(0.6),
        lambda im: im.crop((int(im.width*.1), int(im.height*.1), int(im.width*.9), int(im.height*.9))),
        lambda im: im.filter(ImageFilter.GaussianBlur(3))]
imgs, owner = [], []
for i, p in enumerate(df["image_path"]):
    base = ImageOps.exif_transpose(Image.open(p)).convert("RGB")
    for f in PERT:
        imgs.append(f(base)); owner.append(i)
Q = _l2(embed_batch(imgs)); owner = np.array(owner)
C = Q @ X.T
own = C[np.arange(len(Q)), owner]
oth = np.where(np.arange(len(sids))[None, :] == owner[:, None], -9, C).max(axis=1)
S = X @ X.T; np.fill_diagonal(S, -9); opn = S.max(axis=1)
print(f"cosine, perturbed own photo : min {own.min():.2f}  median {np.median(own):.2f}")
print(f"cosine, perturbed vs best other pack: median {np.median(oth):.2f}  max {oth.max():.2f}")
print(f"cosine, REAL pack vs its nearest other pack (open set): median {np.median(opn):.2f}  max {opn.max():.2f}")
need = cfg["decision"]["possible_score"] / cfg.get("fusion", {}).get("front_only_cap", 0.85)
print(f"\nfront-only reaches 'possible' when probability >= {need:.3f}")
print("   T | own prob min / median | own >= need | open-set >= need (of %d)" % len(sids))
for T in (0.05, 0.07, 0.1, 0.15, 0.2):
    pt = np.array([softmax_scores(Q[n], (X, sids), T)[sids[owner[n]]] for n in range(len(Q))])
    fa = 0
    for i in range(len(sids)):
        keep = [j for j in range(len(sids)) if j != i]
        fa += max(softmax_scores(X[i], (X[keep], [sids[j] for j in keep]), T).values()) >= need
    print(f"{T:5.2f} | {pt.min():.2f} / {np.median(pt):.2f}        | {(pt >= need).sum():3d}/{len(pt)}    | {fa}")
