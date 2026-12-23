"""
Additional analyses (on the trained seed-0 models):
 1) Does moment normalisation really "align" the upright training images, or does
    it randomise their orientation and act as implicit augmentation?
 2) Robustness under controlled corruptions: extra noise and occlusion.
Results are written to results/robustness.json.
"""
import json

import numpy as np
import torch

from data import CLASSES, SYM
from models import SmallCNN
from orient import normalize_batch, estimate_angle
from run_experiments import predict, circ_err

torch.set_num_threads(2)
d = np.load("results/data_cache.npz")
out = {}

# --- 1) Residual orientation spread after moment normalisation ---
X, y = d["Xtr_upright"], d["ytr_upright"]
idx = np.arange(0, len(X), 4)
Xn, _ = normalize_batch(X[idx], "moments")
res = {}
for i, c in enumerate(CLASSES):
    k = SYM[c]
    if k == 0:
        continue
    m = y[idx] == i
    est = np.array([estimate_angle(im[0], "farthest")[0] for im in Xn[m]])
    p = 360 / k
    r = est % p
    r = np.where(r > p / 2, r - p, r)
    res[c] = {"residual_std_deg": float(r.std()), "uniform_std_deg": float(p / np.sqrt(12))}
out["moments_residual_orientation"] = res
print(res)

# --- 2) Corruptions ---
Xte, yte, ate = d["Xte"], d["yte"], d["ate"]
sub = np.arange(0, len(Xte), 2)          # 9,600 images
Xs, ys, as_ = Xte[sub], yte[sub], ate[sub]


def add_noise(X, s, rng):
    return np.clip(X + rng.normal(0, s, X.shape).astype(np.float32), 0, 1)


def occlude(X, frac, rng):
    """Place a background-coloured square patch at a random position over the object."""
    X = X.copy()
    n = X.shape[-1]
    sz = int(round(n * frac))
    for i in range(len(X)):
        bg = float(np.median(X[i, 0, 0]))
        cx, cy = rng.integers(10, n - 10, 2)
        x0, y0 = max(0, cx - sz // 2), max(0, cy - sz // 2)
        X[i, 0, y0:y0 + sz, x0:x0 + sz] = bg
    return X


CONDS = {
    "clean": lambda X, r: X,
    "noise σ=0.15": lambda X, r: add_noise(X, 0.15, r),
    "noise σ=0.30": lambda X, r: add_noise(X, 0.30, r),
    "occlusion 20%": lambda X, r: occlude(X, 0.20, r),
    "occlusion 30%": lambda X, r: occlude(X, 0.30, r),
}
MODELS = {"A_plain": (None, False), "C_aug360": (None, False), "D_norm_moments": ("moments", False),
          "E_norm_farthest": ("farthest", False), "F_multitask": (None, True)}
loaded = {}
for n, (norm, ah) in MODELS.items():
    m = SmallCNN(len(CLASSES), ah)
    m.load_state_dict(torch.load(f"results/model_{n}.pt"))
    loaded[n] = m
rob = {}
k = np.array([SYM[CLASSES[c]] for c in ys], np.float32)
for cname, fn in CONDS.items():
    Xc = fn(Xs, np.random.default_rng(123))
    rob[cname] = {}
    normed = {}
    for meth in ("moments", "farthest"):
        normed[meth], est = normalize_batch(Xc, meth)
        rob[cname][f"classical_angle_err_{meth}"] = float(np.nanmean(circ_err(est, as_, k)))
    for n, (norm, ah) in MODELS.items():
        pred, ang = predict(loaded[n], normed[norm] if norm else Xc)
        rob[cname][n] = float((pred == ys).mean())
        if ang is not None:
            est = np.where(k > 0, np.degrees(np.arctan2(ang[:, 1], ang[:, 0])) / np.maximum(k, 1), 0) % 360
            rob[cname]["F_angle_err"] = float(np.nanmean(circ_err(est, as_, k)))
    print(cname, rob[cname], flush=True)
out["robustness"] = rob
json.dump(out, open("results/robustness.json", "w"), indent=1, ensure_ascii=False)
