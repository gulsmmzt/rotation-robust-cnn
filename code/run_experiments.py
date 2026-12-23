"""
Project 11 - Rotation robustness and orientation-aware CNNs
Runs all experiments and writes the results to results/results.json.

Usage:  python run_experiments.py --seeds 0 1 2 --epochs 10
"""
import argparse
import json
import os
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import f1_score, confusion_matrix

from data import CLASSES, SYM, make_objects, build_split, build_test_grid
from models import SmallCNN
from orient import normalize_batch

TEST_ANGLES = list(range(0, 360, 15))
RD = "results"   # results folder (change with --results-dir)

# Method name -> (training angle distribution, normalisation, angle head)
METHODS = {
    "A_plain":        ("upright", None, False),
    "B_aug45":        ("pm45", None, False),
    "C_aug360":       ("full", None, False),
    "D_norm_moments": ("upright", "moments", False),
    "E_norm_farthest": ("upright", "farthest", False),
    "F_multitask":    ("full", None, True),
}
ANGLE_FNS = {
    "upright": lambda r: r.uniform(-5, 5),     # "upright" with a small jitter
    "pm45":    lambda r: r.uniform(-45, 45),
    "full":    lambda r: r.uniform(0, 360),
}
SEEN = {  # test angles counted as "seen" for each training regime
    "upright": lambda a: (a % 360 <= 5) | (a % 360 >= 355),
    "pm45":    lambda a: (a % 360 <= 45) | (a % 360 >= 315),
    "full":    lambda a: np.ones_like(a, bool),
}


def angle_target(y, ang):
    """(cos kθ, sin kθ) target and mask (0 for the circle)."""
    k = np.array([SYM[CLASSES[c]] for c in y], np.float32)
    t = np.deg2rad(ang) * k
    tgt = np.stack([np.cos(t), np.sin(t)], 1).astype(np.float32)
    return tgt, (k > 0).astype(np.float32), k


def circ_err(pred, true, k):
    """Symmetry-aware angular error (degrees). NaN where k=0."""
    out = np.full(len(pred), np.nan, np.float32)
    m = k > 0
    p = 360.0 / k[m]
    out[m] = np.abs((pred[m] - true[m] + p / 2) % p - p / 2)
    return out


def get_data(cache=None):
    cache = cache or f"{RD}/data_cache.npz"
    if os.path.exists(cache):
        d = np.load(cache)
        return {k: d[k] for k in d.files}
    # Object-level split: fully independent objects from different seeds
    tr_obj = make_objects(500, seed=100)
    va_obj = make_objects(100, seed=200)
    te_obj = make_objects(100, seed=300)
    d = {}
    for reg, fn in ANGLE_FNS.items():
        d[f"Xtr_{reg}"], d[f"ytr_{reg}"], d[f"atr_{reg}"] = build_split(tr_obj, fn, 2, seed=1)
        d[f"Xva_{reg}"], d[f"yva_{reg}"], d[f"ava_{reg}"] = build_split(va_obj, fn, 1, seed=2)
    d["Xte"], d["yte"], d["ate"] = build_test_grid(te_obj, TEST_ANGLES, seed=3)
    os.makedirs(os.path.dirname(cache), exist_ok=True)
    np.savez_compressed(cache, **d)
    return d


def train_one(Xtr, ytr, atr, Xva, yva, angle_head, seed, epochs, bs=128, lr=2e-3):
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = SmallCNN(len(CLASSES), angle_head)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    steps = epochs * int(np.ceil(len(Xtr) / bs))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=steps)
    Xt, yt = torch.from_numpy(Xtr), torch.from_numpy(ytr).long()
    tgt, msk, _ = angle_target(ytr, atr)
    tgt, msk = torch.from_numpy(tgt), torch.from_numpy(msk)
    best, best_state, hist = -1, None, []
    g = torch.Generator().manual_seed(seed)
    t0 = time.time()
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(len(Xt), generator=g)
        tot = 0.0
        for i in range(0, len(perm), bs):
            idx = perm[i:i + bs]
            out = model(Xt[idx])
            if angle_head:
                logits, ang = out
                ang = F.normalize(ang, dim=1)
                la = (((ang - tgt[idx]) ** 2).sum(1) * msk[idx]).sum() / msk[idx].sum().clamp(min=1)
                loss = F.cross_entropy(logits, yt[idx]) + 0.5 * la
            else:
                loss = F.cross_entropy(out, yt[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            tot += loss.item() * len(idx)
        va_acc = (predict(model, Xva)[0] == yva).mean()       # model selection uses ONLY the validation set
        hist.append({"epoch": ep + 1, "train_loss": tot / len(Xt), "val_acc": float(va_acc)})
        if va_acc > best:
            best = va_acc
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    return model, hist, time.time() - t0


@torch.no_grad()
def predict(model, X, bs=1024):
    model.eval()
    preds, angs = [], []
    for i in range(0, len(X), bs):
        out = model(torch.from_numpy(X[i:i + bs]))
        if isinstance(out, tuple):
            logits, a = out
            angs.append(a.numpy())
        else:
            logits = out
        preds.append(logits.argmax(1).numpy())
    return np.concatenate(preds), (np.concatenate(angs) if angs else None)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--methods", nargs="+", default=list(METHODS))
    ap.add_argument("--results-dir", default="results")
    args = ap.parse_args()
    global RD
    RD = args.results_dir
    torch.set_num_threads(os.cpu_count())
    os.makedirs(RD, exist_ok=True)

    d = get_data()
    Xte, yte, ate = d["Xte"], d["yte"], d["ate"]
    print("test:", Xte.shape)

    # Normalised copies (computed once) + classical angle-estimation error
    norm_cache = {}
    classical = {}
    for meth in ("moments", "farthest"):
        t = time.time()
        Xn, est = normalize_batch(Xte, meth)
        norm_ms = (time.time() - t) / len(Xte) * 1000
        Xtrn, _ = normalize_batch(d["Xtr_upright"], meth)
        Xvan, _ = normalize_batch(d["Xva_upright"], meth)
        norm_cache[meth] = (Xtrn, Xvan, Xn, norm_ms)
        k = np.array([SYM[CLASSES[c]] for c in yte], np.float32)
        err = circ_err(est, ate, k)
        classical[meth] = {
            "mean_angle_err_deg": float(np.nanmean(err)),
            "median_angle_err_deg": float(np.nanmedian(err)),
            "per_class_err": {c: float(np.nanmean(err[yte == i])) for i, c in enumerate(CLASSES) if SYM[c] > 0},
            "norm_ms_per_img": norm_ms,
        }
        np.save(f"{RD}/test_norm_{meth}.npy", Xn[:: len(Xte) // 2000])
        print(meth, classical[meth]["mean_angle_err_deg"])

    res_path = f"{RD}/results.json"
    results = json.load(open(res_path)) if os.path.exists(res_path) else {"runs": {}}
    results["classical_angle"] = classical
    results["test_angles"] = TEST_ANGLES
    results["classes"] = CLASSES

    for name in args.methods:
        regime, norm, ahead = METHODS[name]
        for seed in args.seeds:
            key = f"{name}/seed{seed}"
            Xtr, ytr, atr = d[f"Xtr_{regime}"], d[f"ytr_{regime}"], d[f"atr_{regime}"]
            Xva, yva = d[f"Xva_{regime}"], d[f"yva_{regime}"]
            Xt = Xte
            extra_ms = 0.0
            if norm:
                Xtr, Xva, Xt, extra_ms = norm_cache[norm]
            model, hist, train_s = train_one(Xtr, ytr, atr, Xva, yva, ahead, seed, args.epochs)
            t = time.time()
            pred, ang = predict(model, Xt)
            inf_ms = (time.time() - t) / len(Xt) * 1000 + extra_ms
            correct = pred == yte
            r = {
                "acc": float(correct.mean()),
                "macro_f1": float(f1_score(yte, pred, average="macro")),
                "acc_by_angle": [float(correct[ate == a].mean()) for a in TEST_ANGLES],
                "acc_seen": float(correct[SEEN[regime](ate)].mean()),
                "acc_unseen": float(correct[~SEEN[regime](ate)].mean()) if (~SEEN[regime](ate)).any() else None,
                "acc_by_class": [float(correct[yte == i].mean()) for i in range(len(CLASSES))],
                "confusion": confusion_matrix(yte, pred).tolist(),
                "train_seconds": train_s,
                "infer_ms_per_img": inf_ms,
                "history": hist,
            }
            if ang is not None:
                k = np.array([SYM[CLASSES[c]] for c in yte], np.float32)
                with np.errstate(divide="ignore", invalid="ignore"):
                    est = np.where(k > 0, np.degrees(np.arctan2(ang[:, 1], ang[:, 0])) / np.maximum(k, 1), 0) % 360
                err = circ_err(est, ate, k)
                r["mean_angle_err_deg"] = float(np.nanmean(err))
                r["median_angle_err_deg"] = float(np.nanmedian(err))
                r["per_class_err"] = {c: float(np.nanmean(err[yte == i])) for i, c in enumerate(CLASSES) if SYM[c] > 0}
            if seed == args.seeds[0]:
                np.save(f"{RD}/pred_{name}.npy", pred)
                torch.save(model.state_dict(), f"{RD}/model_{name}.pt")
            results["runs"][key] = r
            json.dump(results, open(res_path, "w"), indent=1)
            print(f"{key:28s} acc={r['acc']:.3f} seen={r['acc_seen']:.3f} "
                  f"unseen={r['acc_unseen']} train={train_s:.0f}s inf={inf_ms:.3f}ms", flush=True)


if __name__ == "__main__":
    main()
