"""Builds the report figures and the summary table from results/results.json."""
import json
import os

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from data import CLASSES, SYM, make_objects, render
from orient import segment, estimate_angle, normalize

OUT = "figures"
os.makedirs(OUT, exist_ok=True)
R = json.load(open("results/results.json"))
ANG = np.array(R["test_angles"])
D = np.load("results/data_cache.npz")
Xte, yte, ate = D["Xte"], D["yte"], D["ate"]

NAMES = {
    "A_plain": "A: Plain CNN (upright training)",
    "B_aug45": "B: ±45° augmentation",
    "C_aug360": "C: 0–360° augmentation",
    "D_norm_moments": "D: Moment normalisation + CNN",
    "E_norm_farthest": "E: Farthest-point normalisation + CNN",
    "F_multitask": "F: Multi-task CNN (class + angle)",
}
COL = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17"]
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({
    "font.size": 10, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
    "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "lines.linewidth": 2,
})


def runs(name):
    return [v for k, v in R["runs"].items() if k.startswith(name + "/")]


def agg(name, key):
    v = np.array([r[key] for r in runs(name) if r.get(key) is not None], float)
    return v.mean(), v.std()


# ---------- Summary table ----------
rows = []
for n in NAMES:
    if not runs(n):
        continue
    acc, accs = agg(n, "acc")
    f1, f1s = agg(n, "macro_f1")
    se, _ = agg(n, "acc_seen")
    un = agg(n, "acc_unseen") if runs(n)[0]["acc_unseen"] is not None else (np.nan, np.nan)
    mn = min(np.mean([r["acc_by_angle"] for r in runs(n)], 0))
    tr, _ = agg(n, "train_seconds")
    inf, _ = agg(n, "infer_ms_per_img")
    rows.append(dict(method=n, acc=acc, acc_sd=accs, f1=f1, f1_sd=f1s, seen=se, unseen=un[0],
                     worst_angle=mn, train_s=tr, infer_ms=inf, n=len(runs(n))))
json.dump(rows, open("results/summary.json", "w"), indent=1)
with open("results/summary.md", "w") as f:
    f.write("| Method | Accuracy (mean ± sd) | Macro-F1 | Seen angles | Unseen angles | Worst angle | Training (s) | Inference (ms/image) |\n")
    f.write("|---|---|---|---|---|---|---|---|\n")
    for r in rows:
        un = "—" if np.isnan(r["unseen"]) else f"{r['unseen']:.3f}"
        f.write(f"| {NAMES[r['method']]} | {r['acc']:.3f} ± {r['acc_sd']:.3f} | {r['f1']:.3f} | {r['seen']:.3f} | "
                f"{un} | {r['worst_angle']:.3f} | {r['train_s']:.0f} | {r['infer_ms']:.3f} |\n")
print(open("results/summary.md").read())

# ---------- Figure 1: sample images ----------
objs = make_objects(1, seed=7)
rng = np.random.default_rng(0)
angs = [0, 20, 45, 90, 135, 200]
fig, ax = plt.subplots(len(CLASSES), len(angs), figsize=(6, 8))
for i, o in enumerate(objs):
    for j, a in enumerate(angs):
        ax[i, j].imshow(render(o, a, rng), cmap="gray", vmin=0, vmax=1)
        ax[i, j].set_xticks([]); ax[i, j].set_yticks([]); ax[i, j].grid(False)
        if i == 0:
            ax[i, j].set_title(f"{a}°", fontsize=9)
        if j == 0:
            ax[i, j].set_ylabel(f"{CLASSES[i]}\n(k={SYM[CLASSES[i]] or '∞'})", fontsize=8)
fig.tight_layout()
fig.savefig(f"{OUT}/fig1_samples.png", dpi=160)
plt.close(fig)

# ---------- Figure 2: accuracy vs angle ----------
fig, ax = plt.subplots(figsize=(9, 4.8))
ax.axvspan(-7.5, 7.5, color="#f1f1f1", zorder=0)
ax.axvspan(352.5, 367.5, color="#f1f1f1", zorder=0)
for c, n in zip(COL, NAMES):
    if not runs(n):
        continue
    A = np.array([r["acc_by_angle"] for r in runs(n)])
    m, s = A.mean(0), A.std(0)
    x = np.append(ANG, 360)
    m, s = np.append(m, m[0]), np.append(s, s[0])
    ax.fill_between(x, m - s, m + s, color=c, alpha=0.15, lw=0)
    ax.plot(x, m, color=c, label=NAMES[n], marker="o", ms=4)
ax.axvline(45, color=INK2, lw=1, ls=":"); ax.axvline(315, color=INK2, lw=1, ls=":")
ax.text(47, 0.33, "±45° limit", color=INK2, fontsize=8)
ax.set_xticks(range(0, 361, 45)); ax.set_xlim(-5, 365); ax.set_ylim(0, 1.02)
ax.set_xlabel("Test angle (degrees)"); ax.set_ylabel("Accuracy")
ax.set_title("Accuracy vs test angle (mean of 3 seeds, shade = ±1 sd; C, D, E and F overlap at 1.0)", color=INK, fontsize=11)
ax.legend(fontsize=8, loc="lower left", ncol=2, frameon=False)
fig.tight_layout()
fig.savefig(f"{OUT}/fig2_accuracy_vs_angle.png", dpi=160)
plt.close(fig)

# ---------- Figure 3: class x angle heat map (plain CNN) ----------
pred = np.load("results/pred_A_plain.npy")
H = np.array([[(pred[(yte == i) & (ate == a)] == i).mean() for a in ANG] for i in range(len(CLASSES))])
fig, ax = plt.subplots(figsize=(9, 3.6))
im = ax.imshow(H, cmap="Blues", vmin=0, vmax=1, aspect="auto")
ax.set_yticks(range(len(CLASSES)), [f"{c} (k={SYM[c] or '∞'})" for c in CLASSES], fontsize=8)
ax.set_xticks(range(len(ANG)), ANG, fontsize=7); ax.grid(False)
ax.set_xlabel("Test angle (degrees)")
ax.set_title("A (plain CNN): accuracy by class and angle — the pattern repeats with period 360/k", fontsize=10)
fig.colorbar(im, ax=ax, fraction=0.025)
fig.tight_layout()
fig.savefig(f"{OUT}/fig3_plain_cnn_heatmap.png", dpi=160)
plt.close(fig)

# ---------- Figure 4: normalisation intermediate outputs ----------
objs = make_objects(1, seed=11)
rng = np.random.default_rng(5)
fig, ax = plt.subplots(len(CLASSES), 4, figsize=(5.2, 9.5))
for i, o in enumerate(objs):
    img = render(o, 67, rng)
    mask, c = segment(img)
    a_f, (cx, cy) = estimate_angle(img, "farthest")
    vis = cv2.cvtColor((img * 255).astype(np.uint8), cv2.COLOR_GRAY2RGB)
    vis = cv2.resize(vis, (128, 128), interpolation=cv2.INTER_NEAREST)
    if c is not None:
        cv2.drawContours(vis, [c * 4], -1, (0, 184, 148), 1)
        t = np.deg2rad(a_f + 90)
        cv2.arrowedLine(vis, (int(cx * 4), int(cy * 4)),
                        (int(cx * 4 + 50 * np.cos(t)), int(cy * 4 - 50 * np.sin(t))), (244, 114, 48), 2, tipLength=0.2)
    panels = [img, vis, normalize(img, "moments")[0], normalize(img, "farthest")[0]]
    for j, p in enumerate(panels):
        ax[i, j].imshow(p, cmap="gray", vmin=0, vmax=1)
        ax[i, j].set_xticks([]); ax[i, j].set_yticks([]); ax[i, j].grid(False)
    ax[i, 0].set_ylabel(CLASSES[i], fontsize=8)
for j, t in enumerate(["Input (67°)", "Contour + direction", "Moment\nnormalised", "Farthest-point\nnormalised"]):
    ax[0, j].set_title(t, fontsize=8)
fig.tight_layout()
fig.savefig(f"{OUT}/fig4_normalisation_steps.png", dpi=160)
plt.close(fig)

# ---------- Figure 5: angle estimation error ----------
cls_k = [c for c in CLASSES if SYM[c] > 0]
series = [("Moments (classical)", R["classical_angle"]["moments"]["per_class_err"], COL[3]),
          ("Farthest point (classical)", R["classical_angle"]["farthest"]["per_class_err"], COL[4])]
mt = runs("F_multitask")
if mt:
    series.append(("Multi-task CNN", {c: np.mean([r["per_class_err"][c] for r in mt]) for c in cls_k}, COL[5]))
fig, ax = plt.subplots(figsize=(9, 3.8))
w = 0.8 / len(series)
x = np.arange(len(cls_k))
for i, (lab, d, c) in enumerate(series):
    ax.bar(x + (i - (len(series) - 1) / 2) * w, [d[k] for k in cls_k], w * 0.92, color=c, label=lab)
rand = [90 / SYM[c] for c in cls_k]           # expected error of a random guess: (360/k)/4
ax.scatter(x, rand, marker="_", s=400, color=INK, label="Random-guess expectation", zorder=5)
ax.set_xticks(x, [f"{c}\n(mod {360 // SYM[c]}°)" for c in cls_k], fontsize=8)
ax.set_ylabel("Mean angle error (degrees)")
ax.set_title("Angle estimation error (symmetry-aware)", fontsize=11)
ax.legend(fontsize=8, frameon=False)
fig.tight_layout()
fig.savefig(f"{OUT}/fig5_angle_error.png", dpi=160)
plt.close(fig)

# ---------- Figure 6: failure examples ----------
def fail_grid(name, title, fname, n=16):
    p = np.load(f"results/pred_{name}.npy")
    wrong = np.where(p != yte)[0]
    rng = np.random.default_rng(0)
    pick = rng.choice(wrong, min(n, len(wrong)), replace=False) if len(wrong) else []
    nrow = 2 if len(pick) > 8 else 1
    ncol = 8 if len(pick) > 8 else max(len(pick), 1)
    fig, ax = plt.subplots(nrow, ncol, figsize=(1.25 * ncol + 0.5, 2.0 * nrow + 0.6), squeeze=False)
    for a in ax.ravel():
        a.axis("off")
    for a, i in zip(ax.ravel(), pick):
        a.imshow(Xte[i, 0], cmap="gray", vmin=0, vmax=1)
        a.set_title(f"{CLASSES[yte[i]]}→{CLASSES[p[i]]}\n{int(ate[i])}°", fontsize=7)
    fig.suptitle(title, fontsize=10)
    fig.tight_layout()
    fig.savefig(f"{OUT}/{fname}", dpi=160)
    plt.close(fig)

fail_grid("A_plain", "A (plain CNN) failure examples: true → predicted, angle", "fig6_failures_plain_cnn.png")
if os.path.exists("results/pred_C_aug360.npy"):
    fail_grid("C_aug360", "C (0–360° augmentation) remaining errors: true → predicted, angle", "fig7_failures_aug360.png")

# ---------- Figure 9: robustness under corruptions ----------
if os.path.exists("results/robustness.json"):
    rb = json.load(open("results/robustness.json"))["robustness"]
    conds = list(rb)
    mods = ["A_plain", "C_aug360", "D_norm_moments", "E_norm_farthest", "F_multitask"]
    cols = [COL[0], COL[2], COL[3], COL[4], COL[5]]
    fig, ax = plt.subplots(figsize=(9, 4.7))
    w = 0.8 / len(mods)
    x = np.arange(len(conds))
    for i, (m, c) in enumerate(zip(mods, cols)):
        ax.bar(x + (i - 2) * w, [rb[k][m] for k in conds], w * 0.92, color=c, label=NAMES[m].split(" (")[0])
    ax.set_xticks(x, conds, fontsize=9); ax.set_ylim(0, 1.05)
    ax.set_ylabel("Accuracy (all angles)")
    ax.set_title("Accuracy under extra noise and occlusion (seed-0 models, 9,600 test images)", fontsize=10)
    ax.legend(fontsize=8, frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.1))
    fig.tight_layout()
    fig.savefig(f"{OUT}/fig9_robustness.png", dpi=160)
    plt.close(fig)

# ---------- Figure 8: confusion matrix (A, all angles) ----------
from sklearn.metrics import confusion_matrix
cm = confusion_matrix(yte, pred, normalize="true")
fig, ax = plt.subplots(figsize=(5, 4.3))
ax.imshow(cm, cmap="Blues", vmin=0, vmax=1); ax.grid(False)
for i in range(len(CLASSES)):
    for j in range(len(CLASSES)):
        if cm[i, j] >= 0.05:
            ax.text(j, i, f"{cm[i, j]:.2f}", ha="center", va="center", fontsize=7,
                    color="white" if cm[i, j] > 0.5 else INK)
ax.set_xticks(range(len(CLASSES)), CLASSES, rotation=45, fontsize=8)
ax.set_yticks(range(len(CLASSES)), CLASSES, fontsize=8)
ax.set_xlabel("Predicted"); ax.set_ylabel("True")
ax.set_title("A (plain CNN) confusion matrix, all angles", fontsize=10)
fig.tight_layout()
fig.savefig(f"{OUT}/fig8_confusion_plain_cnn.png", dpi=160)
plt.close(fig)
print("figures done")
