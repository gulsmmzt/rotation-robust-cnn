"""
Demo: rotates a shape from 0 to 330°, shows the predictions of the trained
models side by side and saves demo_<shape>.png.

Usage:
    python demo.py --shape star
    python demo.py --image benim_resmim.png     (your own image, rescaled to 32x32)
"""
import argparse

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from data import CLASSES, SYM, IMG, make_objects, sample_object, render
from models import SmallCNN
from orient import normalize

MODELS = [("A_plain", None, False), ("C_aug360", None, False),
          ("E_norm_farthest", "farthest", False), ("F_multitask", None, True)]


def load(name, ahead):
    m = SmallCNN(len(CLASSES), ahead)
    m.load_state_dict(torch.load(f"results/model_{name}.pt", map_location="cpu"))
    return m.eval()


def rotate_image(img, ang):
    M = cv2.getRotationMatrix2D((IMG / 2, IMG / 2), ang, 1.0)
    bg = float(np.median(img[0]))
    return cv2.warpAffine(img, M, (IMG, IMG), flags=cv2.INTER_LINEAR, borderValue=bg)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shape", default="star", choices=CLASSES)
    ap.add_argument("--image", default=None)
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)
    angles = list(range(0, 360, 30))
    if a.image:
        base = cv2.imread(a.image, cv2.IMREAD_GRAYSCALE)
        base = cv2.resize(base, (IMG, IMG), interpolation=cv2.INTER_AREA).astype(np.float32) / 255
        imgs = [rotate_image(base, ang) for ang in angles]
        title = a.image
    else:
        obj = sample_object(a.shape, rng)
        imgs = [render(obj, ang, rng) for ang in angles]
        title = a.shape
    models = [(n, norm, load(n, ah)) for n, norm, ah in MODELS]
    fig, ax = plt.subplots(1, len(angles), figsize=(len(angles) * 1.3, 3.2))
    for j, (img, ang) in enumerate(zip(imgs, angles)):
        lines = []
        for n, norm, m in models:
            x = normalize(img, norm)[0] if norm else img
            with torch.no_grad():
                out = m(torch.from_numpy(x[None, None].astype(np.float32)))
            if isinstance(out, tuple):
                logits, v = out
                c = CLASSES[logits.argmax().item()]
                k = SYM[c]
                est = (np.degrees(np.arctan2(v[0, 1].item(), v[0, 0].item())) / k) % (360 / k) if k else None
                lines.append(f"{n[0]}: {c}" + (f" {est:.0f}°" if est is not None else ""))
            else:
                lines.append(f"{n[0]}: {CLASSES[out.argmax().item()]}")
        ax[j].imshow(img, cmap="gray", vmin=0, vmax=1)
        ax[j].set_title(f"{ang}°", fontsize=9)
        ax[j].set_xlabel("\n".join(lines), fontsize=6)
        ax[j].set_xticks([]); ax[j].set_yticks([])
    fig.suptitle(f"Demo: {title}  (A=plain, C=0–360 augmentation, E=farthest-point norm., F=multi-task; F angle mod 360/k)", fontsize=9)
    fig.tight_layout()
    out = f"demo_{title if not a.image else 'image'}.png"
    fig.savefig(out, dpi=150)
    print("saved:", out)


if __name__ == "__main__":
    main()
