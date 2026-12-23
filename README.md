# Rotation Robustness and Orientation-Aware CNNs

![Python](https://img.shields.io/badge/Python-3-blue) ![PyTorch](https://img.shields.io/badge/PyTorch-CNN-orange) ![OpenCV](https://img.shields.io/badge/OpenCV-image%20processing-green)

FEE311 Image Processing · Group FEE311-G06 · Gülsüm Özata (23040102075)

Can a CNN trained only on upright examples recognise rotated objects? Six methods are compared:

| Code | Method |
|---|---|
| A | Plain CNN (trained on ±5° only) – baseline |
| B | ±45° rotation augmentation |
| C | 0–360° rotation augmentation |
| D | Classical moment (principal-axis) normalisation + CNN |
| E | Classical "farthest contour point" normalisation + CNN |
| F | Multi-task CNN: class + angle (cos kθ, sin kθ) |


## Results

![Accuracy vs. rotation angle](figures/fig2_accuracy_vs_angle.png)

| Method | Accuracy (mean ± sd) | Macro-F1 | Seen angles | Unseen angles | Worst angle | Training (s) | Inference (ms/image) |
|---|---|---|---|---|---|---|---|
| A: Plain CNN (upright training) | 0.492 ± 0.004 | 0.482 | 0.999 | 0.470 | 0.133 | 111 | 0.551 |
| B: ±45° augmentation | 0.931 ± 0.004 | 0.926 | 0.997 | 0.904 | 0.753 | 106 | 0.518 |
| C: 0–360° augmentation | 0.999 ± 0.001 | 0.999 | 0.999 | — | 0.998 | 100 | 0.515 |
| D: Moment normalisation + CNN | 0.999 ± 0.000 | 0.999 | 0.999 | 1.000 | 0.999 | 105 | 0.688 |
| E: Farthest-point normalisation + CNN | 1.000 ± 0.000 | 1.000 | 1.000 | 1.000 | 0.999 | 115 | 0.724 |
| F: Multi-task CNN (class + angle) | 0.999 ± 0.000 | 0.999 | 0.999 | — | 0.998 | 117 | 0.606 |

**Key finding:** a CNN trained only on upright images drops to ~49% accuracy on rotated objects. Full-range rotation augmentation, classical orientation normalisation and a multi-task angle head all restore accuracy to ~99.9%.

![Normalisation steps](figures/fig4_normalisation_steps.png)

## Package contents

| Folder | Contents |
|---|---|
| `Project11_Report_Gulsum_Ozata.docx` | Project report |
| `code/` | Source code |
| `figures/` | All figures used in the report |
| `code/results/` | Numerical results (JSON), summary table and trained models (seed 0) |

Run the commands below from the `code/` folder. The demo uses the trained models in `code/results/`.

## Files

| File | Contents |
|---|---|
| `data.py` | Synthetic shape generation, object-level train/validation/test split |
| `orient.py` | Classical orientation estimation and normalisation (Otsu + contour + moments / farthest point) |
| `models.py` | CNN (with optional angle head) |
| `run_experiments.py` | All experiments → `results/results.json` |
| `robustness.py` | Moment-normalisation check + noise / occlusion tests → `results/robustness.json` |
| `make_figures.py` | Figures → `figures/`, summary table → `results/summary.md` |
| `demo.py` | Demo that rotates a shape and shows each model's prediction |

## How to run

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r ../requirements.txt
python demo.py --shape star                          # uses the trained models, a few seconds
python run_experiments.py --seeds 0 1 2 --epochs 10  # full experiments, ~10–35 min on a CPU
python robustness.py
python make_figures.py
```

All randomness is fixed by seeds: object seeds 100/200/300 and rendering seeds 1/2/3 for
the data, 0/1/2 for training. `results/data_cache.npz` is created on the first run and is
regenerated identically if deleted.
