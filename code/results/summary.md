| Method | Accuracy (mean ± sd) | Macro-F1 | Seen angles | Unseen angles | Worst angle | Training (s) | Inference (ms/image) |
|---|---|---|---|---|---|---|---|
| A: Plain CNN (upright training) | 0.492 ± 0.004 | 0.482 | 0.999 | 0.470 | 0.133 | 111 | 0.551 |
| B: ±45° augmentation | 0.931 ± 0.004 | 0.926 | 0.997 | 0.904 | 0.753 | 106 | 0.518 |
| C: 0–360° augmentation | 0.999 ± 0.001 | 0.999 | 0.999 | — | 0.998 | 100 | 0.515 |
| D: Moment normalisation + CNN | 0.999 ± 0.000 | 0.999 | 0.999 | 1.000 | 0.999 | 105 | 0.688 |
| E: Farthest-point normalisation + CNN | 1.000 ± 0.000 | 1.000 | 1.000 | 1.000 | 0.999 | 115 | 0.724 |
| F: Multi-task CNN (class + angle) | 0.999 ± 0.000 | 0.999 | 0.999 | — | 0.998 | 117 | 0.606 |
