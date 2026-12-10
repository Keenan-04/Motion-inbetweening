# Results on the LAFAN1 test set (subject 5)

Lower is better. Columns are gap lengths in frames (30 fps).

## Global quaternion error (L2Q)

| Method | 5 | 15 | 30 | 45 |
|---|---|---|---|---|
| Zero-V | 0.56 | 1.10 | 1.51 | 1.81 |
| Interp. | 0.22 | 0.62 | 0.98 | 1.25 |
| Ours | 0.21 | 0.54 | 0.87 | 1.18 |

## Global position error (L2P)

| Method | 5 | 15 | 30 | 45 |
|---|---|---|---|---|
| Zero-V | 1.523 | 3.694 | 6.600 | 9.329 |
| Interp. | 0.373 | 1.249 | 2.316 | 3.447 |
| Ours | 0.325 | 0.986 | 1.726 | 2.200 |

## NPSS

| Method | 5 | 15 | 30 | 45 |
|---|---|---|---|---|
| Zero-V | 0.0053 | 0.0522 | 0.2318 | 0.4918 |
| Interp. | 0.0023 | 0.0391 | 0.2013 | 0.4493 |
| Ours | 0.0022 | 0.0336 | 0.1759 | 0.4134 |

Position error vs. interpolation: -12.9% at 5, -21.0% at 15, -25.5% at 30, -36.2% at 45