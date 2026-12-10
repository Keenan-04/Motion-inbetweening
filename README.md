# Learned Motion In-Betweening on LAFAN1

Given a few frames of a character's motion and a target keyframe, generate the missing frames in between: the "in-betweening" step animators normally do by hand or with spline/SLERP interpolation.

This project trains a small PyTorch transformer that learns to **correct** the standard SLERP/LERP interpolation baseline, and evaluates it on the official [Ubisoft LAFAN1](https://github.com/ubisoft/ubisoft-laforge-animation-dataset) motion-capture benchmark.

**Result:** on the held-out test actor, the model reduces global joint-position error versus interpolation by **13% at 5-frame gaps, 21% at 15, 26% at 30 and 36% at 45**, and improves rotation error (L2Q) and NPSS at every gap length.

![Foot height through a 30-frame gap](results/foot_compare.png)

*The hardest test window for SLERP (largest foot error): a high leg lift inside a 30-frame (1 s) gap. SLERP produces a nearly flat line; the model recovers part of the first lift but still underestimates the large second one. See [Limitations](#limitations).*

## Results

Official LAFAN1 test set (subject 5, 2232 windows), using the benchmark's own metrics. Lower is better. Columns are gap lengths in frames (30 fps). The Zero-Velocity and Interpolation rows reproduce the official baseline numbers exactly.

**Global position error (L2P)**

| Method | 5 | 15 | 30 | 45 |
|---|---|---|---|---|
| Zero-Velocity | 1.523 | 3.694 | 6.600 | 9.329 |
| Interpolation (SLERP/LERP) | 0.373 | 1.249 | 2.316 | 3.447 |
| **Ours** | **0.325** | **0.986** | **1.726** | **2.200** |

**Global quaternion error (L2Q)**

| Method | 5 | 15 | 30 | 45 |
|---|---|---|---|---|
| Zero-Velocity | 0.56 | 1.10 | 1.51 | 1.81 |
| Interpolation | 0.22 | 0.62 | 0.98 | 1.25 |
| **Ours** | **0.21** | **0.54** | **0.87** | **1.18** |

**NPSS** (power-spectrum similarity of the motion)

| Method | 5 | 15 | 30 | 45 |
|---|---|---|---|---|
| Zero-Velocity | 0.0053 | 0.0522 | 0.2318 | 0.4918 |
| Interpolation | 0.0023 | 0.0391 | 0.2013 | 0.4493 |
| **Ours** | **0.0022** | **0.0336** | **0.1759** | **0.4134** |

The improvement grows with gap length. Over short gaps, interpolation is already close to the real motion. Over longer gaps, real motion contains steps, weight shifts and arcs that a straight SLERP path can't represent.

## Approach

- **Data.** LAFAN1 BVH mocap (22 joints, 30 fps). Training uses subjects 1–4, cut into 65-frame windows; subject 5 is held out for testing, as in the benchmark. Each window is centred and rotated so the character faces the same direction on the last context frame (official preprocessing).
- **Representation.** Local joint rotations as quaternions plus the root (hip) position. Global positions are recovered with forward kinematics.
- **Residual over the baseline.** The missing frames are first filled with SLERP (rotations) and LERP (root position). A transformer encoder (4 layers, d=256, ~3M parameters) then reads the whole sequence (10 context frames, the gap, and the target keyframe) and predicts a correction for each missing frame. The output layer is initialised to zero, so the untrained model *is* the baseline and training can only move away from it if that lowers the error.
- **Conditioning.** Each frame token gets a learned position embedding, a "frames until target" embedding, and a flag marking whether it is a known keyframe.
- **Loss.** L1 on local quaternions + L1 on root position + L1 on global joint positions computed with a differentiable PyTorch forward-kinematics pass. The global term matters because a small hip-rotation error becomes a large foot-position error.
- **Training.** One model for all gap lengths: each batch samples a random gap of 5–45 frames. AdamW, cosine learning rate schedule, 40 epochs (~40 min on an RTX 4060 laptop GPU).

## Limitations

- **Large, fast movements are still underestimated** (see the figure). The L1 objective pushes predictions toward an average motion when several futures are plausible. Adversarial losses or generative models (VAE/diffusion) address this in the literature.
- **No foot-contact handling**, so some foot sliding remains.
- **Not a replication** of Harvey et al. (2020), "Robust Motion In-betweening", which uses a recurrent architecture with additional embeddings and adversarial losses. This is a simpler residual-transformer baseline built and evaluated on the same benchmark.

## Next steps

- Foot-contact prediction plus a contact-consistency loss to reduce foot sliding
- Export results to BVH and preview them in Blender / Unreal Engine 5
- Ablations: residual vs. direct prediction, and with vs. without the FK loss

## Run it

```bash
# 1. Get the data (needs Git LFS) and run the official baselines
git clone https://github.com/ubisoft/ubisoft-laforge-animation-dataset.git data/ubisoft-laforge-animation-dataset
cd data/ubisoft-laforge-animation-dataset && python evaluate.py && cd ../..

# 2. Train and evaluate
pip install torch numpy matplotlib
python src/train.py        # saves checkpoints/best.pt
python src/evaluate.py     # writes results/results.md and results/foot_compare.png
```

| File | Purpose |
|---|---|
| `src/common.py` | Paths, constants, cached dataset windows |
| `src/quat_torch.py` | Quaternion maths, SLERP and forward kinematics in PyTorch |
| `src/model.py` | Baseline construction and the residual transformer |
| `src/train.py` | Training loop with validation against SLERP |
| `src/evaluate.py` | Official-benchmark evaluation, results table and figure |
| `notebooks/explore.ipynb` | Data exploration (skeleton, root path, foot contacts) |

## Data and licence

The LAFAN1 dataset © Ubisoft Entertainment is licensed under CC BY-NC-ND 4.0 and is **not** included in this repository. Download it from the official repo above. The evaluation code uses the dataset's own benchmark utilities.
