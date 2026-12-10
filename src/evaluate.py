"""Evaluate the trained model on the official LAFAN1 test set (subject 5).

Run from the project root:   python src/evaluate.py
Reproduces the official Zero-Velocity and Interpolation numbers (they should match
results/baselines.txt exactly) and adds a row for the model, using the same metrics.
Writes results/results.md and results/foot_compare.png.
"""
import pickle as pkl

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from common import (TEST_ACTORS, N_PAST, N_JOINTS, ROOT_SCALE, STATS_FILE, RESULTS, CKPT,
                    load_set, utils, benchmarks)
from model import InbetweenTransformer, make_input

N_FUTURE = 10
LENGTHS = [5, 15, 30, 45]


def to_global(local_q, roots, offsets, parents, x_mean, x_std):
    """Local quats + root positions -> global quats and normalised global positions (benchmark format)."""
    B, T = local_q.shape[:2]
    lpos = np.concatenate([roots, np.tile(offsets, [B, T, 1, 1])], axis=2)
    gq, gp = utils.quat_fk(local_q, lpos, parents)
    gp = gp.reshape((B, T, N_JOINTS * 3)).transpose([0, 2, 1])
    return gq, (gp - x_mean) / x_std


def metrics(gq, gp, gt_q, gt_p):
    l2q = np.mean(np.sqrt(np.sum((gq - gt_q) ** 2.0, axis=(2, 3))))
    l2p = np.mean(np.sqrt(np.sum((gp - gt_p) ** 2.0, axis=1)))
    npss = benchmarks.fast_npss(benchmarks.flatjoints(gt_q), benchmarks.flatjoints(gq))
    return l2q, l2p, npss


@torch.no_grad()
def run_model(model, X, Q, n_trans, dev, chunk=512):
    qs, rs = [], []
    for i in range(0, len(X), chunk):
        xb = torch.from_numpy(np.ascontiguousarray(X[i:i + chunk], dtype=np.float32)).to(dev)
        qb = torch.from_numpy(np.ascontiguousarray(Q[i:i + chunk], dtype=np.float32)).to(dev)
        q_base, r_base = make_input(xb, qb, n_trans)
        q, r = model(q_base, r_base)
        gap = slice(N_PAST, N_PAST + n_trans)
        qs.append(q[:, gap].cpu().numpy())
        rs.append((r[:, gap] * ROOT_SCALE).cpu().numpy())
    return np.concatenate(qs), np.concatenate(rs)[:, :, None, :]


def main():
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    X, Q, parents = load_set(TEST_ACTORS, window=65, offset=40, name="test")
    print(f"Test windows: {len(X)}")
    with open(STATS_FILE, "rb") as f:
        stats = pkl.load(f)
    x_mean, x_std, offsets = stats["x_mean"], stats["x_std"], stats["offsets"]

    model = InbetweenTransformer().to(dev)
    ckpt = torch.load(CKPT, map_location=dev)
    model.load_state_dict(ckpt["model"])
    model.eval()
    print(f"Loaded checkpoint from epoch {ckpt['epoch']}")

    X = X.astype(np.float64)
    Qm = Q.astype(np.float64).copy()   # the official benchmark mutates this array in place; we mirror it
    res = {k: {} for k in ["Zero-V", "Interp.", "Ours"]}
    plot_data = None

    for n_trans in LENGTHS:
        print(f"  gap = {n_trans} frames...")
        win = n_trans + N_PAST + N_FUTURE
        cx, cq = X[:, :win], Qm[:, :win]
        B = len(cx)
        gap = slice(N_PAST, -N_FUTURE)

        gt_q, gt_p = to_global(cq[:, gap], cx[:, gap, 0:1], offsets, parents, x_mean, x_std)
        model_in_q = cq.copy()

        zq = np.repeat(cq[:, N_PAST - 1:N_PAST], n_trans, axis=1)
        zr = np.repeat(cx[:, N_PAST - 1:N_PAST, 0:1], n_trans, axis=1)
        res["Zero-V"][n_trans] = metrics(*to_global(zq, zr, offsets, parents, x_mean, x_std), gt_q, gt_p)

        ir, iq = utils.interpolate_local(cx[:, :, 0:1], cq, N_PAST, N_FUTURE)
        iq, ir = iq[:, 1:-1], ir[:, 1:-1]
        res["Interp."][n_trans] = metrics(*to_global(iq, ir, offsets, parents, x_mean, x_std), gt_q, gt_p)

        mq, mr = run_model(model, cx, model_in_q, n_trans, dev)
        res["Ours"][n_trans] = metrics(*to_global(mq, mr, offsets, parents, x_mean, x_std), gt_q, gt_p)

        if n_trans == 30:
            plot_data = (cx, cq, iq, ir, mq, mr)

    # ---- results table ----
    names = ["Global quaternion error (L2Q)", "Global position error (L2P)", "NPSS"]
    fmts = ["{:.2f}", "{:.3f}", "{:.4f}"]
    lines = ["# Results on the LAFAN1 test set (subject 5)", "",
             "Lower is better. Columns are gap lengths in frames (30 fps).", ""]
    for m, (name, fmt) in enumerate(zip(names, fmts)):
        lines += [f"## {name}", "", "| Method | " + " | ".join(str(n) for n in LENGTHS) + " |",
                  "|---|" + "---|" * len(LENGTHS)]
        for method in ["Zero-V", "Interp.", "Ours"]:
            vals = " | ".join(fmt.format(res[method][n][m]) for n in LENGTHS)
            lines.append(f"| {method} | {vals} |")
        lines.append("")
    pct = [(1 - res["Ours"][n][1] / res["Interp."][n][1]) * 100 for n in LENGTHS]
    lines.append("Position error vs. interpolation: " +
                 ", ".join(f"{p:+.1f}% at {n}" for p, n in zip([-x for x in pct], LENGTHS)))
    text = "\n".join(lines)
    print("\n" + text)
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "results.md").write_text(text, encoding="utf-8")

    # ---- figure: foot height through a 30-frame gap on the window where SLERP does worst ----
    cx, cq, iq, ir, mq, mr = plot_data
    n_trans, B = 30, len(cx)
    gap = slice(N_PAST, N_PAST + n_trans)
    lpos_gt = np.concatenate([cx[:, :, 0:1], np.tile(offsets, [B, cx.shape[1], 1, 1])], axis=2)
    _, gp_gt = utils.quat_fk(cq, lpos_gt, parents)
    _, gp_i = utils.quat_fk(iq, np.concatenate([ir, np.tile(offsets, [B, n_trans, 1, 1])], 2), parents)
    _, gp_m = utils.quat_fk(mq, np.concatenate([mr, np.tile(offsets, [B, n_trans, 1, 1])], 2), parents)
    foot = 3  # LeftFoot (same joint as your notebook plot)
    err = np.abs(gp_i[:, :, foot, 1] - gp_gt[:, gap, foot, 1]).mean(axis=1)
    k = int(np.argmax(err))
    frames = np.arange(N_PAST + n_trans + 1)
    plt.figure(figsize=(8, 4))
    plt.plot(frames, gp_gt[k, :N_PAST + n_trans + 1, foot, 1], "k-", lw=2, label="Ground truth (mocap)")
    plt.plot(frames[gap], gp_i[k, :, foot, 1], "r--", label="SLERP baseline")
    plt.plot(frames[gap], gp_m[k, :, foot, 1], "b-", label="Our model")
    plt.axvspan(N_PAST - 0.5, N_PAST + n_trans - 0.5, color="grey", alpha=0.15, label="Missing frames")
    plt.xlabel("Frame"); plt.ylabel("Foot height (cm)")
    plt.title("Filling a 30-frame gap: foot height")
    plt.legend(); plt.tight_layout()
    plt.savefig(RESULTS / "foot_compare.png", dpi=150)
    print(f"\nSaved {RESULTS / 'results.md'} and {RESULTS / 'foot_compare.png'}")


if __name__ == "__main__":
    main()
