"""Train the in-betweening transformer on LAFAN1 subjects 1-4.

Run from the project root:   python src/train.py
Ctrl+C at any time - the best checkpoint so far is already saved.
"""
import argparse
import random
import time

import numpy as np
import torch

from common import (TRAIN_ACTORS, N_PAST, MAX_TRANS, ROOT_SCALE, CKPT, load_set)
from model import InbetweenTransformer, make_input
from quat_torch import quat_fk


def gap_losses(q_pred, r_pred, X, Q, n_trans, parents):
    """L1 losses on the gap frames: local quats, root position, and global joint positions (via FK)."""
    gap = slice(N_PAST, N_PAST + n_trans)
    q_gt, x_gt = Q[:, gap], X[:, gap] / ROOT_SCALE
    loss_q = (q_pred[:, gap] - q_gt).abs().mean()
    loss_r = (r_pred[:, gap] - x_gt[:, :, 0]).abs().mean()

    lpos_pred = torch.cat([r_pred[:, gap].unsqueeze(2), x_gt[:, :, 1:]], dim=2)  # bone offsets are constant
    _, gp_pred = quat_fk(q_pred[:, gap], lpos_pred, parents)
    _, gp_gt = quat_fk(q_gt, x_gt, parents)
    loss_p = (gp_pred - gp_gt).abs().mean()
    return loss_q + loss_r + loss_p


@torch.no_grad()
def validate(model, X, Q, parents, n_trans=30, chunk=512):
    model.eval()
    tot_m, tot_b, n = 0.0, 0.0, 0
    for i in range(0, len(X), chunk):
        xb, qb = X[i:i + chunk], Q[i:i + chunk]
        q_base, r_base = make_input(xb, qb, n_trans)
        q_pred, r_pred = model(q_base, r_base)
        tot_m += gap_losses(q_pred, r_pred, xb, qb, n_trans, parents).item() * len(xb)
        tot_b += gap_losses(q_base, r_base, xb, qb, n_trans, parents).item() * len(xb)
        n += len(xb)
    model.train()
    return tot_m / n, tot_b / n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=3e-4)
    args = ap.parse_args()

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Device:", dev)
    torch.manual_seed(0); random.seed(0); np.random.seed(0)

    print("Loading training windows (first run takes a few minutes, then it's cached)...")
    X, Q, parents = load_set(TRAIN_ACTORS, window=65, offset=20, name="train")
    print(f"  {len(X)} windows of {X.shape[1]} frames")

    perm = np.random.permutation(len(X))
    n_val = len(X) // 20
    val_idx, tr_idx = perm[:n_val], perm[n_val:]
    Xt, Qt = torch.from_numpy(X).to(dev), torch.from_numpy(Q).to(dev)
    Xv, Qv = Xt[val_idx], Qt[val_idx]
    tr_idx = torch.from_numpy(tr_idx).to(dev)

    model = InbetweenTransformer().to(dev)
    print(f"  model parameters: {sum(p.numel() for p in model.parameters()) / 1e6:.1f}M")
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    steps_per_epoch = len(tr_idx) // args.batch
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs * steps_per_epoch)

    _, val_base = validate(model, Xv, Qv, parents)
    print(f"Baseline (SLERP) validation loss at 30-frame gaps: {val_base:.4f}  <- beat this\n")
    best = float("inf")
    CKPT.parent.mkdir(parents=True, exist_ok=True)

    try:
        for epoch in range(1, args.epochs + 1):
            t0, running = time.time(), 0.0
            order = tr_idx[torch.randperm(len(tr_idx), device=dev)]
            for s in range(steps_per_epoch):
                b = order[s * args.batch:(s + 1) * args.batch]
                xb, qb = Xt[b], Qt[b]
                n_trans = random.randint(5, MAX_TRANS)   # train on every gap length
                q_base, r_base = make_input(xb, qb, n_trans)
                q_pred, r_pred = model(q_base, r_base)
                loss = gap_losses(q_pred, r_pred, xb, qb, n_trans, parents)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step(); sched.step()
                running += loss.item()

            val_model, _ = validate(model, Xv, Qv, parents)
            flag = ""
            if val_model < best:
                best = val_model
                torch.save({"model": model.state_dict(), "epoch": epoch, "val": val_model}, CKPT)
                flag = "  * saved"
            print(f"epoch {epoch:3d} | train {running / steps_per_epoch:.4f} | "
                  f"val {val_model:.4f} (SLERP {val_base:.4f}) | {time.time() - t0:.0f}s{flag}")
    except KeyboardInterrupt:
        print("\nStopped early - best checkpoint is already saved.")
    print(f"\nBest validation loss {best:.4f} vs SLERP {val_base:.4f}. Checkpoint: {CKPT}")


if __name__ == "__main__":
    main()
