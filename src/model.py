"""The in-betweening model.

Idea: start from the SLERP/LERP baseline and let a transformer learn a
*correction* to it. The output layer is initialised to zero, so before any
training the model is exactly the baseline - it can only get better from there.
"""
import torch
import torch.nn as nn

from common import N_PAST, MAX_TRANS, N_JOINTS, ROOT_SCALE
from quat_torch import normalize, quat_slerp


def make_input(X, Q, n_trans):
    """Build the baseline-filled sequence the model starts from.

    X (B, T, J, 3) local positions in cm, Q (B, T, J, 4) local quaternions,
    with T >= N_PAST + n_trans + 1. Frames 0..N_PAST-1 are the past context,
    the next n_trans frames are the gap, and the frame after that is the target keyframe.
    Returns q_base (B, L, J, 4) and r_base (B, L, 3) with the gap filled by SLERP / LERP.
    """
    L = N_PAST + n_trans + 1
    q = Q[:, :L]
    r = X[:, :L, 0] / ROOT_SCALE
    t = torch.linspace(0.0, 1.0, n_trans + 2, device=X.device)[1:-1]

    q_int = quat_slerp(q[:, N_PAST - 1:N_PAST], q[:, L - 1:L], t.view(1, -1, 1, 1))
    r_start, r_end = r[:, N_PAST - 1:N_PAST], r[:, L - 1:L]
    r_int = r_start + t.view(1, -1, 1) * (r_end - r_start)

    q_base = torch.cat([q[:, :N_PAST], q_int, q[:, L - 1:]], dim=1)
    r_base = torch.cat([r[:, :N_PAST], r_int, r[:, L - 1:]], dim=1)
    return q_base, r_base


class InbetweenTransformer(nn.Module):
    def __init__(self, d_model=256, layers=4, heads=8, dropout=0.1):
        super().__init__()
        max_len = N_PAST + MAX_TRANS + 1
        in_dim = N_JOINTS * 4 + 3 + 1             # quats + root position + "is keyframe" flag
        self.inp = nn.Linear(in_dim, d_model)
        self.pos = nn.Embedding(max_len, d_model)        # where am I in the sequence
        self.to_target = nn.Embedding(max_len, d_model)  # how many frames until the target
        layer = nn.TransformerEncoderLayer(d_model, heads, 4 * d_model, dropout,
                                           batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.out = nn.Linear(d_model, N_JOINTS * 4 + 3)
        nn.init.zeros_(self.out.weight)           # start exactly at the baseline
        nn.init.zeros_(self.out.bias)

    def forward(self, q_base, r_base):
        B, L = q_base.shape[:2]
        dev = q_base.device
        known = torch.zeros(L, device=dev)
        known[:N_PAST] = 1.0
        known[-1] = 1.0

        feat = torch.cat([q_base.reshape(B, L, -1), r_base,
                          known.view(1, L, 1).expand(B, L, 1)], dim=-1)
        idx = torch.arange(L, device=dev)
        h = self.inp(feat) + self.pos(idx) + self.to_target(L - 1 - idx)
        h = self.encoder(h)
        delta = self.out(h)

        gap = (1.0 - known).view(1, L, 1)         # only change the missing frames
        dq = delta[..., :N_JOINTS * 4].reshape(B, L, N_JOINTS, 4) * gap.unsqueeze(-1)
        dr = delta[..., N_JOINTS * 4:] * gap
        return normalize(q_base + dq), r_base + dr
