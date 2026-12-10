"""PyTorch versions of the quaternion helpers in lafan1/utils.py.

Quaternions are (w, x, y, z). These mirror the numpy code exactly so training
uses the same maths as the official benchmark.
"""
import torch


def normalize(q, eps=1e-8):
    return q / (q.norm(dim=-1, keepdim=True) + eps)


def quat_mul(x, y):
    x0, x1, x2, x3 = x.unbind(-1)
    y0, y1, y2, y3 = y.unbind(-1)
    return torch.stack([
        y0 * x0 - y1 * x1 - y2 * x2 - y3 * x3,
        y0 * x1 + y1 * x0 - y2 * x3 + y3 * x2,
        y0 * x2 + y1 * x3 + y2 * x0 - y3 * x1,
        y0 * x3 - y1 * x2 + y2 * x1 + y3 * x0], dim=-1)


def quat_mul_vec(q, v):
    """Rotate vectors v by quaternions q."""
    qv = q[..., 1:]
    t = 2.0 * torch.linalg.cross(qv, v, dim=-1)
    return v + q[..., :1] * t + torch.linalg.cross(qv, t, dim=-1)


def quat_fk(lrot, lpos, parents):
    """Forward kinematics: local rotations/positions -> global rotations/positions.

    lrot (..., J, 4), lpos (..., J, 3). Walks down the skeleton: each joint's
    global transform = its parent's global transform applied to its local one.
    """
    gp, gr = [lpos[..., :1, :]], [lrot[..., :1, :]]
    for i in range(1, len(parents)):
        p = int(parents[i])
        gp.append(quat_mul_vec(gr[p], lpos[..., i:i + 1, :]) + gp[p])
        gr.append(quat_mul(gr[p], lrot[..., i:i + 1, :]))
    return torch.cat(gr, dim=-2), torch.cat(gp, dim=-2)


def quat_slerp(q0, q1, t):
    """Spherical linear interpolation between q0 and q1 at fractions t (broadcastable)."""
    dot = (q0 * q1).sum(-1, keepdim=True)
    q1 = torch.where(dot < 0, -q1, q1)          # take the short way round
    dot = dot.abs().clamp(max=1.0)
    omega = torch.acos(dot)
    so = torch.sin(omega).clamp_min(1e-6)
    linear = (1.0 - dot) < 0.01                 # nearly identical -> plain lerp
    w0 = torch.where(linear, 1.0 - t, torch.sin((1.0 - t) * omega) / so)
    w1 = torch.where(linear, t, torch.sin(t * omega) / so)
    return normalize(w0 * q0 + w1 * q1)
