"""Shared paths, constants and dataset loading."""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
REPO = ROOT / "data" / "ubisoft-laforge-animation-dataset"
BVH_DIR = REPO / "output" / "BVH"
STATS_FILE = REPO / "output" / "train_stats.pkl"
CACHE = ROOT / "data" / "cache"
RESULTS = ROOT / "results"
CKPT = ROOT / "checkpoints" / "best.pt"

sys.path.insert(0, str(REPO))
from lafan1 import extract, utils, benchmarks  # noqa: E402,F401

TRAIN_ACTORS = ["subject1", "subject2", "subject3", "subject4"]
TEST_ACTORS = ["subject5"]

N_PAST = 10          # frames of past context (same as the paper/benchmark)
MAX_TRANS = 45       # longest gap we train/evaluate on
N_JOINTS = 22
ROOT_SCALE = 100.0   # data is in cm; divide by 100 so the network sees metres


def load_set(actors, window, offset, name):
    """Cut every BVH clip of the given actors into fixed-length windows.

    Uses the official LAFAN1 helper, which also centres each window on the
    origin and rotates it so the character faces +X on the last past frame.
    The result is cached to data/cache/<name>.npz because it takes a few minutes.
    Returns X (N, T, J, 3) local positions, Q (N, T, J, 4) local quaternions, parents (J,).
    """
    CACHE.mkdir(parents=True, exist_ok=True)
    f = CACHE / f"{name}.npz"
    if f.exists():
        d = np.load(f)
        return d["X"], d["Q"], d["parents"]
    X, Q, parents, _, _ = extract.get_lafan1_set(str(BVH_DIR), actors, window=window, offset=offset)
    X, Q, parents = X.astype(np.float32), Q.astype(np.float32), np.asarray(parents)
    np.savez(f, X=X, Q=Q, parents=parents)
    return X, Q, parents
