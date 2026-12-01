"""Exploratory within-environment partial rank correlation on existing replays."""
import json
from pathlib import Path

import numpy as np


def midranks(values):
    _, indices, counts = np.unique(values, return_inverse=True, return_counts=True)
    return (np.cumsum(counts) - (counts - 1) / 2)[indices]


def audit(folder):
    with np.load(folder / "observations.npz") as data:
        plans, goals = data["pred"], data["goal"]
    replay = json.loads((folder / "original-replay.json").read_text())
    assert [row["q"] for row in replay] == list(range(len(plans)))
    residual = plans[:, 0] - goals
    total = np.sum(residual**2, axis=1)
    _, _, basis = np.linalg.svd(plans[:, 1:16] - plans[:, :1], full_matrices=False)
    projected = np.einsum("bkd,bd->bk", basis[:, :8], residual)
    fraction = np.sum(projected**2, axis=1) / total
    # Candidates in this replay use different action donors from the 15 above.
    damage = np.array([row["chosen"] - row["logged"] for row in replay])
    control = np.column_stack((np.ones(len(total)), midranks(total)))
    targets = np.column_stack((midranks(fraction), midranks(damage)))
    adjusted = targets - control @ np.linalg.lstsq(control, targets, rcond=None)[0]
    return dict(n=len(plans), positive=int((damage > 1e-8).sum()),
                negative=int((damage < -1e-8).sum()),
                partial_rho=float(np.corrcoef(adjusted.T)[0, 1]))


if __name__ == "__main__":
    root = Path(__file__).resolve().parent
    print(json.dumps({name: audit(root / name) for name in
                      ("tworooms", "reacher", "pusht", "cube")}, indent=2))
