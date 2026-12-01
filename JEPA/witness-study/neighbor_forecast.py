"""Estimate a label-assisted planning-risk baseline using only prior episodes."""
import hashlib
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
TASKS = ("tworooms", "reacher", "pusht", "cube")


def views(folder):
    with np.load(folder / "observations.npz") as data:
        actions = (data["actions"] - data["mean"]) / data["sd"]
        n = len(actions)
        return data["eps"], [data["start"].reshape(n, -1), data["goal"].reshape(n, -1),
                             actions.reshape(n, -1)]


def squared_distance(a, b):
    a, b = a.astype(float), b.astype(float)
    return np.maximum(0, (a*a).sum(axis=1)[:, None] + (b*b).sum(axis=1) - 2*a@b.T)


def freeze(task):
    dest = ROOT / "task-units" / task
    path = dest / "neighbor-forecast.json"
    assert not path.exists() and not (dest / "cem-actions.npy").exists()
    ids, query = views(dest)
    labels, parts, previous = [], [], []
    for split in ("prospective", "timing"):
        folder = ROOT / split / task
        episodes, x = views(folder)
        outcomes = json.loads((folder / "cem-physics.json").read_text())
        assert len(outcomes) == len(episodes) and all(r["logged_success"] for r in outcomes)
        previous.extend(episodes.tolist())
        labels.extend(1-int(r["chosen_success"]) for r in outcomes)
        parts.append(x)
    assert len(set(previous)) == len(previous) and set(previous).isdisjoint(ids)
    distances = np.zeros((len(ids), len(labels)))
    for x, a, b in zip(query, *parts, strict=True):
        train = np.concatenate([a, b])
        s = squared_distance(train, train)[np.triu_indices(len(train), k=1)]
        distances += squared_distance(x, train) / np.median(s)
    neighbors = np.argsort(distances, axis=1, kind="stable")[:, :8]
    d = np.take_along_axis(distances, neighbors, axis=1)
    weights = np.exp(-d / np.maximum(d[:, -1:], 1e-12))
    score = (weights * np.asarray(labels)[neighbors]).sum(axis=1) / weights.sum(axis=1)
    content = json.dumps([dict(q=i, episode=int(e), score=float(v))
                          for i, (e, v) in enumerate(zip(ids, score, strict=True))], indent=2).encode()
    assert not (dest / "cem-actions.npy").exists()
    path.write_bytes(content)
    path.with_suffix(".sha256").write_text(hashlib.sha256(content).hexdigest())
    print(task, len(ids), len(labels))


if __name__ == "__main__":
    for name in TASKS:
        freeze(name)
