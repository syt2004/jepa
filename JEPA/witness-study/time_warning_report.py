"""Read the sealed cyclic-order trial, auditing both random selection and a source-aware control."""
import hashlib
import json

import numpy as np

from path_margin_report import auc, describe, weights
from time_warning import DEST, TASKS, read


def load_runs():
    all_rows = []
    for task in TASKS:
        folder = DEST / ("time-" + task)
        for name, digest in read(folder / "seal.json").items():
            assert hashlib.sha256((folder / name).read_bytes()).hexdigest() == digest
        rows = read(folder / "forecast.json")["rows"]
        logged = read(folder / "recorded-time.json")
        for r in rows:
            f = folder / f"outcome-{r['q']}.json"
            assert (folder / "seal.json").stat().st_mtime <= f.stat().st_mtime
            outcome = read(f)
            assert outcome["episode"] == r["episode"]
            observed = logged[r["q"]]
            assert observed["episode"] == r["episode"] and observed["simulator"] == r["before"][0]
            all_rows.append(dict(task=task, **r, logged=[observed["recorded"]],
                                 full=outcome["full"], half=outcome["half"]))
    assert len(all_rows) == 112
    return all_rows


def natural(rows):
    rows = [r for r in rows if r["before"][0]]
    w = weights(rows)
    total = w.sum(axis=1)
    hit = np.array([r["full"][0] > 0 for r in rows])
    fail = ~hit
    half = np.array([r["half"][0] > 0 for r in rows])
    value = half.astype(int) - hit
    output = dict(n=len(rows), failures=int(fail.sum()), rescued=int(np.sum(fail & half)),
                  lost=int(np.sum(hit & ~half)), full=describe(w @ hit / total),
                  all_half=describe(w @ half / total), random_half=describe(w @ (hit + .5 * value) / total))
    area_by_method, gain_by_method = {}, {}
    tasks = sorted({r["task"] for r in rows})
    for name in ("before", "logged", "learned", "image", "cost"):
        score = np.array([r[name][0] for r in rows])
        area, gain, risk = [], np.zeros(len(w)), np.zeros(len(w))
        for t in tasks:
            ids = np.array([i for i, r in enumerate(rows) if r["task"] == t])
            if np.unique(fail[ids]).size == 2:
                area.append(auc(fail[ids], score[ids], w[:, ids]))
            remaining = w[:, ids].sum(axis=1) / 2
            for level in np.unique(score[ids])[::-1]:
                cluster = ids[score[ids] == level]
                mass = w[:, cluster].sum(axis=1)
                take = np.minimum(remaining, mass)
                frac = np.divide(take, mass, out=np.zeros_like(take), where=mass > 0)
                gain += (frac - .5) * (w[:, cluster] @ value[cluster])
                risk += (frac - .5) * (w[:, cluster] @ fail[cluster])
                remaining -= take
            np.testing.assert_allclose(remaining, 0)
        gain_by_method[name] = gain / total
        area_by_method[name] = np.mean(area, axis=0) if len(area) == len(tasks) else None
        output[name] = dict(auc=describe(area_by_method[name]) if area_by_method[name] is not None else None,
                            allocation_gain=describe(gain / total), higher_minus_lower_failure=describe(4 * risk / total))
        if name in ("learned", "image"):
            target = np.array([r["before"][0] for r in rows])
            output[name]["time_mae"] = describe(w @ abs(score - target) / total)
    output["learned_over_image_gain"] = describe(gain_by_method["learned"] - gain_by_method["image"])
    if area_by_method["learned"] is not None:
        output["learned_over_image_auc"] = describe(area_by_method["learned"] - area_by_method["image"])
    return output


def paired(rows):
    rows = [r for r in rows if all(r["before"])]
    w = weights(rows)
    norm = w / w.sum(1, keepdims=True)
    hits = np.array([r["full"] for r in rows]) > 0
    diff = hits[:, 0].astype(int) - hits[:, 1]
    base = norm @ hits.mean(axis=1)
    out = dict(n=len(rows), discordant=int(np.abs(diff).sum()), natural_only=int((diff > 0).sum()),
               rotated_only=int((diff < 0).sum()), random=describe(base))
    for name in ("before", "learned", "image", "cost"):
        scores = np.array([r[name] for r in rows])
        choice = np.sign(scores[:, 1] - scores[:, 0])
        gain = norm @ (choice * diff / 2)
        borrow = np.zeros(len(w))
        valid = np.ones(len(w), dtype=bool)
        for i,r in enumerate(rows):
            others = [j for j,s in enumerate(rows) if s["task"] == r["task"] and s["group"] != r["group"]]
            mass = w[:, others].sum(axis=1)
            valid &= (mass > 0) | (w[:, i] == 0)
            vote = np.divide(w[:, others] @ choice[others], mass, where=mass > 0, out=np.zeros_like(mass))
            borrow += norm[:, i] * vote * diff[i] / 2
        own = gain - borrow
        own[~valid] = np.nan
        out[name] = dict(tied=int((choice == 0).sum()), decisive_correct=int((choice * diff > 0).sum()),
                         decisive_wrong=int((choice * diff < 0).sum()), success=describe(base + gain),
                         gain=describe(gain), over_borrowed=describe(own),
                         over_always_natural=describe(base + gain - norm @ hits[:, 0]))
    return out


if __name__ == "__main__":
    all_rows = load_runs()
    results = {}
    for label in ("all", "outside", *TASKS):
        rows = [r for r in all_rows if label == "all" or label == r["task"] or (label == "outside" and not r["initial"])]
        results[label] = dict(screened=len(rows), natural=natural(rows), paired=paired(rows))
    (DEST / "time-trial.json").write_text(json.dumps(results, indent=2, allow_nan=False))
