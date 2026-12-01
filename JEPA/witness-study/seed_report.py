"""Summarize paired replanning with three search seeds on the same physical queries."""
import hashlib
import json
from itertools import combinations
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parent / "factual-support"
TASKS = ("tworooms", "reacher", "pusht", "cube")
ARMS = ("original", "reversed")
PAIRS = list(combinations(range(3), 2))


def read(path):
    return json.loads(path.read_bytes())


def load_task(task):
    base = ROOT / task
    scores = (base / "scores.json").read_bytes()
    assert hashlib.sha256(scores).hexdigest() == (base / "frozen-sha256.txt").read_text()
    goals = json.loads(scores)
    tables = [read(base / "pair-results.json")]
    tables.extend(read(base / f"pair-seed-{seed}.json") for seed in (181964, 742191))
    rows = []
    for observations in zip(*tables, strict=True):
        a, b = (observations[0][arm] for arm in ARMS)
        q, ep = a["q"], a["episode"]
        assert all((r[arm]["q"], r[arm]["episode"]) == (q, ep) for r in observations for arm in ARMS)
        for schedule, seed in zip(observations[1:], (181964, 742191)):
            assert all(schedule[arm]["seed"] == seed + q for arm in ARMS)
        assert goals[q]["episode"] == ep and goals[q]["q"] == q
        failed = np.array([[int(not r[arm]["success"]) for arm in ARMS] for r in observations])
        error = np.array([[np.log1p(r[arm]["error"]) for arm in ARMS] for r in observations])
        d = failed[:, 1] - failed[:, 0]
        e = error[:, 1] - error[:, 0]
        cross = np.array([d[i] * d[j] for i, j in PAIRS])
        direction = np.sign(b["score"] - a["score"])
        past = np.sign(d[0] + d[1])
        rows.append(dict(group=ep//101 if task=="pusht" else ep, goal=goals[q]["decoded_motion"],
                         failed=failed, d=d, cross=cross, dis=np.mean(d**2), u=cross.mean(),
                         fresh=cross[1:].mean(), secondary=np.mean([e[i]*e[j] for i,j in PAIRS]),
                         eligible=abs(d[2]), pred=(1+direction*d[2])/2 if d[2] else 0,
                         hist=(1+past*d[2])/2 if d[2] else 0, voted=bool(d[2] and past)))
    return rows


def auc(scores, labels):
    pos, neg = scores[labels == 1], scores[labels == 0]
    if not len(pos) or not len(neg):
        return None
    diff = pos[:, None] - neg
    return float(np.mean((1 + np.sign(diff)) / 2))


def summarize(rows):
    d = np.stack([r["d"] for r in rows])
    f = np.stack([r["failed"] for r in rows])
    x = np.stack([r["cross"] for r in rows])
    third = int(np.count_nonzero(d[:, 2]))
    switches = np.stack([np.count_nonzero(f[:,i]!=f[:,j], axis=0) for i,j in PAIRS])
    return dict(n=len(rows), discordant=np.count_nonzero(d,axis=0).tolist(), failed=f.sum(axis=0).tolist(),
                same=(x==1).sum(axis=0).tolist(), opposite=(x==-1).sum(axis=0).tolist(),
                same_arm_changed=switches.tolist(),
                changed_original_1_to_2=int(np.sum(f[:,0,0]!=f[:,1,0])),
                distinct_disagreements=int(np.any(d!=0,axis=1).sum()),
                third=third, correct=sum(float(r["pred"]) for r in rows),
                historical_correct=sum(float(r["hist"]) for r in rows),
                historically_informative=sum(int(r["voted"]) for r in rows),
                **{k:float(np.mean([r[k] for r in rows])) for k in ("dis","u","fresh","secondary")})


def intervals(cohort):
    rng = np.random.default_rng(884515)
    keys = ("dis","u","fresh","secondary","eligible","pred","hist")
    totals = np.zeros((10000, 1 + len(keys)))
    for rows in cohort.values():
        groups = {}
        for r in rows:
            groups.setdefault(r["group"], []).append([1, *[r[k] for k in keys]])
        groups = np.array([np.sum(g, axis=0) for g in groups.values()])
        indices = rng.integers(len(groups), size=(len(totals), len(groups)))
        totals += groups[indices].sum(axis=1)
    ci = {}
    for col, k in enumerate(keys, 1):
        denominator = totals[:, 5] if k in ("pred","hist") else totals[:, 0]
        keep = denominator > 0
        if keep.any():
            ci[k] = np.quantile(totals[keep, col] / denominator[keep], [.025,.975]).tolist()
    return ci


def variance_parts(failures, weights):
    """One row of query weights per bootstrap sample, already stratified by environment."""
    weights = weights / weights.sum(axis=1, keepdims=True)
    midpoint = failures.mean(axis=-1)
    mean = weights @ midpoint
    delta = failures[:, :, 1] - failures[:, :, 0]
    goal = np.mean([weights @ (midpoint[:,i]*midpoint[:,j]) - mean[:,i]*mean[:,j]
                    for i, j in PAIRS], axis=0)
    plan = np.mean([weights @ (delta[:,i]*delta[:,j]) for i, j in PAIRS], axis=0) / 4
    return np.column_stack((goal, plan, goal-plan))


def matched_variance(cohort):
    # Exploratory. Stratify before estimating variances to exclude different base rates by task.
    rng = np.random.default_rng(34599)
    boot = np.zeros((10000, 3))
    per_task = {}
    for task, rows in cohort.items():
        failed = np.stack([r["failed"] for r in rows])
        per_task[task] = variance_parts(failed, np.ones((1,len(rows))))[0].tolist()
        group = np.array([r["group"] for r in rows])
        labels, membership = np.unique(group, return_inverse=True)
        counts = rng.multinomial(len(labels), np.full(len(labels), 1/len(labels)), size=len(boot))
        boot += variance_parts(failed, counts[:, membership]) / len(cohort)
    return dict(per_task=per_task, macro=np.mean(list(per_task.values()), axis=0).tolist(),
                ci=np.quantile(boot,[.025,.975],axis=0).tolist())


def main():
    cohort = {task: load_task(task) for task in TASKS}
    tasks = {task: summarize(rows) for task, rows in cohort.items()}
    # The goal-only AUC is descriptive and computed separately by task, never across environments.
    for task, rows in cohort.items():
        goals = np.array([r["goal"] for r in rows])
        failures = np.stack([r["failed"] for r in rows])
        tasks[task]["third_goal_auc"] = [auc(goals, failures[:, 2, arm]) for arm in range(2)]
    result = dict(tasks=tasks, pooled=summarize(sum(cohort.values(), [])), intervals=intervals(cohort),
                  exploratory_variances=matched_variance(cohort))
    (ROOT / "seed-confirmation.json").write_text(json.dumps(result, indent=2, allow_nan=False))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
