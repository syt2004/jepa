"""Aggregate fixed-method diagnostics; resample the same starts and seeds on both sides."""
import json
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parent
TASKS = ("reacher","pusht","cube","tworooms")


def load(stem):
    return json.loads((ROOT/f"{stem}.json").read_bytes())


def paired(rows,method,comparisons):
    def read(key):
        return np.array([s["regret"] for s in rows[key]])
    vals = read(method)
    rng = np.random.default_rng(757)
    ns,nt = vals.shape
    seeds = rng.integers(ns,size=(5000,ns))
    starts = rng.integers(nt,size=(5000,nt))
    result = {}
    for ref in comparisons:
        diff = vals-read(ref)
        samples = diff[seeds[:,:,None],starts[:,None,:]].mean((1,2))
        result[ref] = {"delta":float(diff.mean()),"ci":np.percentile(samples,[2.5,97.5]).tolist()}
    return result


def main():
    result = {}
    for task in TASKS:
        wall = load(f"rollout-budget-pilot-{task}")["rows"]
        fixed = load(f"terminal-correction-pilot-{task}")["rows"]
        frame = load(f"frame-pair-pilot-{task}")["rows"]
        scores = load(f"terminal-exact-variance-{task}")["scores"]
        vis = load(f"frame-pair-audit-{task}")
        result[task] = {
            "physical_wall_gap_minus":paired(wall,"gap",("full","routed","choice")),
            "physical_fixed_gap_minus":paired(fixed,"gap",("full","blend")),
            "physical_visual_pair_minus":paired(frame,"pair",("full","uniform","pooled","half_batch")),
            "exact_gradient_variance_ratio":{k:v["gap"]/v["simple_equal_cost"] for k,v in scores.items()},
            "visual_gradient_mse_pair_over_uniform":{
                k:sum(v["scores"]["pair"]["mse"] for v in rows)/
                sum(v["scores"]["uniform"]["mse"] for v in rows) for k,rows in vis.items()}
        }
    (ROOT/"terminal-decision-summary.json").write_text(json.dumps(result,indent=2,allow_nan=False))


if __name__=="__main__":
    main()
