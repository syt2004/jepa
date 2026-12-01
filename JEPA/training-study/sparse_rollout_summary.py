"""Aggregate paired gradient, short-training, and action-choice results."""
import json
from pathlib import Path

import numpy as np

from target_shortening_replication import compare


HERE = Path(__file__).resolve().parent


def main():
    out = {}
    for task in ("reacher","pusht","cube","tworooms"):
        def read(tag):
            return json.loads((HERE/f"sparse-rollout-{tag}-{task}.json").read_text())
        native = read("gradients")
        pixels = read("pixels")
        grads = pixels["diagnostic"]
        rows = pixels["results"]
        reductions = {}
        for step in (0,16,32):
            samples = [r["squared_errors"] for r in grads if r["step"]==step]
            reductions[step] = 100*(1-sum(r["routed"] for r in samples)/sum(r["teacher"] for r in samples))
        error = lambda mode: sum(row["gradient"][mode][0] for row in native)
        dist = {k:np.mean([r["paired_full_deviation"] for r in v]) for k,v in rows.items()}
        result = {
            "native_gain_over_teacher":100*(1-error("routed")/error("teacher")),
            "native_gain_over_zero":100*(1-error("routed")/error("zero")),
            "max_relative_gradient_mean_error":max(v[1] for b in native for v in b["gradient"].values()),
            "scratch_gradient_gain_over_teacher_by_update":reductions,
            "scratch_individually_positive":sum(v["squared_errors"]["routed"]<v["squared_errors"]["teacher"] for v in grads),
            "distance_to_full_gain_over_teacher":100*(1-dist["routed"]/dist["teacher"]),
            "distance_to_full_gain_over_zero":100*(1-dist["routed"]/dist["zero"]),
            "physical_vs_teacher": compare({"protected":rows["routed"],"ref":rows["teacher"]},"ref"),
            "physical_vs_full": compare({"protected":rows["routed"],"ref":rows["full"]},"ref"),
        }
        out[task] = result
        print(task, result)
    (HERE/"sparse-rollout-summary.json").write_text(json.dumps(out,indent=2,allow_nan=False))


if __name__=="__main__":
    main()
