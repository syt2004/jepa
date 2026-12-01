"""Compare endpoint task success for the two decisions on all four hidden branches."""
import csv
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent


def comparison(success, frame):
    n = len(frame)
    before = np.asarray([int(row["point"]) for row in frame])
    after = np.asarray([int(row["optimal"]) for row in frame])
    first = success[np.arange(n), before].astype(float)
    second = success[np.arange(n), after].astype(float)
    changes = (second - first).mean(axis=1)
    return dict(queries=n, branches=first.shape[1],
                point_endpoint_hits=int(first.sum()), optimal_endpoint_hits=int(second.sum()),
                changed_queries_up=int((changes > 0).sum()), changed_queries_down=int((changes < 0).sum()),
                difference=float(changes.mean()))


if __name__ == "__main__":
    with (ROOT / "queries.csv").open(encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    result = {}
    for task in ("pusht", "reacher"):
        cases = [r for r in rows if r["task"] == task and r["condition"] == "alias"]
        assert list(range(len(cases))) == [int(r["query"]) for r in cases]
        if task == "pusht":
            success = np.load(ROOT / task / "endpoints.npz")["success"]
        else:
            data = np.load(ROOT / task / "states.npz")
            distance = abs(data["state"][:,:,1:,:2] - data["goal_state"][:, None, None, :2])
            success = (distance < .05).all(axis=-1)
        assert success.shape == (len(cases),8,4)
        result[task] = comparison(success, cases)
    (ROOT / "physical_check.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
