"""Evaluate preserve/search decisions on the entire sealed cyclic-order panel."""
import json

import numpy as np

from path_margin_report import describe, weights
from time_warning import DEST, TASKS
from time_warning_report import load_runs


def panel(rows):
    before = np.array([r["before"] for r in rows]) > 0
    full = np.array([r["full"] for r in rows]) > 0
    half = np.array([r["half"] for r in rows]) > 0
    w = weights(rows)
    w /= w.sum(1, keepdims=True)
    delta = full.astype(int) - before
    prefer_high = np.sign([r["cost"][0] - r["cost"][1] for r in rows])
    random = (before.mean(1) + full.mean(1)) / 2
    # One search among two plans. Report success per executed plan, not per pair.
    contrasts = {}
    for name, values in (("initial", before), ("searched", full), ("net_value", delta)):
        gap = values[:, 0].astype(float) - values[:, 1]
        contrasts[name] = describe(w @ (prefer_high * gap))
    diff = delta[:, 0] - delta[:, 1]
    chosen = random + prefer_high * diff / 4
    source = random - diff / 4
    borrow = np.zeros(len(w))
    valid = np.ones(len(w), dtype=bool)
    for j,r in enumerate(rows):
        ix = [i for i,p in enumerate(rows) if p["task"] == r["task"] and p["group"] != r["group"]]
        mass = w[:, ix].sum(1)
        valid &= (mass > 0) | (w[:, j] == 0)
        sign = np.divide(w[:, ix] @ prefer_high[ix], mass, where=mass > 0, out=np.zeros_like(mass))
        borrow += w[:, j] * sign * diff[j] / 4
    over_random = w @ (chosen - random)
    over_borrowed = over_random - borrow
    over_borrowed[~valid] = np.nan
    conditional = {}
    for j,name in enumerate(("natural","rotated")):
        h, f = before[:, j], full[:, j]
        rescued, lost = int((~h & f).sum()), int((h & ~f).sum())
        cond_rescue = rescued / np.sum(~h) if (~h).any() else None
        harm = lost / np.sum(h) if h.any() else None
        conditional[name] = dict(plans=len(h), initial_hits=int(h.sum()), final_hits=int(f.sum()),
                                 rescued=rescued, damaged=lost, rescue_among_failures=cond_rescue,
                                 damage_among_successes=harm,
                                 break_even_prior_success=cond_rescue/(cond_rescue+harm)
                                 if cond_rescue is not None and harm is not None and cond_rescue+harm>0 else None)
    return dict(queries=len(rows), arms=conditional, high_minus_low=contrasts,
                all_preserve=describe(w @ before.mean(1)), all_search=describe(w @ full.mean(1)),
                all_half=describe(w @ half.mean(1)), equal_budget_random=describe(w @ random),
                search_higher_cost=describe(w @ chosen), search_only_rotated=describe(w @ source),
                high_over_random=describe(over_random), high_over_rotated=describe(w @ (chosen - source)),
                high_over_borrowed=describe(over_borrowed) if np.isfinite(over_borrowed[1:]).any() else None)


if __name__ == "__main__":
    rows = load_runs()
    subgroups = {"all": rows, "both_initially_successful": [r for r in rows if all(r["before"])],
                 "rotated_initially_failed": [r for r in rows if not r["before"][1]]}
    subgroups.update({t:[r for r in rows if r["task"] == t] for t in TASKS})
    out = {name:panel(subset) for name,subset in subgroups.items()}
    (DEST / "search-value.json").write_text(json.dumps(out, indent=2, allow_nan=False))
