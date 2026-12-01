"""Summarize three paired head-training experiments. Effects are ratios of mean episode losses."""
import json
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
TASKS = {"reacher": "Reacher", "pusht": "PushT", "cube": "OGBench-Cube", "tworooms": "TwoRoom"}
SEEDS = [117, 941, 2027]


def load(name):
    return json.loads((HERE / name).read_bytes())


def get_rows(arms):
    for seq in arms.values():
        assert [r["seed"] for r in seq] == SEEDS
    arr = {arm: np.array([r["mse"] for r in seq]) for arm, seq in arms.items()}
    assert all(np.isfinite(mat).all() for mat in arr.values())
    return arr


def improvement(after, before):
    # Inputs are seed x episode, or episode. Use identical bootstrap multiplicities on each arm.
    x = after.mean(0) if after.ndim == 2 else after
    y = before.mean(0) if before.ndim == 2 else before
    n = len(y)
    assert x.shape == y.shape and x.ndim == 1 and n > 0
    counts = np.random.default_rng(29017).multinomial(n, np.full(n, 1/n), size=5000)
    ratios = 100 * (1 - (counts @ x) / (counts @ y))
    return [float(100*(1 - x.mean()/y.mean())), *np.quantile(ratios, [.025, .975]).tolist()]


def label(nums):
    mid, low, high = nums
    return f"{mid:+.1f}% [{low:+.1f}, {high:+.1f}]"


def report():
    pilots, budgets, matches, effects, times = [], [], [], [], []
    all_stats = {}
    for task, name in TASKS.items():
        pilot = load(f"method-pilot-{task}.json")
        p = {k: v.mean(1) for k, v in get_rows(pilot["results"]).items()}
        budget = load(f"budget-{task}.json")
        b = {k: v.mean(1) for k, v in get_rows(budget).items()}
        mdata = load(f"matched-{task}.json")
        m = get_rows(mdata["arms"])
        for arm in (p, b, m):
            assert len({v.shape for v in arm.values()}) == 1
        assert not set(pilot["ids"]).intersection(mdata["ids"])
        all_stats[task] = {}
        def comparisons(key, mats, arm, controls):
            stats = {c: improvement(mats[arm], mats[c]) for c in controls}
            all_stats[task][key] = stats
            return " | ".join(label(v) for v in stats.values())
        pilots.append(f"| {name} | " + comparisons("single_probe", p, "vjp", ["mse", "two_step", "random"]) + " |")
        budgets.append(f"| {name} | " + comparisons("wall_budget", b, "trust", ["mse", "two_step", "trust_scalar", "trust_rotated"]) + " |")
        all_stats[task]["wall_vs_native"] = improvement(b["trust"], np.array(pilot["original"]).mean(0))
        all_stats[task]["cached_loss_vs_mse"] = improvement(b["metric"], b["mse"])
        m["native"] = np.asarray(mdata["native"])[None, :]
        matches.append(f"| {name} ({len(mdata['ids'])}) | " + comparisons("replication", m, "trust", ["native", "mse", "two_step", "scalar", "rotated"]) + " |")
        checks = mdata["update_checks"]
        assert len(checks) == 12
        drift = {k: np.array([r["values"][k]["read"] for r in checks]) for k in ("trust", "scalar", "rotated")}
        effects.append(f"| {name} | " + comparisons("read_drift", drift, "trust", ["scalar", "rotated"]) + " |")
        times.append(f"| {name} | " + " | ".join(f"{int(np.median([r['steps'] for r in budget[k]]))}" for k in ("mse","two_step","trust","trust_scalar","trust_rotated"))
                     + f" | {np.median([r['setup'] for r in budget['trust']])*1000:.0f} ms |")
        all_stats[task]["seed_vs_norm_matched_scalar"] = (100*(1-m["trust"].mean(1)/m["scalar"].mean(1))).tolist()
        all_stats[task]["replication_absolute_mse"] = {k: float(v.mean()) for k,v in m.items()}
    return all_stats, [pilots, budgets, matches, effects, times]


if __name__ == "__main__":
    stats, tables = report()
    (HERE/"update-summary.json").write_text(json.dumps(stats, indent=2, allow_nan=False))
    for rows in tables:
        print("\n".join(rows) + "\n")
