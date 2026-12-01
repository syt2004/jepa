"""Report endpoint-independent training effects, bootstrap by complete episode within each panel."""
from update_report import HERE, TASKS, load, get_rows, improvement, label
import numpy as np
import json


def report():
    out = {}
    for task, name in TASKS.items():
        data = load(f"reflection-{task}.json")
        assert not set(data["ids"]).intersection(data["train"])
        assert len(data["train"]) == 80 and len(data["ids"]) == 80
        arms = get_rows(data["results"])
        cut = data["prior_panel"]
        arms["native"] = np.array(data["original"])[None, :, :]
        stats = {}
        for key, sel in (("panel48", slice(0,cut)), ("reserved32",slice(cut,None))):
            scores = {k:v[:, :, sel].mean(1) for k,v in arms.items()}
            stats[key] = {k:improvement(scores["reflect"], scores[k]) for k in ("mse","two_step","sham","native")}
            stats[key]["h5_vs_mse"] = improvement(arms["reflect"][:,-1,sel],arms["mse"][:,-1,sel])
            print(key, name, " | ".join(label(stats[key][k]) for k in ("mse","two_step","sham","native")))
        rows = data["results"]["reflect"]
        stats["gates"] = float(np.mean([r["stats"]["activation"] for r in rows]))
        stats["movement"] = float(np.mean([r["stats"]["movement"] for r in rows]))
        stats["length_max"] = max(r["stats"]["length_error"] for r in rows)
        stats["first_max"] = max(r["stats"]["first_error"] for r in rows)
        assert np.isfinite([stats["length_max"], stats["first_max"]]).all()
        stats["time_median_s"] = {k:float(np.median([r["seconds"] for r in v])) for k,v in data["results"].items()}
        print("mechanism", name, stats["gates"], stats["movement"], stats["time_median_s"])
        out[task] = stats
    (HERE/"reflection-summary.json").write_text(json.dumps(out, indent=2, allow_nan=False))
    return out


if __name__ == "__main__":
    report()
