"""Keep the sampling unit at a physical start and resample matched training seeds."""
import json
from pathlib import Path

import numpy as np

from spatial_current_summary import paired


here = Path(__file__).resolve().parent


def stats(records,mode,refs):
    wrapped = {k:[{"score":v} for v in vs] for k,vs in records.items()}
    rate = {k:100*sum(sum(v["correct"]) for v in vs)/sum(sum(v["count"]) for v in vs)
            for k,vs in records.items()}
    return dict(accuracy=rate, delta={ref:paired(wrapped,mode,ref,"score","correct") for ref in refs})


def summary(task):
    read = lambda name: json.loads((here/f"{name}-{task}.json").read_bytes())
    base = read("prefix-comparisons")
    first = read("prefix-comparisons-pixels")
    turn = read("prefix-comparisons-turn")
    confirm = read("prefix-comparisons-confirm")
    extension = read("prefix-geometry-extension")
    grad = read("prefix-gradient")
    assert all(first[k]==turn[k] for k in ("train","held","seeds","steps"))
    assert first["train"]==confirm["train"] and set(first["seeds"]).isdisjoint(confirm["seeds"])
    assert set(first["held"]).isdisjoint(confirm["held"])
    assert set(first["train"]).isdisjoint(first["held"]+confirm["held"])
    assert set(base["train"]).isdisjoint(base["held"])
    assert base["held"]==extension["ids"]
    merged = {**first["rows"],**turn["rows"]}
    o = base["oracle"]
    cold = merged["equivalent"]
    return dict(oracle=stats({k:[v] for k,v in o["rows"].items()},"equivalent",["native","toward"]),
                head=stats(base["rows"],"equivalent",["ordinary","exact","translate"]),
                initial=stats(merged,"turn",["ordinary","equivalent","turn_wrong","exact"]),
                confirm=stats(confirm["rows"],"turn",["ordinary","equivalent","turn_wrong","cosine"]),
                zero_frequency=float(np.mean([v["zero_scale_fraction"] for v in cold])),
                original_gradient={k:sum(grad[k])/sum(grad["total"]) for k in ("normal","radial","tangent")},
                extension=dict(latent_flip=sum(extension["transferred"]["change"])/sum(extension["transferred"]["count"]),
                               latent_flip_positive=sum(extension["transferred"]["positive_change"])/sum(extension["transferred"]["positive_count"]),
                               max_defect_error=extension["formula_max_error"]),
                committed_fits=dict(native=len(base["train"]),raw=len(first["train"]),native_test=len(base["held"]),
                                    raw_test=len(first["held"]),new_test=len(confirm["held"])))


if __name__=="__main__":
    out={t:summary(t) for t in ("reacher","pusht","cube","tworooms")}
    (here/"prefix-comparisons-summary.json").write_text(json.dumps(out,indent=2,allow_nan=False))
