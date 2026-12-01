"""Matched intervention and training effects with seed/start uncertainty."""
import json
from pathlib import Path

import numpy as np

from prefix_comparisons_summary import stats
from spatial_current_summary import paired


HERE=Path(__file__).resolve().parent


def ratio(a,b):
    a,b=np.asarray(a),np.asarray(b)
    rng=np.random.default_rng(2697)
    ns,n=a.shape
    si=rng.integers(ns,size=(5000,ns,1))
    ix=rng.integers(n,size=(5000,1,n))
    values=100*a[si,ix].sum((1,2))/b[si,ix].sum((1,2)).clip(1e-24)
    return [float(100*a.sum()/b.sum()),*np.quantile(values,[.025,.975]).tolist()]


def run(task):
    read=lambda tag:json.loads((HERE/f"action-witness-{tag}-{task}.json").read_bytes())
    first,second=read("primary"),read("independent")
    out={}
    assert set(first["ids"]).isdisjoint(second["ids"])
    for stage,data in (("deployed",first),("replicated",second)):
        raw=data["choice_rows"]
        rows={m:[r] for m,r in raw.items()}
        score=stats(rows,"own",["original","wrong","opposite","toward","oracle"])
        score["signed"]=stats(rows,"logged_scale",["original","own","unsigned_scale","exchanged_scale","held_scale"])
        score["physical_headroom"]=stats(rows,"physical_ceiling",["original"])["delta"]["original"]
        original=np.array(raw["original"]["latent_margin_mse"])
        score["latent_margin_reductions"]={m:ratio([original-r["latent_margin_mse"]],[original])
                                            for m,r in raw.items() if "latent_margin_mse" in r}
        out[stage]=dict(physical=score,projection_r2=data["proxy_r2_pct"],held_energy=data["own_gain_over"])
    head,px,confirm=read("head"),read("pixels"),read("confirm")
    assert px["train"]==confirm["train"] and set(px["seeds"]).isdisjoint(confirm["seeds"])
    assert set(px["held"]).isdisjoint(confirm["held"]) and set(px["train"]).isdisjoint(px["held"]+confirm["held"])
    for name,data in (("head",head),("scratch",px),("scratch_confirm",confirm)):
        assert set(data["train"]).isdisjoint(data["held"])
        out[name]=stats(data["rows"],"own",["ordinary","prefix","wrong","length"])
        rows={k:[{"score":v} for v in vs] for k,vs in data["rows"].items()}
        out[name]["regret"]=paired(rows,"own","ordinary","score","regret")
    out["maturity"]={step:{key:ratio([seed[step][key] for seed in confirm["stages"]],
                                      [seed[step]["target"] for seed in confirm["stages"]])
                           for key in ("own","wrong")}
                     for step in ("0","12","24","48")}
    offsets=json.loads((HERE/f"goal-independent-offsets-{task}.json").read_bytes())
    for phase,rows in offsets.items():
        assert rows["translation_feasible"]==[True]*len(rows["ids"])
        np.testing.assert_array_equal(rows["lower"],rows["reconstructed_correct"])
        out["offsets_"+phase]={}
        for key in ("lower","upper","cross_physical","cross_latent"):
            base,den=("cross_base","cross_count") if key.startswith("cross_") else ("base","count")
            out["offsets_"+phase][key]=ratio([np.array(rows[key])-rows[base]],[rows[den]])
    ext=json.loads((HERE/f"action-offset-external-{task}.json").read_bytes())
    assert ext["ids"]==second["ids"]
    out["external_offset_gain"]={m:ratio([np.array(v)-ext["ext_original"]],[ext["external_count"]])
                                  for m,v in ext.items() if m.startswith("ext_")}
    return out


if __name__=="__main__":
    result={t:run(t) for t in ("reacher","pusht","cube","tworooms")}
    (HERE/"action-witness-summary.json").write_text(json.dumps(result,indent=2,allow_nan=False))
