"""Summarize ranking changes, signed prefix gradients, and held-out physical choices."""
import numpy as np
from alias_start import OUT, dump, hash_file, load
from path_margin_report import describe, weights

TASKS=("tworooms","reacher","pusht","cube")


def measured():
    summaries={}
    for task in TASKS:
        rows=load(OUT/f"{task}-suffix.json")
        eligible=[r for r in rows if r["different"]]
        failed=[r for r in rows if not r["search_hit"]]
        example=next((r for r in failed if r["cross"]),None)
        summaries[task]=dict(n=len(rows),eligible=len(eligible),spread=sum(r["spread"] for r in rows),
            negative=sum(r["prefix_min_cos"] is not None and r["prefix_min_cos"]<0 for r in eligible),
            median_worst_cos=float(np.median([r["prefix_min_cos"] for r in eligible])),
            failed=len(failed),failed_chance=sum(r["cross"] for r in failed),
            failed_single=sum(r["cross_single"] for r in failed),
            any_cross=sum(r["cross"] for r in rows),example=example)
    dump(OUT/"suffix-archive-summary.json",summaries)


def analyze(rows):
    w=weights(rows)
    wn=w/w.sum(1,keepdims=True)
    summary={}
    for outcome in ("first","local"):
        h=np.array([r[outcome] for r in rows])>0
        d=h[:,0].astype(int)-h[:,1]
        info=dict(discordant=int(abs(d).sum()),success=int(h.sum()),runs=h.size)
        for key in ("scores","costs"):
            v=np.sign([r[key][0]-r[key][1] for r in rows])*(1 if key=="scores" else -1)
            gain=wn@(v*d/2)
            borrowed=np.zeros(len(w))
            valid=np.ones(len(w),bool)
            for i,r in enumerate(rows):
                ix=[j for j,s in enumerate(rows) if s["task"]==r["task"] and s["group"]!=r["group"]]
                mass=w[:,ix].sum(1)
                valid &= (mass>0)|(w[:,i]==0)
                vote=np.divide(w[:,ix]@v[ix],mass,where=mass>0,out=np.zeros_like(mass))
                borrowed+=wn[:,i]*vote*d[i]/2
            contrast=gain-borrowed
            contrast[~valid]=np.nan
            info[key]=dict(correct=float(np.sum((abs(d)+v*d)/2)),gain=describe(gain),
                           own_over_borrowed=describe(contrast))
        summary[outcome]=info
    return summary


def prospective():
    all_rows=[]
    for task in TASKS:
        d=OUT/("suffix-"+task)
        assert all(hash_file(d/k)==v for k,v in load(d/"seal.json").items())
        for r in load(d/"forecast.json"):
            item=load(d/f'search-{r["index"]}.json')
            assert item["episode"]==r["episode"] and item["actual"]==[r["k"]]*2
            all_rows.append(dict(**r,task=task,local=item["local"],first=item["first"]))
    dump(OUT/"suffix-summary.json",{t:analyze([r for r in all_rows if r["task"]==t or t=="all"])
                                  for t in (*TASKS,"all")})


def controls():
    output={}
    for task in TASKS:
        native=load(OUT/f"{task}-native.json")
        model=load(OUT/f"{task}-minimum.json")
        failed=[r for r in native if not r["search_hit"]]
        sparse=failed
        if task=="cube" and "checkpoints" not in failed[0]["scores"]:
            sparse=load(OUT/"cube-native-failed.json")
            assert [r["q"] for r in failed]==[r["q"] for r in sparse]
        sim={k:float(np.mean([r["scores"][k]["rank"] for r in (sparse if k=="checkpoints" else failed)]))
             for k in ("terminal","checkpoints","minimum")}
        sim["terminal_cross"]=sum(r["scores"]["terminal"]["cross"] for r in failed)
        learned={k:float(np.mean([r["metrics"][k]["rank"] for r in model if r["failed"]]))
                 for k in ("terminal","minimum")}
        elite=load(OUT/("suffix-"+task)/"elite-prefix.json")
        first_round=dict(n=len(elite),overlap_mean=float(np.mean([r["common"] for r in elite])),
            different_prefixes=sum(r["prefix_rms"]>1e-6 for r in elite),
            mean_prefix_discordant=sum((r["mean_prefix"][0]>0)!=(r["mean_prefix"][1]>0) for r in elite),
            same_tail_discordant=sum((r["same_tail"][0]>0)!=(r["same_tail"][1]>0) for r in elite),
            elite_hit_count_different=sum(r["elite_prefix_hits"][0]!=r["elite_prefix_hits"][1] for r in elite))
        output[task]=dict(failed=len(failed),physical=sim,learned=learned,first_round=first_round)
    dump(OUT/"native-and-elites.json",output)


if __name__=="__main__":
    import sys
    {"archived":measured,"new":prospective,"controls":controls}[sys.argv[1]]()
