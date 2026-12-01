"""Audit paired task effects; resample starts, grouping PushT demos by reset pose."""
import json
from pathlib import Path
import numpy as np

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent/"witness-study"
TASKS=("cube","pusht","tworooms","reacher")

def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def main():
    result={}
    draws=[]
    rng=np.random.default_rng(712347)
    for task in TASKS:
        exp=[];diagn=[];parts=[];clusters=[];splits=[];matched=[]
        for mode,source in (("search-a","factual-support"),("search-b","prospective")):
            x=read(HERE/f"execution-expansion-{task}-{mode}.json")
            y=read(HERE/f"execution-diagnosis-{task}-{mode}.json")["archive"]
            part=read(HERE/f"execution-error-parts-{task}-{mode}.json")
            native_flags=read(HERE/f"execution-flags-{task}-{mode}.json")["rows"]
            assert len(x)==len(y)==len(part)==48
            for case,verified in zip(y,native_flags,strict=True):
                assert case["simulated_original"]==(verified["original"] is not None)
                assert case["searched_hit"]==(verified["searched"] is not None)
            with np.load(ROOT/source/task/"observations.npz") as obs:
                ids=obs["eps"]
                assert all(k["episode"]==j["episode"]==p["episode"]==idx for k,j,p,idx in zip(x,y,part,ids))
                groups=[tuple(s) for s in obs["state"][-48:]] if task=="pusht" else list(ids)
            splits.append([sum(v[k] is not None for v in x) for k in ("natural_tick","expanded_tick")])
            exp.extend(x);diagn.extend(y);parts.extend(part);clusters.extend(groups)
            matched.extend(read(HERE/f"execution-matched-menu-{task}-{mode}.json"))
        assert len(set(v["episode"] for v in exp))==96
        assert [v["episode"] for v in matched]==[v["episode"] for v in exp]
        n=np.array([v["natural_tick"] is not None for v in exp],int)
        e=np.array([v["expanded_tick"] is not None for v in exp],int)
        change=e-n
        unique=list(dict.fromkeys(clusters))
        group_id=np.array([unique.index(g) for g in clusters])
        w=rng.multinomial(len(unique),np.full(len(unique),1/len(unique)),size=12000)[:,group_id]
        def bootstrap(values):return (w@np.asarray(values))/w.sum(1)
        draws.append(bootstrap(change))
        cold=read(HERE/f"execution-50-{task}.json")
        assert len(cold)==24
        assert [v["episode"] for v in cold]==[v["episode"] for v in exp[48:72]]
        failures=[v for v in cold if v["cem_tick"] is None]
        inversions=[v for v in failures if v["witness_tick"] and v["first_cem_cost"]<v["witness_cost"]]
        # If both actions are available, which would be executed? A successful
        # demonstration rejected by the original cost is a verified avoidable failure.
        def prefer_demo(v):return v["witness_cost"]<v["first_cem_cost"]
        pure=read(HERE/f"execution-natural-only-{task}.json")
        assert len(pure)==64 and len(set(r["episode"] for r in pure))==64
        assert all(x["selected"]<=x["available"] for x in pure)
        result[task]=dict(queries=len(exp),clusters=len(unique),natural=int(n.sum()),expanded=int(e.sum()),
            losses=int((change<0).sum()),gains=int((change>0).sum()),splits=splits,
            chosen_search=sum(v["expanded_plan"]==13 for v in exp),original_retained=sum(v["natural_plan"]==0 for v in exp),
            smaller_cost_on_losses=sum(v["expanded_cost"]<v["natural_cost"] for v,k in zip(exp,change) if k<0),
            delta=float(change.mean()),ci=np.quantile(draws[-1],[.025,.975]).tolist(),
            oracle={k:sum(v["rate"][k] for v in diagn) for k in diagn[0]["rate"]},
            decomposition={k:sum(v["success"][k] for v in parts) for k in parts[0]["success"]},
            recorded_goal_hit=sum(v["simulated_original"] for v in diagn),
            first25_search_succeeded=sum(v["searched_hit"] for v in diagn),
            natural_only={k:sum(x[k] for x in pure) for k in ("available","selected","any5","viewed","view_any5")},
            matched_menu=[sum(v["ticks"][k] is not None for v in matched) for k in range(3)],
            cold=dict(n=len(cold),logged=sum(v["witness_tick"] is not None for v in cold),
                first=sum(v["cem_tick"] is not None and v["cem_tick"]<=25 for v in cold),
                final=len(cold)-len(failures),fail_preferred=len(inversions),
                fail_rescuable_by_native_choice=sum(v["witness_tick"] is not None and prefer_demo(v) for v in failures),
                failed_episodes=[v["episode"] for v in failures],misordered_episodes=[v["episode"] for v in inversions]))
    macro=np.mean(draws,axis=0)
    out=dict(tasks=result,macro=dict(delta=np.mean([r["delta"] for r in result.values()]),
        ci=np.quantile(macro,[.025,.975]).tolist()))
    (HERE/"execution-summary.json").write_text(json.dumps(out,indent=2,allow_nan=False))
    print(json.dumps(out,indent=2))


if __name__=="__main__":main()
