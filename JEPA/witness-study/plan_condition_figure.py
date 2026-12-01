"""Reproduce one reversal and draw the two native joint-error traces."""
from pathlib import Path
import json
import sys

import numpy as np

ROOT=Path(__file__).resolve().parent
OUT=ROOT/"plan-condition"


def collect(batch="mean-edit"):
    from first_hit import reset,trace
    from physics import environment
    from center_contrast import cases
    from gradient_conflict import first
    import hashlib
    fresh=batch=="new"
    source=OUT if fresh else ROOT/batch
    result=OUT/"equivalent-results.json" if fresh else OUT/"reacher"/batch/"equivalent-results.json"
    case=json.loads(result.read_bytes())["example"]
    env,push=environment("reacher")
    folder,pack,rows,nominal=cases("reacher",source)
    q=case["q"]
    index=next(i for i,r in enumerate(rows) if r["q"]==q and r["episode"]==case["episode"])
    actions=[np.load(folder/arm/f"seed-{case['seed']-q}-actions.npy")[index] for arm in ("a","b")]
    logs=[]
    required=[]
    failures=[]
    for v,expect in zip(case["worlds"],case["first"],strict=True):
        data={**pack,"qvel":pack["qvel"].copy()}
        data["qvel"][2*q]=v["v"]
        initial=[trace("reacher",env,push,data,q,a) for a in nominal[index]]
        assert all(s["first"] and s["terminal"] for s in initial)
        for a in nominal[index]:
            _,goal=reset("reacher",env,push,data,q,False)
            for move in a:
                env.step(move)
            required.append(float(np.abs(env.info["qpos"]-goal).max()))
        paths=[]
        for a,t in zip(actions,expect,strict=True):
            start,goal=reset("reacher",env,push,data,q,True)
            assert hashlib.sha256(env.render().tobytes()).hexdigest()==case["hash"]
            err=[float(np.abs(start-goal).max()/.05)]
            done=False
            for move in a:
                _,_,done,trunc,_=env.step(move)
                assert not trunc
                err.append(float(np.abs(env.info["qpos"]-goal).max()/.05))
                if done:
                    break
            assert (len(err)-1 if done else 0)==t
            paths.append(err)
        limits=[]
        for a,t in zip(actions,expect,strict=True):
            lo,hi=0.,1.
            env.env.task.qpos_threshold=hi
            assert first("reacher",env,push,data,q,a)>0
            for _ in range(17):
                mid=(lo+hi)/2
                env.env.task.qpos_threshold=mid
                if first("reacher",env,push,data,q,a):
                    hi=mid
                else:
                    lo=mid
            limits.append([lo,hi])
            (required if t else failures).append(hi if t else lo)
            env.env.task.qpos_threshold=.05
        logs.append(dict(v=v["v"],initial=initial,error=paths,first=expect,threshold_brackets=limits))
    robust=[max(required),min(failures)]
    assert robust[0]<.05<robust[1]
    dest=OUT/("new-figure-data.json" if fresh else "figure-data.json")
    dest.write_text(json.dumps(dict(case=case,worlds=logs,robust=robust),allow_nan=False))


def draw(batch="mean-edit"):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FixedLocator,StrMethodFormatter
    fresh=batch=="new"
    result=json.loads((OUT/("new-figure-data.json" if fresh else "figure-data.json")).read_bytes())
    fig,axes=plt.subplots(1,2,figsize=(8.5,3.6),sharey=True,layout="constrained")
    colors=("#0068a0","#b34317")
    for col,(ax,world) in enumerate(zip(axes,result["worlds"])):
        ax.axhspan(.01,1,color="#e5efe6",zorder=0)
        ax.axhline(1,c="#587663",ls=":",lw=1.2)
        for i,(y,hit) in enumerate(zip(world["error"],world["first"])):
            ax.plot(range(len(y)),y,color=colors[i],lw=2,ls=("-","--")[i],label=f"Plan {'AB'[i]}")
            ax.plot(len(y)-1,y[-1],marker="o" if hit else "x",color=colors[i],ms=6)
        ax.set_yscale("log")
        ymin=min(.3,.75*min(min(y) for w in result["worlds"] for y in w["error"]))
        ymax=max(30.,1.4*max(max(y) for w in result["worlds"] for y in w["error"]))
        ax.set_ylim(ymin,ymax); ax.set_xlim(0,26)
        ax.set_xlabel("Executed steps")
        ax.set_title(("Recorded initial velocity","Alternative initial velocity")[col],loc="left",fontsize=12)
        ax.text(.04,.08,"Only plan "+("A","B")[col]+" reaches the goal",transform=ax.transAxes,fontsize=9)
        ax.spines[["top","right"]].set_visible(False)
        ax.yaxis.set_major_locator(FixedLocator([.5,1,2,5,10,30,100]))
        ax.yaxis.set_major_formatter(StrMethodFormatter("{x:g}"))
        ax.grid(axis="y",alpha=.15)
    axes[0].set_ylabel("Largest joint error / goal tolerance")
    axes[0].legend(loc="upper right",frameon=False,fontsize=9)
    fig.savefig(OUT/("new-input-reversal.png" if fresh else "same-input-reversal.png"),dpi=180)
    plt.close(fig)


if __name__=="__main__":
    {"collect":collect,"draw":draw}[sys.argv[1]](*sys.argv[2:])
