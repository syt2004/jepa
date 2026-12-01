"""Endpoint vs prefix labels for a two-action, tick-one physical waypoint decision."""
import json
from pathlib import Path
import numpy as np

HERE=Path(__file__).resolve().parent


def choose(pred, goal):
    # Rows are options, columns are separately presented goal images.
    cost=((pred[:,:,None]-goal[:,None,:])**2).mean(axis=-1)
    right=cost.diagonal(axis1=1,axis2=2)
    wrong=cost[:,::-1].diagonal(axis1=1,axis2=2)
    return np.where(wrong==right,.5,(wrong>right).astype(float))


def main():
    rows=[]; batches=[]
    for i in range(0,64,16):
        rows.extend(json.loads((HERE/f"cube-prefix-swap-{i}-{i+16}.json").read_text()))
        with np.load(HERE/f"cube-prefix-features-{i}-{i+16}.npz") as f:
            batches.append(f["z"])
    z=np.concatenate(batches).astype(float)
    s, native, middle, end=z[:,0], z[:,1:3], z[:,3:5], z[:,5:7]
    gaps=np.array([r["gap_mm"] for r in rows])
    assert len(set(r["episode"] for r in rows))==64
    axis=np.array([r["axis"] for r in rows])
    fold=np.arange(64)//32
    reads={"native":native}
    # Same nonparametric predictor for both supervision times. For each option,
    # transfer observed latent displacements from training starts on the same axis.
    for label, targets in (("terminal_labels",end),("tick1_labels",middle)):
        preds=np.empty_like(native)
        for i in range(64):
            train=(fold!=fold[i]) & (axis==axis[i])
            refs=s[train]
            tot=((refs[:,None]-refs[None,:])**2).mean(-1)
            bandwidth=np.median(tot[np.triu_indices(len(refs),k=1)])
            dist=((refs-s[i])**2).mean(-1)
            weights=np.exp(-(dist-dist.min())/bandwidth)
            preds[i]=s[i]+np.average(targets[train]-refs[:,None],axis=0,weights=weights)
        reads[label]=preds
    assert all(r["native_end_loss"]==r["swapped_end_loss"] for r in rows)
    decisions={k:choose(v,middle) for k,v in reads.items()}
    decisions["true_terminal_image"]=choose(end,middle)
    decisions["true_tick1_image"]=choose(middle,middle)
    decisions["true_terminal_xyz"]=np.array([r["oracle_terminal_goal_correct"] for r in rows])
    end_choices=choose(native,end)
    out=dict(n=64,criteria="tick1 separation >=10 mm; close terminal <=5 mm",groups={})
    rng=np.random.default_rng(62032)
    for name,mask in dict(all=np.ones(64,bool),moving=gaps[:,1]>=10,
             close=(gaps[:,1]>=10)&(gaps[:,5]<=5),first=(gaps[:,1]>=10)&(fold==0),
             second=(gaps[:,1]>=10)&(fold==1)).items():
        a=decisions["tick1_labels"][mask]-decisions["terminal_labels"][mask]
        draw=rng.integers(len(a),size=(5000,len(a)))
        out["groups"][name] = dict(starts=int(mask.sum()),choices=2*int(mask.sum()),
            correct={k:float(v[mask].sum()) for k,v in decisions.items()},
            native_correct_for_own_tick5_goals=float(end_choices[mask].sum()),
            mean_extra_mm_for_wrong_choice={k:float(((1-v[mask])*gaps[mask,1,None]).mean()) for k,v in decisions.items()},
            delta_accuracy_pp=float(100*a.mean()),ci95_fixed_predictions_pp=np.quantile(100*a.mean(1)[draw].mean(1),[.025,.975]).tolist(),
            median_tick1_gap_mm=float(np.median(gaps[mask,1])),median_terminal_gap_mm=float(np.median(gaps[mask,5])))
    out["cases"]=[dict(episode=r["episode"],tick1_gap_mm=r["gap_mm"][1],end_gap_mm=r["gap_mm"][5],
             decisions={k:v[i].tolist() for k,v in decisions.items()}) for i,r in enumerate(rows)]
    (HERE/"cube-prefix-choice-results.json").write_text(json.dumps(out,indent=2,allow_nan=False))
    print(json.dumps(out["groups"],indent=2))


if __name__=="__main__":
    main()
