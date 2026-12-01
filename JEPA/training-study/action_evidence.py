"""Cross the source of a five-step logged action with the hidden initial velocity at fixed Reacher pose."""
import json
import sys
from pathlib import Path

import numpy as np
import torch

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent/"witness-study"
sys.path.insert(0,str(ROOT))
from physics import environment
from prospective import model_for


def pose_diff(x,y):
    return np.arctan2(np.sin(x-y),np.cos(x-y))


@torch.inference_mode()
def run():
    torch.set_num_threads(2)
    model=model_for("reacher",2)
    env,_=environment("reacher")
    rows=[]
    rng=np.random.default_rng(931017)
    for split in ("timing","replication"):
        with np.load(ROOT/split/"reacher"/"observations.npz") as z:
            p=dict(z)
        n=len(p["eps"])
        pose,vel=[p[k][2*n:8*n].reshape(n,6,2) for k in ("qpos","qvel")]
        commands=p["actions"].reshape(n,5,5,2)
        aa,bb=np.split(rng.permutation(n),2)
        dist=np.linalg.norm(pose_diff(pose[aa,2,None],pose[bb,2]),axis=-1)
        for pair in range(len(aa)):
            left,right=np.unravel_index(dist.argmin(),dist.shape)
            i,j=aa[left],bb[right]
            dist[left,:]=np.inf
            dist[:,right]=np.inf
            for q,donor in ((i,j),(j,i)):
                env.reset(seed=911+int(q))
                env.env.task.target_qpos=None
                def setstate(x,v):
                    env.set_state(x.copy(),v.copy())
                history=[]
                for step in range(3):
                    setstate(pose[q,step],vel[q,step])
                    history.append(env.render().copy())
                trials=[]
                ends=[]
                for v in (vel[q,2],vel[donor,2]):
                    for action in (commands[q,2],commands[donor,2]):
                        setstate(pose[q,2],v)
                        np.testing.assert_array_equal(history[-1],env.render())
                        for a in action:
                            env.step(a)
                        ends.append(env.info["qpos"].copy())
                        trials.append(env.render().copy())
                rgb=torch.from_numpy(np.stack(history+trials)).permute(0,3,1,2).float()/255
                rgb=(rgb-torch.tensor([.485,.456,.406])[None,:,None,None])/torch.tensor([.229,.224,.225])[None,:,None,None]
                z=model.encode({"pixels":rgb[:,None]})["emb"][:,0]
                outcomes=z[3:].reshape(2,2,-1).double().numpy()
                controls=np.repeat(commands[q:q+1,:3],2,axis=0)
                controls[1,-1]=commands[donor,2]
                code=model.action_encoder(torch.tensor((controls-p["mean"])/p["sd"],dtype=torch.float32).reshape(2,3,-1))
                h=z[:3][None].expand(2,-1,-1)
                predictions={k:model.predict(h[:,-l:],code[:,-l:])[:,-1].double().numpy() for k,l in (("short",1),("long",3))}
                d={k:v[1]-v[0] for k,v in predictions.items()}
                physical=outcomes[0,1]-outcomes[0,0]
                average=(outcomes[:,1]-outcomes[:,0]).mean(0)
                velocity=(outcomes[1]-outcomes[0]).mean(0)
                np.testing.assert_allclose(outcomes[1,1]-outcomes[0,0],average+velocity,atol=1e-9)
                norm=lambda x:float(x@x)
                rec=dict(split=split,pair=pair,episode=int(p["eps"][q]),other=int(p["eps"][donor]),
                         pose_gap=float(np.linalg.norm(pose_diff(pose[q,2],pose[donor,2]))),
                         replay_error=float(np.max(np.abs(pose_diff(ends[0],pose[q,3])))),
                         action_power=norm(physical),velocity_power=norm(velocity),
                         extra_velocity=float((d["short"]-d["long"])@velocity))
                for k,(nom,alt) in predictions.items():
                    a,b=outcomes[0]
                    rec[k]=dict(factual=norm(nom-a),wrong_on_factual=norm(alt-a),
                                swapped=norm(alt-b),wrong_on_swapped=norm(nom-b),
                                effect_error=norm(d[k]-physical),effect_power=norm(d[k]),
                                velocity_projection=float((d[k]-average)@velocity))
                rows.append(rec)
    env.close()
    (HERE/"velocity-cross.json").write_text(json.dumps(rows,allow_nan=False))
    report(rows)


def report(rows):
    results={}
    for label in ("timing","replication","all"):
        subset=[r for r in rows if label=="all" or r["split"]==label]
        rng=np.random.default_rng(612883)
        w=np.ones((4001,len(subset)))
        for split in sorted({r["split"] for r in subset}):
            ix=[i for i,r in enumerate(subset) if r["split"]==split]
            groups,index=np.unique([subset[i]["pair"] for i in ix],return_inverse=True)
            w[1:,ix]=rng.multinomial(len(groups),np.full(len(groups),1/len(groups)),size=4000)[:,index]
        def ratio(a,b):
            v=(w@a)/(w@b)
            return [float(v[0]),*np.quantile(v[1:],[.025,.975]).tolist()]
        a=np.array([r["action_power"] for r in subset])
        v=np.array([r["velocity_power"] for r in subset])
        out=dict(n=len(subset),pairs=len(subset)//2,replay_max=max(r["replay_error"] for r in subset),
                 median_pose_gap=float(np.median([r["pose_gap"] for r in subset])),
                 extra_velocity=ratio([r["extra_velocity"] for r in subset],v))
        for k in ("short","long"):
            x={key:np.array([r[k][key] for r in subset]) for key in subset[0][k]}
            out[k]=dict(relative_response_error=ratio(x["effect_error"],a),
                        effect_power=ratio(x["effect_power"],a),
                        velocity_projection=ratio(x["velocity_projection"],v),
                        factual_true_action_gain=ratio(x["wrong_on_factual"]-x["factual"],x["wrong_on_factual"]),
                        intervention_true_action_gain=ratio(x["wrong_on_swapped"]-x["swapped"],x["wrong_on_swapped"]),
                        logged_scale=ratio(x["wrong_on_factual"]-x["factual"],x["effect_power"]),
                        assigned_scale=ratio((x["wrong_on_factual"]-x["factual"]+x["wrong_on_swapped"]-x["swapped"])/2,x["effect_power"]),
                        scale_gap=ratio((x["wrong_on_factual"]-x["factual"]-x["wrong_on_swapped"]+x["swapped"])/2,x["effect_power"]),
                        wrong_command_closer=int((x["wrong_on_swapped"]<x["swapped"]).sum()))
        results[label]=out
    (HERE/"velocity-summary.json").write_text(json.dumps(results,indent=2,allow_nan=False))
    print(json.dumps(results["all"],indent=1))


if __name__=="__main__":
    run()
