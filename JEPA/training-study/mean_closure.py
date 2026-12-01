"""At an identical image and identical applied commands, compare propagating a mean with averaging continuations."""
import json
import sys
from pathlib import Path

import numpy as np
import torch

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"witness-study"))
from physics import environment
from prospective import model_for


@torch.inference_mode()
def run():
    torch.set_num_threads(2)
    env,_=environment("reacher")
    model=model_for("reacher",2)
    rows=[]
    goal_rows=[]
    with np.load(HERE.parent/"witness-study"/"prospective"/"reacher"/"observations.npz") as goal_data:
        goals=torch.from_numpy(goal_data["goal"]).double()
        goal_ids=set(goal_data["eps"].tolist())
    centered_goals=goals-goals.mean(0)
    for split in ("timing","replication"):
        with np.load(HERE.parent/"witness-study"/split/"reacher"/"observations.npz") as z:
            p=dict(z)
        ids={ep:i for i,ep in enumerate(p["eps"])}
        assert goal_ids.isdisjoint(ids)
        n=len(ids)
        pose,vel=[p[k][2*n:8*n].reshape(n,6,2) for k in ("qpos","qvel")]
        actions=p["actions"].reshape(n,5,5,2)
        cases=[r for r in json.loads((HERE/"velocity-cross.json").read_bytes()) if r["split"]==split]
        for r in cases:
            q,d=ids[r["episode"]],ids[r["other"]]
            env.reset(seed=911+q)
            env.env.task.target_qpos=None
            images=[]
            for v in (vel[q,2],vel[d,2]):
                for a in (actions[q,3],actions[d,3]):
                    env.set_state(pose[q,2].copy(),v.copy())
                    images.append(env.render().copy())
                    for block in (actions[q,2],a):
                        for act in block:
                            env.step(act)
                        images.append(env.render().copy())
            img=np.stack(images).reshape(2,2,3,*images[0].shape)
            for i in (0,1):
                for j in (0,1):
                    np.testing.assert_equal(img[i,j,0],img[0,0,0])
                np.testing.assert_equal(img[i,0,1],img[i,1,1])
            rgb=torch.from_numpy(np.stack(images)).permute(0,3,1,2).float()/255
            rgb=(rgb-torch.tensor([.485,.456,.406])[None,:,None,None])/torch.tensor([.229,.224,.225])[None,:,None,None]
            z=model.encode({"pixels":rgb[:,None]})["emb"][:,0].reshape(2,2,3,-1)
            h0=z[0,0,0]
            branch=z[:,0,1]
            y=z[:,:,2].mean(0)
            past=branch.mean(0)
            controls=np.stack([np.stack([actions[q,2],a]) for a in (actions[q,3],actions[d,3])])
            ac=model.action_encoder(torch.tensor((controls-p["mean"])/p["sd"],dtype=torch.float32).reshape(2,2,-1))
            def propagate(mid):
                h=torch.stack([h0,mid])[None].expand(2,-1,-1)
                return model.predict(h,ac)[:,-1]
            one=propagate(past)
            branches=torch.stack([propagate(b) for b in branch])
            many=branches.mean(0)
            def err(v):
                return float(v.double().square().mean())
            # For squared goal cost, changing between two goals isolates the projection
            # of the action contrast on the difference between their embeddings.
            def projection_power(v):
                return err(centered_goals @ v.double())
            def action_diff(v):
                return v[1]-v[0]
            native_first=model.predict(h0[None,None],ac[:1,:1])[0,0]
            native=propagate(native_first)
            goal_rows.append(dict(split=split,pair=r["pair"],episode=r["episode"],
                projected_one=projection_power(action_diff(one-y)),
                projected_many=projection_power(action_diff(many-y)),
                projected_native=projection_power(action_diff(native-y)),
                true_projection=projection_power(action_diff(y)),
                native_action_mse=err(action_diff(native-y))))
            # Control: evaluating two identical copies of the mean has exactly zero gap.
            torch.testing.assert_close(one,torch.stack([propagate(past),propagate(past)]).mean(0))
            # Wrong association of velocities and sibling continuations would obscure path-level errors;
            # the population target is the same under either relabelling.
            rows.append(dict(split=split,pair=r["pair"],episode=r["episode"],hidden_speed_gap=float(np.linalg.norm(vel[q,2]-vel[d,2])),
                spread=err(branch-past),input_mean_bias=err(model.predict(h0[None,None],ac[:1,:1])[0,0]-past),
                one=err(one-y),many=err(many-y),gap=err(one-many),
                action_effect=err(y[1]-y[0]),one_action=err((one[1]-one[0])-(y[1]-y[0])),
                many_action=err((many[1]-many[0])-(y[1]-y[0])),target_spread=err(z[:,:,2]-y)))
    env.close()
    (HERE/"closure-rows.json").write_text(json.dumps(rows,allow_nan=False))
    (HERE/"closure-goals-rows.json").write_text(json.dumps(goal_rows,allow_nan=False))
    summary={}
    goal_summary={}
    for label in ("all","timing","replication"):
        sub=[r for r in rows if label=="all" or r["split"]==label]
        rng=np.random.default_rng(64291)
        w=np.ones((4001,len(sub)))
        for split in sorted({r["split"] for r in sub}):
            ix=[i for i,r in enumerate(sub) if r["split"]==split]
            u,j=np.unique([sub[i]["pair"] for i in ix],return_inverse=True)
            w[1:,ix]=rng.multinomial(len(u),np.full(len(u),1/len(u)),size=4000)[:,j]
        def val(k):return np.array([r[k] for r in sub])
        def ratio(a,b):
            v=(w@a)/(w@b)
            return [float(v[0]),*np.quantile(v[1:],[.025,.975]).tolist()]
        summary[label]=dict(n=len(sub),better=int(sum(val("many")<val("one"))),
            benefit=ratio(val("one")-val("many"),val("one")),jensen_power=ratio(val("gap"),val("one")),
            action_benefit=ratio(val("one_action")-val("many_action"),val("one_action")),
            residual_vs_physical_effect=ratio(val("one_action"),val("action_effect")))
        goal_sub=[r for r in goal_rows if label=="all" or r["split"]==label]
        assert [r["episode"] for r in sub]==[r["episode"] for r in goal_sub]
        def g(key):return np.array([r[key] for r in goal_sub])
        goal_summary[label]=dict(n=len(sub),goals=len(goals),
            relative_reduction=ratio(g("projected_one")-g("projected_many"),g("projected_one")),
            reduction_vs_true_signal=ratio(g("projected_one")-g("projected_many"),g("true_projection")),
            native_vs_true=ratio(g("projected_native"),g("true_projection")))
    (HERE/"closure-summary.json").write_text(json.dumps(summary,indent=2,allow_nan=False))
    (HERE/"closure-goals.json").write_text(json.dumps(goal_summary,indent=2,allow_nan=False))
    print(summary)


if __name__=="__main__":
    run()
