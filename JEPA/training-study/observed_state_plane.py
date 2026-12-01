"""Test matched-energy early repairs in/out of locally observed visual-state directions."""
import sys
import json
import numpy as np
import torch
from method_pilot import HERE,ROOT,panel,model_for
from trace_offset import test_sets
from witness_switch import pair_metrics


def chart(query,bank,count=24,rank=8):
    # One nearest frame per source episode prevents long low-motion clips dominating a chart.
    distances=torch.cdist(query,bank.flatten(0,1)).reshape(len(query),*bank.shape[:2])
    d,t=distances.min(-1)
    episodes=d.topk(count,largest=False).indices
    points=bank[episodes,t.gather(1,episodes)]
    center=points.mean(1)
    _,_,v=torch.linalg.svd(points-center[:,None],full_matrices=False)
    return center,v[:,:rank]


def projection(e,v):
    return torch.einsum("ni,nki,nkj->nj",e,v,v)


def energies(e,v):
    tangent=projection(e,v)
    normal=e-tangent
    t,n=tangent.square().sum(-1,keepdim=True),normal.square().sum(-1,keepdim=True)
    decrease=torch.minimum(t,n)
    def edit(d,power):
        return d*(1-(1-decrease/power.clamp_min(1e-24)).clamp_min(0).sqrt())
    a,b=edit(tangent,t),edit(normal,n)
    torch.testing.assert_close((e-a).square().sum(-1),(e-b).square().sum(-1),atol=1e-9,rtol=1e-8)
    return a,b,t[:,0]/(n+t)[:,0].clamp_min(1e-16)


@torch.inference_mode()
def run(task):
    sources=[panel(task,ROOT/s/task/"observations.npz") for s in ("prospective","timing","replication")]
    bank=torch.cat([v[0] for v in sources]).double()
    ids=np.concatenate([v[2] for v in sources])
    m=model_for(task,sources[0][1].shape[-1]//5).eval()
    panels=test_sets(task,set(ids))
    if task=="cube":
        with np.load(HERE/"segment-validation-branches-cube.npz") as f:
            panels["confirmation"]=(f["ids"].tolist(),*(torch.from_numpy(f[k]) for k in ("pre","prefix","branches","end")),f["dist"])
    out={}
    for name,(groups,h,prev,actions,y,dist) in panels.items():
        assert not set(groups)&set(ids)
        n,k=actions.shape[:2]
        p=m.predict(h[:,:2],m.action_encoder(prev))[:,-1].double()
        truth=h[:,2].double()
        err=p-truth
        _,basis=chart(truth,bank)
        center,available=chart(p,bank)
        tan,norm,share=energies(err,basis)
        wrong_t,wrong_n,_=energies(err,basis.roll(1,0))
        velocity=truth-h[:,1].double()
        direction=torch.nn.functional.normalize(velocity,dim=-1)[:,None]
        phase,cross,phase_share=energies(err,direction)
        placebo,cross_wrong,_=energies(err,direction.roll(1,0))
        corrected=center+projection(p-center,available)
        commands=m.action_encoder(torch.cat((prev[:,None].expand(-1,k,2,-1),actions[:,:,None]),2).flatten(0,1))
        result={}
        for arm,q in (("native",p),("true",truth),("remove_tangent",p-tan),("remove_normal",p-norm),
                      ("wrong_tangent",p-wrong_t),("wrong_normal",p-wrong_n),("retract",corrected),
                      ("phase",p-phase),("cross",p-cross),("wrong_phase",p-placebo),("wrong_cross",p-cross_wrong)):
            ctx=torch.cat((h[:,:2],q.float()[:,None]),1).repeat_interleave(k,0)
            after=torch.cat([m.predict(x,a)[:,-1] for x,a in zip(ctx.split(64),commands.split(64))]).reshape(n,k,-1).double()
            cost=(after[:,:,None]-y[:,None]).square().mean(-1)
            result[arm]=pair_metrics(cost.numpy(),dist)
            result[arm]["mse"]=(after-y).square().mean((1,2)).tolist()
            result[arm]["early_mse"]=(q-truth).square().mean(1).tolist()
        out[name]={"ids":groups,"share":share.tolist(),"phase_share":phase_share.tolist(),"arms":result}
    (HERE/f"observed-state-plane-{task}.json").write_text(json.dumps(out,allow_nan=False))
    print(task,flush=True)


if __name__=="__main__":
    torch.set_num_threads(1)
    for name in sys.argv[1:]:
        run(name)
