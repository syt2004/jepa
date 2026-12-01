"""Check whether each factual residual predicts differences between two unrevealed alternatives."""
import json
import sys
import torch
from bracket_actions import arm_predictions, run
from bracket_reference import reference_predictions
from method_pilot import HERE, ROOT


def inspect(model,zlog,z,controls,y,ids):
    p=arm_predictions(model,z[:,:3].float(),controls[:,:2],controls[:,1:4]).double()
    u=model.action_encoder(controls)
    out={}
    for source,h in [('log',zlog),('replay',z)]:
        f=reference_predictions(model,h.float(),u,u[:,1:4]).double()
        r=h[:,2:5]-f
        candidates=dict(all=r,center=torch.cat((r[:,:1]*0,r[:,1:2],r[:,2:3]*0),1),
                        shuffled=r.roll(1,0))
        panel={}
        for mode,weights in [('center',[-.5,1.,-.5]),('hidden',[-1.,0.,1.])]:
            w=torch.tensor(weights,dtype=p.dtype)[None,:,None]
            truth=((y-p)*w).sum(1)
            arms={}
            for key,residual in candidates.items():
                d=(residual*w).sum(1)
                arms[key]=dict(dot=(d*truth).sum(1).tolist(),mag=d.square().sum(1).tolist())
            panel[mode]=dict(native=truth.square().sum(1).tolist(),arms=arms)
        out[source]=panel
    return dict(ids=ids.tolist(),sources=out)


if __name__=='__main__':
    torch.set_num_threads(1)
    task=sys.argv[1]
    old=json.loads((HERE/f'bracket-actions-{task}.json').read_bytes())
    exclude=set(old['fresh']['ids'])|set(old['original']['ids'])
    data=run(task,inspect,[(k,ROOT/k/task/'observations.npz') for k in ('timing','replication')],exclude)
    (HERE/f'bracket-unseen-pair-{task}.json').write_text(json.dumps(data,allow_nan=False))
    print(task,{k:len(v['ids']) for k,v in data.items()},flush=True)
