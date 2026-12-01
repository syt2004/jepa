"""Cancel state drift by evaluating the middle command at each logged history."""
import json
import sys

import torch

from bracket_actions import arm_predictions, bracket, run
from method_pilot import HERE


def reference_predictions(model, z, u, commands):
    # u contains encoded actions. Each prefix ends immediately before its reference block.
    branches=[]
    for j in (1,2,3):
        start=max(0,j-2)
        ac=torch.cat((u[:,start:j],commands[:,j-1:j]),1)
        branches.append(model.predict(z[:,start:j+1],ac)[:,-1])
    return torch.stack(branches,1)


def inspect(model,zlog,z,controls,y,ids):
    truth=bracket(y)
    zs=z.float()
    u=model.action_encoder(controls)
    opt=controls[:,1:4]
    p=bracket(arm_predictions(model,zs[:,:3],controls[:,:2],opt)).double()
    h=zs[:,:3].repeat_interleave(3,0)
    acts=torch.cat((u[:,None,:2].expand(-1,3,-1,-1),u[:,1:4,None]),2).flatten(0,1)
    tokens=model.predictor(h,acts)[:,-1]
    phi=model.pred_proj.net[:-1](tokens).reshape(len(y),3,-1)
    writer=bracket(phi.double())
    torch.testing.assert_close(writer @ model.pred_proj.net[-1].weight.double().T,p,rtol=2e-3,atol=8e-5)
    out={}
    for source,frames in [('log',zlog),('replay',z)]:
        facts=frames[:,2:5]
        commands=u[:,1:4]
        own=reference_predictions(model,frames.float(),u,commands).double()
        fixed=reference_predictions(model,frames.float(),u,u[:,2:3].expand_as(commands)).double()
        offset=bracket(facts-own)
        raw=bracket(facts-frames[:,1:4])
        target=bracket(facts-fixed)
        shift=raw-target
        labels=dict(native=p,raw=raw,reference=target,foreign_drift=raw-shift.roll(1,0),
                    residual_transport=p+offset,reverse=raw+shift)
        pack={}
        oracle=truth-p
        for mode,label in labels.items():
            change=label-p
            # Every gradient of .5||W*phi-target||^2 is an outer product.
            # Keep each query as a unit to measure transfer between different queries.
            g=(change@oracle.T)*(writer@writer.T)
            gg=(change@change.T)*(writer@writer.T)
            pack[mode]=dict(error=(label-truth).square().sum(1).tolist(),
                            gain=(change*oracle).sum(1).tolist(),step=change.square().sum(1).tolist(),
                            cross=g.tolist(),self_gram=gg.tolist())
        out[source]=pack
    return dict(ids=ids.tolist(),truth=truth.square().sum(1).tolist(),sources=out,
                oracle_gram=((oracle@oracle.T)*(writer@writer.T)).tolist())


if __name__=='__main__':
    torch.set_num_threads(1)
    task=sys.argv[1]
    result=run(task,inspect)
    (HERE/f'bracket-reference-{task}.json').write_text(json.dumps(result,allow_nan=False))
    print(task,'finished',flush=True)
