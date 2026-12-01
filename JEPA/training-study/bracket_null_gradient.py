"""Measure whether a nonzero label for identical candidate commands writes any parameter update."""
import json
import sys

import torch

from bracket_actions import bracket
from method_pilot import HERE, ROOT, model_for, panel


def run(task):
    z,actions,ids=panel(task,ROOT/'prospective'/task/'observations.npz')
    model=model_for(task,actions.shape[-1]//5).eval()
    modules=(model.predictor,model.action_encoder,model.pred_proj)
    params=[p for m in modules for p in m.parameters() if p.requires_grad]
    assert params
    result={}
    for fraction in (0.,.125,1.):
        norms=[]
        for h,a in zip(z[:24].split(4),actions[:24].split(4)):
            center=a[:,2:3]
            options=center+fraction*(a[:,1:4]-center)
            act=torch.cat((a[:,None,:2].expand(-1,3,-1,-1),options[:,:,None]),2)
            p=model.predict(h[:,:3].repeat_interleave(3,0),model.action_encoder(act.flatten(0,1)))[:,-1]
            p=p.reshape(len(h),3,-1)
            gap=bracket(p)
            label=bracket(h[:,2:5]-h[:,1:4]).detach()
            # Use exactly the same cotangent on the center branch in the denominator.
            cotangent=(gap-label).detach()
            def norm(output):
                grads=torch.autograd.grad((output*cotangent).sum(),params,retain_graph=True,allow_unused=True)
                return sum(g.double().square().sum() for g in grads if g is not None).sqrt().item()
            relative=norm(gap)/max(1e-30,norm(p[:,1]))
            norms.append(relative)
        if fraction==0.:
            assert max(norms)<1e-5
        result[str(fraction)]=norms
    (HERE/f'bracket-null-gradient-{task}.json').write_text(json.dumps(dict(ids=ids[:24].tolist(),relative=result)))
    print(task, {k:round(sum(v)/len(v),6) for k,v in result.items()}, flush=True)


if __name__=='__main__':
    torch.set_num_threads(1)
    run(sys.argv[1])
