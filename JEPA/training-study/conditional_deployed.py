"""Does correction help once the deployed head can already separate actions?"""
import json
import sys

import numpy as np
import torch

from conditional_readout_pixels import condition,augmented
from decision_path import native_bank,shared,model_for,HERE
from forecast_rotation import training_data
from goal_log_odds import rollout
from history_response_pixels import transported
from spatial_current import scoring


def run(task):
    banks={'eight':shared(task),'twelve':native_bank(task)}
    ids,z,u=training_data(task,set().union(*(set(b[0]) for b in banks.values())))
    m=model_for(task,u.shape[-1]//5).eval().requires_grad_(False)
    head=m.pred_proj.net[-1].requires_grad_(True)
    initial={k:v.detach().clone() for k,v in head.state_dict().items()}
    modes={k:[] for k in ('ordinary','shared','zero','matched')}
    seeds=(3571,5227,6857,9677)
    steps=8
    for seed in seeds:
        for mode,rows in modes.items():
            head.load_state_dict(initial)
            opt=torch.optim.AdamW(head.parameters(),lr=5e-5,weight_decay=.001)
            rng=torch.Generator().manual_seed(seed)
            info=[]
            for j in range(steps):
                ix=torch.randperm(len(z),generator=rng)[:16]
                ti=torch.randint(3,(16,1),generator=rng)+torch.arange(4)
                h=z[ix[:,None],ti]
                a=m.action_encoder(u[ix[:,None],ti[:,:3]])
                first=m.predict(h[:,:3],a)
                mid=first[:,1]
                ctx=torch.cat((h[:,:2],mid[:,None]),1)
                features=[]
                hook=head.register_forward_pre_hook(lambda mod,args:features.append(args[0].detach()))
                try:
                    pred=m.predict(ctx,a)[:,-1]
                    with torch.no_grad():
                        alt=torch.cat((a[:,:2],a[:,2:3].roll(1,0)),1)
                        m.predict(ctx,alt)
                finally:
                    hook.remove()
                fa,fb=[augmented(f.reshape(len(ix),3,-1)[:,-1]) for f in features]
                start=torch.cat((head.weight,head.bias[:,None]),1).detach().double()
                torch.testing.assert_close(fa@start.T,pred.detach().double(),atol=1e-5,rtol=1e-5)
                res=h[:,3]-pred.detach()
                if mode in ('shared','matched'):
                    move=transported(m,h,a,alt,mid,res,'shared')
                    if mode=='matched':
                        move=res*(move.norm(dim=1,keepdim=True)/res.norm(dim=1,keepdim=True).clamp_min(1e-15))
                else:
                    move=torch.zeros_like(res)
                loss=(first-h[:,1:]).square().mean()+(pred-h[:,3]).square().mean()
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(head.parameters(),1.,error_if_nonfinite=True)
                opt.step()
                if mode!='ordinary':
                    info.append(condition(head,start,fa,fb,res.double(),move.double(),True))
            with torch.no_grad():
                result=dict(log=info)
                for tag,(held,h,pre,acts,y,phys) in banks.items():
                    q=rollout(m,h,pre,acts).double()
                    score=scoring((q[:,:,None]-y.double()[:,None]).square().mean(-1).numpy(),phys)
                    for key in ('count','correct'):
                        score[key]=np.where(np.ptp(phys,axis=(1,2))>1e-10,score[key],0).tolist()
                    result[tag]=dict(score=score,error=(q-y).square().mean((1,2)).tolist())
            rows.append(result)
        print(task,seed,flush=True)
    out=dict(fit=ids.tolist(),seeds=seeds,held={k:b[0] for k,b in banks.items()},steps=steps,runs=modes)
    (HERE/f'conditional-deployed-{task}.json').write_text(json.dumps(out,allow_nan=False))


if __name__=='__main__':
    torch.set_num_threads(1)
    run(sys.argv[1])
