"""Measure acquisition of the delayed action response in a common, frozen visual coordinate system."""
import json
import sys

import numpy as np
import torch

from dropout_credit_pixels import setup, objective
from forecast_rotation import training_data
from incoming_action_gate import route
from method_pilot import HERE
from prefix_news_probe import ratios
from protected_response import physical
from target_shortening_replication import compare
from witness_switch import pair_metrics


def run(task):
    train,z,u=training_data(task,set())
    ids,h,pre,cmd,mid,follow,y,dist=physical(task,set(train))
    # Fixed projection fitted exclusively to training images, shared by every arm and seed.
    x=z.flatten(0,1).double()
    center=x.mean(0)
    _,axis=torch.linalg.eigh((x-center).T@(x-center))
    axis=axis[:,-48:]
    def project(state):
        return ((state.double()-center)@axis).float()
    z,h,mid,y=map(project,(z,h,mid,y))
    n,k,_=cmd.shape
    past=h.repeat_interleave(k,0)
    first=torch.cat((pre.repeat_interleave(k,0),cmd.reshape(n*k,1,-1)),1)
    raw=torch.cat((first[:,1:],follow.repeat_interleave(k,0)),1)
    def test(model):
        model.eval()
        with torch.no_grad():
            pred=model.predict(past,model.action_encoder(first))[:,-1]
            records={}
            center_actions=lambda x:x-x.mean(1,keepdim=True)
            for origin,last in [('real',mid.flatten(0,1)),('rolled',pred)]:
                ctx=torch.cat((past[:,1:],last[:,None]),1)
                q=model.predict(ctx,model.action_encoder(raw))[:,-1].reshape_as(y)
                error=center_actions(q-y).double().square().mean((1,2))
                signal=center_actions(y).double().square().mean((1,2))
                costs=(q.double()[:,:,None]-y[:,None].double()).square().mean(-1)
                records[origin]={'err':error.tolist(),'signal':signal.tolist(),'score':pair_metrics(costs.numpy(),dist)}
            return records
    seeds=(1777,2903,4111,5779,7001,9043)
    rows={}
    for seed in seeds:
        for role in ('ordinary','incoming_attention','incoming_mlp','misassigned'):
            torch.manual_seed(seed)
            m=setup(u.shape[-1])
            if role.startswith('incoming'):
                route(m,role)
            opt=torch.optim.AdamW(m.parameters(),lr=4e-4,weight_decay=.001)
            gen=torch.Generator().manual_seed(seed+791)
            for j in range(192):
                ix=torch.randperm(len(train),generator=gen)[:24]
                t=torch.randint(3,(24,1),generator=gen)+torch.arange(4)
                m.train()
                torch.manual_seed(50177*seed+j)
                commands=u[ix[:,None],t[:,:3]]
                ac=m.action_encoder(commands.roll(1,0) if role=='misassigned' else commands)
                loss=objective(m,z[ix[:,None],t],ac,'two_step')
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(m.parameters(),1.,error_if_nonfinite=True)
                opt.step()
                if j+1 in (24,72,192):
                    rows.setdefault(j+1,{}).setdefault(role,[]).append(test(m))
    result={'train':train.tolist(),'ids':ids,'seeds':seeds,'rows':rows,'summary':{}}
    for stage,arms in rows.items():
        summary={}
        for origin in ('real','rolled'):
            errors={role:np.mean([s[origin]['err'] for s in series],0) for role,series in arms.items()}
            scores={role:[s[origin]['score'] for s in series] for role,series in arms.items()}
            sig=np.array(arms['ordinary'][0][origin]['signal'])
            summary[origin]={}
            for role,ref in [('ordinary','misassigned'),('incoming_attention','ordinary'),
                             ('incoming_attention','incoming_mlp')]:
                summary[origin][role+'_over_'+ref]={'error_saved_pct_of_true_action_signal':ratios(100*(errors[ref]-errors[role]),sig),
                        'physical':compare(dict(scores,protected=scores[role]),ref)}
        result['summary'][stage]=summary
    (HERE/f'incoming-frozen-{task}.json').write_text(json.dumps(result,allow_nan=False))
    print(task,result['summary'][192]['rolled']['incoming_attention_over_ordinary'],flush=True)


if __name__=='__main__':
    torch.set_num_threads(2)
    for task in sys.argv[1:]:
        run(task)
