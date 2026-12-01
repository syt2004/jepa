"""Separate the action that led to a state from the action that leaves it."""
import json
import sys

import numpy as np
import torch

from channel_reference import evaluate, prepare
from dropout_credit_pixels import objective, setup
from method_pilot import HERE, model_for
from prefix_news_probe import ratios
from protected_pixels import images, resize, SIGReg
from protected_response import physical, predict
from target_shortening_replication import SEEDS, compare
from witness_switch import pair_metrics


def route(model, role):
    def shift(module, inputs, modulation):
        attention, feedforward = modulation.chunk(2,-1)
        def previous(x):
            return torch.cat((x[:,:1],x[:,:-1]),1)
        if role=='incoming_attention':
            return torch.cat((previous(attention),feedforward),-1)
        return torch.cat((attention,previous(feedforward)),-1)
    for layer in model.predictor.transformer.layers:
        layer.adaLN_modulation.register_forward_hook(shift)


def initial_tangent():
    torch.manual_seed(501)
    z = torch.randn(8,3,48)
    raw = torch.randn(8,3,10)
    swapped = raw.clone()
    swapped[:,1] = swapped[:,1].roll(1,0)
    v = torch.randn(8,48)
    result = {}
    for role in ('ordinary','incoming_attention','incoming_mlp'):
        torch.manual_seed(794)
        model=setup(10).eval()
        if role!='ordinary':
            route(model,role)
        def read(actions):
            return model.predict(z,model.action_encoder(actions))[:,-1]
        delta=read(raw)-read(swapped)
        assert delta.abs().max()==0
        params=[block.adaLN_modulation[-1].weight for block in model.predictor.transformer.layers]
        grads=torch.autograd.grad((delta*v).sum(),params)
        size=sum(g.double().square().sum() for g in grads).sqrt().item()
        assert (size<1e-7 if role=='ordinary' else size>1e-5)
        result[role]=size
    return result


@torch.no_grad()
def native(task):
    ids,h,pre,options,real,follow,y,dist=physical(task,set())
    m=model_for(task,options.shape[-1]//5).eval()
    n,k=options.shape[:2]
    past=h.repeat_interleave(k,0)
    start=torch.cat((pre.repeat_interleave(k,0),options.flatten(0,1)[:,None]),1)
    mid=predict(m,past,start).reshape_as(real)
    results={}
    for role,state in [('roll',mid),('true',real)]:
        rows=[]
        history=torch.cat((past[:,1:],state.flatten(0,1)[:,None]),1)
        for j in range(k):
            raw=torch.cat((start[:,1:2],options.roll(j,1).flatten(0,1)[:,None],follow.repeat_interleave(k,0)),1)
            yp=predict(m,history,raw).reshape_as(y).double()
            err=yp-y
            cost=(yp[:,:,None]-y[:,None].double()).square().mean(-1)
            met=pair_metrics(cost.numpy(),dist)
            rows.append((err.square().mean((1,2)).numpy(),np.array(met['correct']),np.array(met['trials'])))
        base,c,trials=rows[0]
        wrong,wc,wt=np.mean(rows[1:],axis=0)
        np.testing.assert_array_equal(wt,trials)
        results[role]={'mse_saved_relative_to_scramble_pct':ratios(100*(wrong-base),wrong),
                       'physical_advantage_pp':ratios(100*(c-wc),trials)}
    return {'ids':ids,'menu_size':k,'results':results}


@torch.no_grad()
def held(m,x,u):
    m.eval()
    acts=m.action_encoder(u)
    z=torch.cat([m.encode({'pixels':images(part)})['emb'] for part in x.split(12)])
    rows=[]
    for t in range(3):
        frames=z[:,t:t+3]
        ac=acts[:,t:t+3]
        mid=m.predict(frames[:,:2],ac[:,:2])[:,-1]
        ctx=torch.cat((frames[:,:2],mid[:,None]),1)
        right=m.predict(ctx,ac)[:,-1]
        wrong=m.predict(ctx,torch.cat((ac[:,:1],ac[:,1:2].roll(1,0),ac[:,2:]),1))[:,-1]
        target=z[:,t+3]
        rows.append(torch.stack([(p-target).double().square().mean(1) for p in (right,wrong)]))
    return torch.stack(rows).mean(0).tolist()


def run(task):
    px,u,ids,test,bank=prepare(task)
    x=resize(px)
    del px
    data={'native':native(task),'init':initial_tangent(),'seeds':SEEDS,'steps':72,
          'train':ids[:64].tolist(),'hold':ids[64:].tolist(),'physical_test':test.tolist()}
    scores={}
    logs={}
    for seed in SEEDS:
        for role in ('ordinary','incoming_attention','incoming_mlp'):
            torch.manual_seed(seed)
            m=setup(u.shape[-1])
            if role!='ordinary':
                route(m,role)
            opt=torch.optim.AdamW(m.parameters(),lr=4e-4,weight_decay=.001)
            reg=SIGReg(num_proj=128)
            gen=torch.Generator().manual_seed(seed+791)
            for j in range(72):
                ix=torch.randperm(64,generator=gen)[:12]
                t=torch.randint(3,(12,1),generator=gen)+torch.arange(4)
                m.train()
                torch.manual_seed(50177*seed+j)
                batch=m.encode({'pixels':images(x[ix[:,None],t]),'action':u[ix[:,None],t[:,:3]]})
                risk=objective(m,batch['emb'],batch['act_emb'],'two_step')
                torch.manual_seed(seed*139+j)
                loss=risk+.09*reg(batch['emb'].transpose(0,1))
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(m.parameters(),1.,error_if_nonfinite=True)
                opt.step()
            scores.setdefault(role,[]).append(evaluate(m,bank))
            logs.setdefault(role,[]).append(held(m,x[64:],u[64:]))
    existing=json.loads((HERE/f'endpoint-credit-{task}.json').read_bytes())
    assert scores['ordinary']==existing['counts']['two_step']
    data['scores']=scores
    data['logs']=logs
    data['physical']={k:compare(dict(scores,protected=scores['incoming_attention']),k) for k in scores}
    data['past_action_value']={}
    for role,values in logs.items():
        a,b=np.mean(values,axis=0)
        data['past_action_value'][role]=ratios(100*(b-a),b)
    (HERE/f'incoming-action-gate-{task}.json').write_text(json.dumps(data,allow_nan=False))
    print(task,data['physical']['ordinary'],flush=True)


if __name__=='__main__':
    torch.set_num_threads(2)
    for task in sys.argv[1:]:
        run(task)
