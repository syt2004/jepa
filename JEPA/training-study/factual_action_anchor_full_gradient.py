"""Directly compare the complete latent predictor's parameter updates to the full action menu."""
import json
import sys

import torch

from method_pilot import HERE,model_for
from trace_offset import test_sets


def run(task):
    ids,h,pre,cmd,y,_=test_sets(task,set())['shared']
    n,k=cmd.shape[:2]
    m=model_for(task,cmd.shape[-1]//5).eval().requires_grad_(False)
    params=[]
    for module in (m.action_encoder,m.predictor,m.pred_proj):
        params.extend(module.requires_grad_(True).parameters())
    draws=torch.Generator().manual_seed(73121)
    rows=[]
    for ix in torch.randperm(n,generator=draws).split(16):
        b=len(ix)
        history=h[ix,:2]
        def middle():
            return m.predict(history,m.action_encoder(pre[ix]))[:,-1]
        def read(state,options):
            count=options.shape[1]
            ac=m.action_encoder(torch.cat((pre[ix].repeat_interleave(count,0),options.flatten(0,1)[:,None]),1))
            return m.predict(torch.cat((history,state[:,None]),1).repeat_interleave(count,0),ac)[:,-1].reshape(b,count,-1)
        def gradients(loss,retain=False):
            return torch.autograd.grad(loss,params,retain_graph=retain)
        true=y[ix]
        exact=gradients((read(middle(),cmd[ix])-true).square().mean())
        idx=torch.arange(b)
        offset=torch.randint(k,(b,),generator=draws)
        records=[]
        for draw in range(k):
            a=(draw+offset)%k
            other=(a+torch.randint(1,k,(b,),generator=draws))%k
            options=cmd[ix][idx[:,None],torch.stack((a,other),1)]
            mid=middle()
            p=read(mid,options)
            ya=true[idx,a]
            with torch.no_grad():
                obs=read(h[ix,2],options)
                chord=p[:,0]-obs[:,0]
                alpha=(((p[:,0]-ya)*chord).sum(-1,keepdim=True)/
                       chord.square().sum(-1,keepdim=True).clamp_min(1e-20)).clamp(0,1)
                adaptive=read(mid+alpha*(h[ix,2]-mid),options)
                wrong=read(mid+alpha.roll(1,0)*(h[ix,2]-mid),options)
                labels={mode:ya+v[:,1]-v[:,0] for mode,v in
                        [('predicted',p),('observed',obs),('fitted',adaptive),('wrong_start',wrong)]}
                labels['two_real']=true[idx,other]
            one=(p[:,0]-ya).square().mean()
            losses={'ordinary':one,**{mode:.5*(one+(p[:,1]-label).square().mean())
                                       for mode,label in labels.items()}}
            row={}
            for mode,loss in losses.items():
                g=gradients(loss,mode!='two_real')
                row[mode]=sum(float((v-r).square().sum()) for v,r in zip(g,exact))
            records.append(row)
        rows.append({'ids':[ids[i] for i in ix.tolist()],'errors':records})
    sums={mode:sum(r[mode] for fold in rows for r in fold['errors']) for mode in records[0]}
    out={'folds':rows,'actions':k,'parameter_count':sum(p.numel() for p in params),
         'reduction':{mode:100*(1-v/sums['ordinary']) for mode,v in sums.items()}}
    (HERE/f'factual-action-anchor-full-gradient-{task}.json').write_text(json.dumps(out,allow_nan=False))
    print(task,out['reduction'],flush=True)


if __name__=='__main__':
    torch.set_num_threads(2)
    for name in sys.argv[1:]:
        run(name)
