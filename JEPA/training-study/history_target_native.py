"""Determine what same-target gradients from short and long histories do in native LeWM."""
import json
import sys

import numpy as np
import torch
from torch.nn.functional import normalize

from forecast_rotation import branch,training_data
from method_pilot import HERE,model_for
from prefix_news_probe import ratios
from trace_offset import test_sets
from witness_switch import pair_metrics


@torch.no_grad()
def run(task):
    ids,z,u=training_data(task,set())
    model=model_for(task,u.shape[-1]//5).eval().requires_grad_(False)
    a=model.action_encoder(u)
    errors=[]
    for t in (2,3,4):
        true=z[:,t+1]
        pred=[model.predict(z[:,t-j:t+1],a[:,t-j:t+1])[:,-1] for j in (0,1,2)]
        errors.append(torch.stack([(p-true).square().mean(1) for p in pred],1))
    risk=torch.stack(errors).mean(0).double().numpy()
    out={'train_panel':ids.tolist(),'logged_long_gain':ratios(100*(risk[:,0]-risk[:,2]),risk[:,0]),
         'panels':{}}
    for tag,panel in test_sets(task,set(ids)).items():
        groups,h,pre,menu,y,phys=panel
        if h.shape[1]<3:
            continue
        z2=h[:,2]
        ac=model.action_encoder(pre)
        long=model.predict(h[:,:2],ac)[:,-1]
        short=model.predict(h[:,1:2],ac[:,1:2])[:,-1]
        wrong=model.predict(torch.cat((h[:,:1].roll(1,0),h[:,1:2]),1),
                            torch.cat((ac[:,:1].roll(1,0),ac[:,1:2]),1))[:,-1]
        avg=(short+long)/2
        size=.1*(avg-z2).norm(dim=-1,keepdim=True)
        mse={}
        hits={}
        for name,p in [('true',z2),('short',short),('long',long),('ordinary',avg),('wrong_history',wrong)]:
            mid=z2+size*normalize(p-z2,dim=-1)
            if name!='true':
                torch.testing.assert_close((mid-z2).norm(dim=1),size[:,0],rtol=.001,atol=5e-7)
            q=branch(model,h,pre,menu,mid).double()
            mse[name]=(q-y).square().mean((1,2)).numpy()
            cost=(q[:,:,None]-y[:,None]).square().mean(-1)
            hits[name]=pair_metrics(cost.numpy(),phys)
        # A separate test fixes the actual final frame and final action for every
        # prediction but gives the reader 1 or 3 real frames of history.
        n,k=menu.shape[:2]
        last=model.action_encoder(menu.flatten(0,1)[:,None])
        pshort=model.predict(z2[:,None].repeat_interleave(k,0),last)[:,-1].reshape_as(y).double()
        plong=branch(model,h,pre,menu,z2).double()
        def components(p):
            err=p-y
            avg=err.mean(1,keepdim=True)
            return avg.square().mean((1,2)).numpy(),(err-avg).square().mean((1,2)).numpy()
        sm,sc=components(pshort)
        lm,lc=components(plong)
        out['panels'][tag]=dict(ids=groups,
            history_gain=ratios(100*(sm+sc-lm-lc),sm+sc),
            common_contribution=ratios(100*(sm-lm),sm+sc),
            contrast_contribution=ratios(100*(sc-lc),sm+sc),
            contrast_gain=ratios(100*(sc-lc),sc),
            equal_move_vs={ref:ratios(100*(v-mse['long']),v) for ref,v in mse.items() if ref!='long'},
            physical_vs={ref:ratios(100*(np.asarray(hits['long']['correct'])-v['correct']),v['trials'])
                         for ref,v in hits.items() if ref!='long'})
    (HERE/f'history-target-native-{task}.json').write_text(json.dumps(out,allow_nan=False))
    print(task,out['logged_long_gain'],out['panels']['shared']['equal_move_vs']['ordinary'],flush=True)


if __name__=='__main__':
    torch.set_num_threads(2)
    for name in sys.argv[1:]:
        run(name)
