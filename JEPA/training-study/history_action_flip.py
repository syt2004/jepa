"""Evaluate a single factual successor as a witness for decisions under other continuations."""
import json
import sys

import numpy as np
import torch
from history_chord import direction,dot,energy
from method_pilot import HERE,model_for
from witness_switch import pair_metrics


@torch.no_grad()
def run(task):
    paths={'branches':('aligned-natural' if task=='reacher' else 'choice-branches'),
           'shared':('aligned-actions-primary' if task=='reacher' else 'shared-actions-primary')}
    for panel in ('external','depth4'):
        stem=('aligned-actions-external' if task=='reacher' else 'shared-actions-external') if panel=='external' else 'choice-depth4'
        if (HERE/f'{stem}-{task}.npz').is_file() and (task!='reacher' or panel!='depth4'):
            paths[panel]=stem
    out={}
    for name,stem in paths.items():
        with np.load(HERE/f'{stem}-{task}.npz') as f:
            ids=f['ids']
            pre,act,options,y=[torch.from_numpy(f[k]) for k in ('pre','prefix','branches','end')]
            dist=f['dist']
        n,k,d=y.shape
        m=model_for(task,act.shape[-1]//5).eval()
        h=pre[:,:-1][:,-3:]
        assert h.shape[1]>=2 and pre.shape[1]==act.shape[1]+1
        p,axis,_=direction(m,h,m.action_encoder(act[:,-h.shape[1]:]))
        foot=dot(pre[:,-1]-p,axis)/energy(axis).clamp_min(1e-12)
        b=p+foot[:,None]*axis
        torch.testing.assert_close(energy(b+axis-pre[:,-1]),energy(b-axis-pre[:,-1]),rtol=2e-4,atol=3e-5)
        actions=torch.cat((act[:,-2:].repeat_interleave(k,0),options.flatten(0,1)[:,None]),1)
        def read(mid):
            states=torch.cat((h[:,-2:],mid[:,None]),1).repeat_interleave(k,0)
            return torch.cat([m.predict(v,m.action_encoder(a))[:,-1] for v,a in zip(states.split(64),actions.split(64))]).reshape_as(y)
        hi,lo=read(b+axis),read(b-axis)
        response,residual=(hi-lo)/2,y-(hi+lo)/2
        gap=(energy(lo-y)-energy(hi-y)).double()
        torch.testing.assert_close(gap.float(),4*dot(response,residual),atol=2e-4,rtol=5e-4)
        # Witness i reveals only its observed endpoint. The probes for all j
        # depend on the fixed middle and the candidate commands, never on y_j.
        pred=4*torch.einsum('nid,njd->nij',residual.double(),response.double())
        ix=torch.arange(k)
        mask=~torch.eye(k,dtype=torch.bool)
        def predict_for(witness,query):
            true=gap[:,query]
            own=gap[:,witness]
            transferred=pred[:,witness,query]
            foreign=4*dot(residual[:,witness].roll(1,0),response[:,query])
            methods={'same':own,'transport':transferred,'foreign':foreign}
            rows={method:(v.sign()*true).mean(1).tolist() for method,v in methods.items()}
            rows['ideal']=true.abs().mean(1).tolist()
            rows['flip']=((own*true)<0).double().mean(1).tolist()
            rows['count']=len(query)
            return rows
        witness,query=mask.nonzero().T
        modes={'all':predict_for(witness,query),'logged':predict_for(torch.zeros(k-1,dtype=torch.long),ix[1:])}
        def common(witness,query):
            # One shared middle correction per start; all other actions vote on its actual merit.
            true=gap[:,query].mean(1)
            borrowed=pred[:,witness,query].mean(1)
            target=gap[:,witness[0]]
            agreement=pred[:,witness,query].sign()
            unanimous=torch.where(agreement.amin(1)==agreement.amax(1),agreement[:,0],0.)
            return {key:(choice*true).tolist() for key,choice in
                    [('same',target.sign()),('transport',borrowed.sign()),('unanimous',unanimous)]}|{
                    'ideal':true.abs().tolist(),'uses':unanimous.abs().tolist()}
        def physical_score(forecast):
            # Omit the only revealed command from BOTH the actions and goals.
            cost=(forecast[:,1:,None].double()-y[:,None,1:].double()).square().mean(-1).numpy()
            return pair_metrics(cost,dist[:,1:,1:])
        average=gap[:,1:].mean(1)
        centers=(hi+lo)/2
        def select(sign):
            return centers+response*sign[...,None].to(response)
        physics={'native':physical_score(read(p)),'foot':physical_score(read(b)),
                 'midpoint':physical_score(centers),'single':physical_score(select(gap[:,:1].sign())),
                 'transport':physical_score(select(pred[:,0,1:].mean(1,keepdim=True).sign())),
                 'common_oracle':physical_score(select(average[:,None].sign())),
                 'each_oracle':physical_score(select(gap.sign())),
                 'opposite_oracle':physical_score(select(-gap.sign()))}
        mean_error=(energy(lo-y)+energy(hi-y)).double()/2
        material=gap.abs()>.01*mean_error
        material_pair=material[:,:1]&material[:,1:]
        out[name]=dict(ids=ids.tolist(),options=k,metrics=modes,common=common(torch.zeros(k-1,dtype=torch.long),ix[1:]),
                       mixed=((gap.amin(1)<0)&(gap.amax(1)>0)).tolist(),
                       physical=physics,shared_value=average.abs().tolist(),
                       separate_value=gap[:,1:].abs().mean(1).tolist(),
                       candidate_energy=mean_error[:,1:].mean(1).tolist(),
                       material_pairs=material_pair.sum(1).tolist(),
                       material_flips=(material_pair&(gap[:,:1]*gap[:,1:]<0)).sum(1).tolist(),
                       mean_energy=mean_error.mean(1).tolist())
    (HERE/f'history-action-flip-{task}.json').write_text(json.dumps(out,allow_nan=False))
    print(task,list(out),flush=True)


if __name__=='__main__':
    torch.set_num_threads(2)
    for task in sys.argv[1:]:
        run(task)
