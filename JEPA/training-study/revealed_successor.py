"""What can a second logged frame teach about an earlier state after its first successor is revealed?"""
import json
import numpy as np
import torch
from torch.nn.functional import normalize

from action_gradient_transfer import summarize
from action_plane_summary import summarize as accuracy
from method_pilot import HERE, model_for
from witness_switch import pair_metrics


def run(task):
    first = 'aligned-natural' if task=='reacher' else 'choice-branches'
    follow = 'aligned-follow' if task=='reacher' else 'motion-follow'
    with np.load(HERE/f'{first}-{task}.npz') as f, np.load(HERE/f'{follow}-{task}.npz') as s:
        np.testing.assert_array_equal(f['ids'],s['ids'])
        ids=f['ids'].tolist()
        h,prev,opts,y1=[torch.from_numpy(f[key]) for key in ('pre','prefix','branches','end')]
        y2,common = torch.from_numpy(s['end']),torch.from_numpy(s['action'])
        phys=s['dist']
    n,k,d=y1.shape
    m=model_for(task,opts.shape[-1]//5).eval().requires_grad_(False)
    with torch.no_grad():
        p=m.predict(h[:,:2],m.action_encoder(prev))[:,-1]
        e=p.double()-h[:,2].double()
        r=e.norm(dim=1,keepdim=True)
        u1=m.action_encoder(torch.cat((prev.repeat_interleave(k,0),opts.reshape(n*k,1,-1)),1))
        u2=m.action_encoder(torch.cat((prev[:,-1:].repeat_interleave(k,0),opts.reshape(n*k,1,-1),
                                       common.repeat_interleave(k,0)),1))
    histories=h[:,:2].repeat_interleave(k,0)
    y1f,y2f=y1.flatten(0,1),y2.flatten(0,1)
    def next_frame(pp,idx):
        return m.predict(torch.cat((histories[idx],pp[:,None]),1),u1[idx])[:,-1]
    def final_frame(pp,qq,idx):
        return m.predict(torch.cat((histories[idx,1:],pp[:,None],qq[:,None]),1),u2[idx])[:,-1]
    messages={key:[] for key in ('first','full','direct','via','revealed')}
    for ix in torch.arange(n*k).split(40):
        x=p[ix//k].detach().requires_grad_(True)
        q=next_frame(x,ix)
        end=final_frame(x,q,ix)
        loss=(end-y2f[ix]).square().sum()*.5
        grad=lambda obj,var:torch.autograd.grad(obj,var,retain_graph=True)[0]
        full=grad(loss,x)
        via=torch.autograd.grad(q,x,grad(loss,q),retain_graph=True)[0]
        direct=grad((final_frame(x,q.detach(),ix)-y2f[ix]).square().sum()*.5,x)
        torch.testing.assert_close(full,via+direct,rtol=1e-4,atol=2e-5)
        revealed=grad((final_frame(x,y1f[ix],ix)-y2f[ix]).square().sum()*.5,x)
        one=grad((q-y1f[ix]).square().sum()*.5,x)
        for key,val in zip(messages,(one,full,direct,via,revealed)):
            messages[key].append(val.detach())
    a={key:torch.cat(val).double().reshape(n,k,d) for key,val in messages.items()}
    radial=normalize(e,dim=1)
    def perpendicular(v,basis):
        return v-(v*basis).sum(1,keepdim=True)*basis
    measured=normalize(perpendicular(a['first'][:,0],radial),dim=1)
    def free(v):
        return perpendicular(perpendicular(v,radial),measured)
    query=free(a['full'][:,1:].mean(1))
    candidates={key:free(a[key][:,0]) for key in ('full','direct','via','revealed')}
    candidates.update(oracle=query,wrong=free(a['revealed'][:,0].roll(1,0)))
    def read(mid):
        pred1,pred2=[],[]
        for ix in torch.arange(n*k).split(48):
            old=mid[ix//k].float()
            q=next_frame(old,ix)
            pred1.append(q)
            pred2.append(final_frame(old,q,ix))
        return [torch.cat(arr).reshape(n,k,d).double() for arr in (pred1,pred2)]
    with torch.no_grad():
        def metrics(mid):
            q,end=read(mid)
            cost=(end[:,1:,None]-y2[:,None,1:].double()).square().mean(-1)
            return dict(first=(q[:,0]-y1[:,0].double()).square().mean(1),
                        late=(end[:,1:]-y2[:,1:].double()).square().mean((1,2)),
                        physical=[pair_metrics(cost.numpy(),phys[:,1:,1:])])
        base=metrics(p)
        record={'native':base}
        for key,v in candidates.items():
            t=normalize(v,dim=1)
            assert torch.allclose(t.norm(dim=1),torch.ones(n,dtype=t.dtype),atol=1e-8)
            torch.testing.assert_close((t*measured).sum(1),torch.zeros(n,dtype=t.dtype),atol=1e-8,rtol=0)
            mid=h[:,2].double()+e*np.cos(.05)-r*np.sin(.05)*t
            torch.testing.assert_close((mid-h[:,2].double()).norm(dim=1),r[:,0])
            record[key]=metrics(mid)
    table={}
    for ref in ('native','full','direct','via','wrong'):
        comp=accuracy({k:v['physical'] for k,v in record.items()},ref)
        table[ref]={k:{'late':summarize(record[ref]['late']-v['late'],base['late']),
                       'first':summarize(record[ref]['first']-v['first'],base['first']),
                       'physical':comp[k]} for k,v in record.items()}
    out={'ids':ids,'budget':.05,'table':table,
         'alignment':{key:summarize((normalize(v,dim=1)*query).sum(1)*r[:,0],query.norm(dim=1)*r[:,0])
                      for key,v in candidates.items()}}
    (HERE/f'revealed-successor-{task}.json').write_text(json.dumps(out,allow_nan=False))
    print(task,table['full']['revealed'],flush=True)


if __name__=='__main__':
    torch.set_num_threads(2)
    for task in ('cube','reacher','pusht','tworooms'):
        run(task)
