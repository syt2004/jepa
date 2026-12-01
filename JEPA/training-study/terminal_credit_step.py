"""Move the same middle latent equal distances and score untouched action branches."""
import json
import sys
import numpy as np
import torch
from shared_terminal_credit import guaranteed, pullbacks
from trace_offset import test_sets
from method_pilot import HERE,model_for


def contrast(base, ordinary, other):
    # Common denominator is pre-intervention endpoint loss, shared by every arm.
    gen = np.random.default_rng(3152)
    n=len(base)
    w=gen.multinomial(n,np.full(n,1/n),5000)
    diff=ordinary-other
    ci=np.quantile(100*(w@diff)/(w@base),[.025,.975])
    return [100*diff.sum()/base.sum(),*ci.tolist()]


def run(task,robust=False):
    _,h,pre,cmd,y,_=test_sets(task,set())['shared']
    m=model_for(task,cmd.shape[-1]//5).eval().requires_grad_(False)
    n,k=cmd.shape[:2]
    assert k>=4
    # Each action appears once as factual and once as alternative per start.
    gen=torch.Generator().manual_seed(7130)
    seq=torch.stack([torch.randperm(k,generator=gen) for _ in h])
    alt=seq.roll(-1,1)
    result={}
    for l in range(0,n,8):
        block=slice(l,l+8)
        hb,ab,cb,yb=h[block],pre[block],cmd[block],y[block]
        f,b=seq[block],alt[block]
        ix=torch.arange(len(hb))[:,None]
        with torch.no_grad():
            mid=m.predict(hb[:,:2],m.action_encoder(ab))[:,-1]
        length=.1*(mid-hb[:,2]).norm(dim=-1)[:,None,None]
        if robust:
            g,c=pullbacks(m,hb[:,:2],ab,mid,hb[:,2],cb,yb,True,common_residual=True)
            first,second=g[ix,f],c[ix,f,b]
            picked=guaranteed(first,second)
            variants={'base':torch.zeros_like(first),'ordinary':first,'guaranteed':picked,
                      'average':.5*(first+second),'exchanged':guaranteed(first,second.roll(1,0))}
        else:
            g,c,plain=pullbacks(m,hb[:,:2],ab,mid,hb[:,2],cb,yb,True,True)
            g=g[ix,f]
            variants={'base':torch.zeros_like(g),'ordinary':g,'transport':g+c[ix,f,b],'copy_label':g+plain[ix,f,b]}
        ixk=torch.arange(k)[None,None,:].expand(len(hb),k,k)
        keep=ixk[(ixk!=f[:,:,None])&(ixk!=b[:,:,None])].reshape(len(hb),k,k-2)
        options=cb[ix[:,:,None],keep].reshape(-1,k-2,cb.shape[-1])
        goal=yb[ix[:,:,None],keep]
        for name,direction in variants.items():
            offset=torch.nn.functional.normalize(direction,dim=-1).float()*length
            corrected=mid[:,None]-offset
            ctx=torch.cat((hb[:,:2].repeat_interleave(k,0),corrected.flatten(0,1)[:,None]),1)
            prefix=ab.repeat_interleave(k*(k-2),0)
            raw=torch.cat((prefix,options.flatten(0,1)[:,None]),1)
            with torch.no_grad():
                end=m.predict(ctx.repeat_interleave(k-2,0),m.action_encoder(raw))[:,-1].reshape_as(goal)
            error=(end.double()-goal.double()).square().mean((1,2,3)).numpy()
            result.setdefault(name,[]).append(error)
    result={k:np.concatenate(v) for k,v in result.items()}
    candidate='guaranteed' if robust else 'transport'
    report={k:contrast(result['base'],v,result[candidate]) for k,v in result.items()}
    filename=f'terminal-credit-step-guaranteed-{task}.json' if robust else f'terminal-credit-step-{task}.json'
    (HERE/filename).write_text(json.dumps(report,allow_nan=False))
    print(task,report,flush=True)


if __name__=='__main__':
    torch.set_num_threads(2)
    for task in (s for s in sys.argv[1:] if s!='--robust'):
        run(task,'--robust' in sys.argv)
