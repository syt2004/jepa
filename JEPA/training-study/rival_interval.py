"""Teach the executed action a goal ranking only when rival readings agree."""
import json
import sys
from itertools import combinations,product

import numpy as np
import torch
from history_chord import direction,dot,energy
from method_pilot import HERE,model_for
from witness_switch import pair_metrics


def distance(x,y):
    return torch.linalg.vector_norm(x-y,dim=-1)/x.shape[-1]**.5


def radial_loss(q,y,goals,alt1,alt2,mode,valid=None,width=None):
    # Inputs have shapes BxD, BxD, BxGxD and BxKxD, respectively.
    with torch.no_grad():
        a,b=(distance(v[:,:,None],goals[:,None]) for v in (alt1,alt2))
        lower,upper=torch.minimum(a,b),torch.maximum(a,b)
        if width is not None:
            lower,upper=lower-width[:,None],upper+width[:,None]
        if mode=='point':
            lower=upper=(a+b)/2
        target=distance(y[:,None],goals)[:,None]
        near,far=target<lower,target>upper
        if mode=='wrong':
            # Same number of labels at each goal and radius across the batch.
            near,far=near.roll(1,0),far.roll(1,0)
        if valid is not None:
            near,far=near&valid,far&valid
    rad=distance(q[:,None],goals.detach())[:,None]
    # Nearest feasible radii for "beat both rival readings" or "lose to both".
    miss=near*(rad-lower).clamp_min(0).square()+far*(upper-rad).clamp_min(0).square()
    return miss.flatten(1).amax(1).mean()


def training(model,h,a,middle,actual,y,q,mode):
    with torch.no_grad():
        # Commands from other examples provide competitors, never extra labels.
        arms=torch.stack([a[:,-1].roll(i,0) for i in (2,4,6)],1)
        b,k=arms.shape[:2]
        acts=torch.cat((a[:,None,:-1].expand(-1,k,-1,-1),arms[:,:,None]),2).flatten(0,1)
        def read(x):
            states=torch.cat((h,x[:,None]),1).repeat_interleave(k,0)
            return model.predict(states,acts)[:,-1].reshape(b,k,-1)
        imagined,observed=read(middle),read(actual)
        # Exclude the example's own endpoint. Offsets avoid the other
        # trajectory from the same reset pose in the PushT minibatch.
        valid=width=None
        if mode.startswith('local_'):
            # Each predicted third action is a query goal, not an outcome label.
            goals=(observed+imagined)/2
            valid=~torch.eye(k,dtype=torch.bool,device=q.device)[None]
            mode=mode.removeprefix('local_')
        else:
            offsets=torch.arange(2,b,2,device=q.device)
            query=torch.arange(b,device=q.device)
            source=(query[:,None]-offsets)%b
            goals=y[source]
            if mode in ('calibrated','foreign_width'):
                # Six calibration reset groups for each query/goal pair. Select
                # one factual command per group; a PushT pair shares a reset.
                donor=query[::2]
                factual=model.predict(torch.cat((h,actual[:,None]),1),a)[:,-1]
                radii=[distance(v[donor][None,None],goals[:,:,None]) for v in (q,factual,y)]
                one,two,exact=radii
                miss=torch.maximum(torch.minimum(one,two)-exact,exact-torch.maximum(one,two)).clamp_min(0)
                kept=(donor[None,None]//2!=query[:,None,None]//2)&(donor[None,None]//2!=source[:,:,None]//2)
                count=b//2-2
                rank=int(np.ceil(.75*(count+1)))
                width=miss.masked_fill(~kept,torch.inf).kthvalue(rank,dim=-1).values
                if mode=='foreign_width':
                    width=width.roll(2,0)
    return radial_loss(q,y,goals,imagined,observed,mode,valid,width)


def enumerate_scores(cost,physics,goals=None):
    # Enumerate one binary choice per action, shared over all evaluation goals.
    n,_,k,_=cost.shape
    bits=np.array(list(product((0,1),repeat=k)))
    total=np.zeros((len(bits),n))
    trials=np.zeros(n)
    goals=range(k) if goals is None else goals
    for i,j in combinations(range(k),2):
        pairs=list(combinations([x for x in goals if x not in (i,j)],2))
        if not pairs:
            continue
        g,h=np.array(pairs).T
        d=physics[:,j]-physics[:,i]
        valid=(d[:,g]*d[:,h]<0)&(np.minimum(abs(d[:,g]),abs(d[:,h]))>.01)
        trials+=valid.sum(1)
        for a,b in product((0,1),repeat=2):
            pred=cost[:,b,j]-cost[:,a,i]
            hit=(1+np.sign(d)*np.sign(pred))/2
            correct=(hit[:,g]*hit[:,h]*valid).sum(1)
            total[(bits[:,i]==a)&(bits[:,j]==b)]+=correct
    return bits,total,trials


@torch.no_grad()
def audit(task,stem):
    with np.load(HERE/f'{stem}-{task}.npz') as f:
        h,raw,opts,y=[torch.tensor(f[k]) for k in ('pre','prefix','branches','end')]
        ids,physics=f['ids'],f['dist']
    n,k,d=y.shape
    model=model_for(task,raw.shape[-1]//5).eval()
    actual=h[:,-1]
    h=h[:,:-1][:,-3:]
    p,axis,_=direction(model,h,model.action_encoder(raw[:,-h.shape[1]:]))
    b=p+(dot(actual-p,axis)/energy(axis).clamp_min(1e-12))[:,None]*axis
    actions=model.action_encoder(torch.cat((raw[:,-2:].repeat_interleave(k,0),opts.flatten(0,1)[:,None]),1))
    def read(s):
        hist=torch.cat((h[:,-2:],s[:,None]),1).repeat_interleave(k,0)
        return torch.cat([model.predict(v,a)[:,-1] for v,a in zip(hist.split(64),actions.split(64))]).reshape_as(y).double()
    lo,hi=read(b-axis),read(b+axis)
    preds=torch.stack((lo,hi),1)
    cost=(preds[:,:,:,None]-y[:,None,None]).square().mean(-1).numpy()
    perms,counts,t=enumerate_scores(cost,physics)
    def wrap(v):
        return {'trials':t.tolist(),'correct':v.tolist()}
    def select(sign):
        indices=sign.astype(int)@(2**np.arange(k-1,-1,-1))
        return wrap(counts[indices,np.arange(n)])
    transfers={key:{'correct':np.zeros(n),'trials':np.zeros(n)} for key in ('all','shared','random')}
    rng=np.random.default_rng(18021)
    for _ in range(4):
        order=rng.permutation(k)
        left,right=order[:k//2],order[k//2:]
        for train,test in ((left,right),(right,left)):
            _,fit,_=enumerate_scores(cost,physics,train)
            _,hold,tot=enumerate_scores(cost,physics,test)
            for key,limit in [('all',fit),('shared',fit[[0,-1]]),('random',np.zeros_like(fit))]:
                winners=limit==limit.max(0)
                evaluation=hold[[0,-1]] if key=='shared' else hold
                transfers[key]['correct']+=(evaluation*winners).sum(0)/winners.sum(0)
                transfers[key]['trials']+=tot
    transfers={k:{s:x.tolist() for s,x in v.items()} for k,v in transfers.items()}
    mse_sign=((hi-y).square().sum(-1)<(lo-y).square().sum(-1)).numpy()
    np.testing.assert_allclose(counts[0],pair_metrics(cost[:,0],physics)['correct'])
    np.testing.assert_allclose(counts[-1],pair_metrics(cost[:,1],physics)['correct'])
    ordinary=read(p)
    true=read(actual)
    def score(x):
        return pair_metrics((x[:,:,None]-y[:,None]).square().mean(-1).numpy(),physics)
    # Can the one-sided single-log comparison predict a genuine physical
    # preference? For a and b, use true endpoint of a and two readings for b.
    # Test goals are attained by third actions, kept disjoint from a,b.
    guess,reference=read(p),true
    c=lambda pred:(pred[:,:,None]-y[:,None]).square().mean(-1).numpy()
    cg,cr,cy=c(guess),c(reference),c(y)
    sizes={}
    for key in ('agreed','point','abstained','change_agreed','change_abstained','changed_rule','native_rule'):
        eligible=np.zeros(n); correct=np.zeros(n)
        for a in range(k):
            for r in range(k):
                if r==a:continue
                g=[v for v in range(k) if v not in (a,r)]
                l,u=np.minimum(cg[:,r,g],cr[:,r,g]),np.maximum(cg[:,r,g],cr[:,r,g])
                ref=cy[:,a,g]
                outside=(ref<l)|(ref>u)
                sign=np.sign((l+u)/2-ref)
                truth=physics[:,r,g]-physics[:,a,g]
                old=np.sign(cg[:,r,g]-cg[:,a,g])
                mask=np.abs(truth)>.01
                if key in ('agreed','change_agreed'):
                    mask &= outside
                if key in ('abstained','change_abstained'):
                    mask &= ~outside
                if key.startswith('change_'):
                    mask &= old!=sign
                if key=='changed_rule':
                    sign=np.where(outside,sign,old)
                if key=='native_rule':
                    sign=old
                eligible+=mask.sum(1); correct+=(((1+np.sign(truth)*sign)/2)*mask).sum(1)
        sizes[key]={'trials':eligible.tolist(),'correct':correct.tolist()}
    # Attribute label errors on exactly the comparisons that would change.
    pieces={s:[np.zeros(n),np.zeros(n)] for s in ('both_true','transport','truth_flips','truth_keeps','covered')}
    for a in range(k):
        for r in range(k):
            if r==a:continue
            g=[i for i in range(k) if i not in (a,r)]
            low,up=np.minimum(cg[:,r,g],cr[:,r,g]),np.maximum(cg[:,r,g],cr[:,r,g])
            anchor=cy[:,a,g]
            one=np.sign((low+up)/2-anchor)
            orig=np.sign(cg[:,r,g]-cg[:,a,g])
            truth=physics[:,r,g]-physics[:,a,g]
            mask=(np.abs(truth)>.01)&((anchor<low)|(anchor>up))&(orig!=one)
            bilateral=np.sign(cy[:,r,g]-anchor)
            projected=guess[:,r]+y[:,a]-guess[:,a]
            moved=(projected[:,None]-y[:,g]).square().mean(-1).numpy()
            common=np.sign(moved-anchor)
            for s,chosen,sel in [('both_true',bilateral,mask),('transport',common,mask),
                                  ('truth_flips',one,mask&(bilateral==one)),('truth_keeps',one,mask&(bilateral==orig))]:
                pieces[s][0]+=sel.sum(1)
                pieces[s][1]+=(((1+np.sign(truth)*chosen)/2)*sel).sum(1)
            pieces['covered'][0]+=mask.sum(1)
            pieces['covered'][1]+=(((cy[:,r,g]>=low)&(cy[:,r,g]<=up))&mask).sum(1)
    attr={s:{'trials':v[0].tolist(),'correct':v[1].tolist()} for s,v in pieces.items()}
    return dict(ids=ids.tolist(),k=k,ordinary=score(ordinary),true=score(true),random=wrap(counts.mean(0)),
                shared_best=wrap(np.maximum(counts[0],counts[-1])),each_best=wrap(counts.max(0)),
                mse=select(mse_sign),opposite=select(~mse_sign),rival=sizes,attribution=attr,held_goals=transfers)


if __name__=='__main__':
    torch.set_num_threads(2)
    for task in sys.argv[1:]:
        stems=('aligned-natural','aligned-actions-primary') if task=='reacher' else ('choice-branches','shared-actions-primary')
        out={s:audit(task,s) for s in stems}
        (HERE/f'rival-interval-audit-{task}.json').write_text(json.dumps(out,allow_nan=False))
        print(task,flush=True)
