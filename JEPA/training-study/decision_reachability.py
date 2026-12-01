"""Physical decision reachability on an equal-error sphere, and a single-goal training witness."""
import itertools
import json
import numpy as np
import torch
from torch.nn.functional import normalize

from action_plane_summary import summarize
from method_pilot import HERE, model_for
from middle_gradient_remainder import read
from trace_offset import test_sets
from witness_switch import pair_metrics


def closest(normals, offsets):
    """Minimum Euclidean norm satisfying small systems N d >= b, checked by KKT enumeration."""
    length = normals.norm(dim=2).clamp_min(1e-18)
    w = normals / length[:,:,None]
    b = offsets / length
    n,k,d = w.shape
    answer = w.new_zeros(n,d)
    best = torch.where((b<=0).all(1),torch.zeros_like(b[:,0]),torch.inf)
    gram = w @ w.transpose(1,2)
    for size in range(1,k+1):
        for subset in itertools.combinations(range(k),size):
            ix = list(subset)
            sub = gram[:,ix][:,:,ix]
            coef,info = torch.linalg.solve_ex(sub,b[:,ix,None])
            coef = coef[:,:,0]
            valid = (info==0) & (coef>=-1e-9).all(1)
            effect = (gram[:,:,ix]@coef[:,:,None])[:,:,0]
            valid &= (effect+1e-8*(1+b.abs())>=b).all(1)
            step = (coef[:,None]@w[:,ix])[:,0]
            norm = step.norm(dim=1)
            use = valid & (norm<best)
            answer[use],best[use] = step[use],norm[use]
    return answer,best


def evaluate(task):
    grids = test_sets(task,set())
    m = model_for(task,grids['natural'][3].shape[-1]//5).eval().requires_grad_(False)
    out = {}
    for tag,(ids,h,prev,act,y,physical) in grids.items():
        # Use the same six menu positions everywhere. Position zero is the sole revealed outcome.
        act,y,physical=act[:,:6],y[:,:6],physical[:,:6,:6]
        n,k,d = y.shape
        with torch.no_grad():
            p = m.predict(h[:,:2],m.action_encoder(prev))[:,-1]
            e = p.double()-h[:,2].double()
            radius = e.norm(dim=1)
            normal = normalize(e,dim=1)
            commands = torch.cat((prev.repeat_interleave(k,0),act.reshape(-1,1,act.shape[-1])),1)
            enc = m.action_encoder(commands).reshape(n,k,3,-1)
        def forecast(starts,choices,mid):
            return torch.cat([read(m,h[starts[ix],:2],enc[starts[ix],choices[ix]],mid[ix].float())
                              for ix in torch.arange(len(starts)).split(40)])
        si = torch.arange(n).repeat_interleave(k)
        ai = torch.arange(k).repeat(n)
        point = p[si].detach().requires_grad_(True)
        q = forecast(si,ai,point).reshape_as(y)
        costs = (q[:,:,None].double()-y[:,None].double()).square().mean(3)
        deriv = []
        for col in range(k):
            g, = torch.autograd.grad(costs[:,:,col].sum(),point,retain_graph=col<k-1)
            g = g.double().reshape_as(y)
            deriv.append(g-(g*normal[:,None]).sum(2,keepdim=True)*normal[:,None])
        jac = torch.stack(deriv,2)
        costs = costs.detach()
        # A tiny strict margin fixes ties in the linear system. No labels enter this scale.
        eps = 1e-5*(costs.amax(1)-costs.amin(1)).mean(1)+1e-10
        margin = costs[:,1:,0]-costs[:,:1,0]
        slopes = jac[:,1:,0]-jac[:,:1,0]
        witness,required = closest(slopes,eps[:,None]-margin)
        # Independent evaluation excludes the factual action both as a candidate and as a goal.
        matrix = costs[:,1:,1:].numpy()
        native = pair_metrics(matrix,physical[:,1:,1:])
        i,j,g,l = np.array([(i,j,g,l) for i,j in itertools.combinations(range(1,k),2)
                            for g,l in itertools.combinations([x for x in range(1,k) if x not in (i,j)],2)]).T
        def difference(v):
            return np.stack((v[:,j,g]-v[:,i,g],v[:,j,l]-v[:,i,l]),-1)
        truth = difference(physical)
        valid = (truth.prod(-1)<0)&(np.abs(truth).min(-1)>.01)
        base = difference(costs.numpy())
        good = (base*truth>0).all(-1)
        starts,rows = np.nonzero(valid & ~good)
        ix = torch.as_tensor(starts)
        first,second = torch.as_tensor(i[rows]),torch.as_tensor(j[rows])
        goals = torch.as_tensor(np.stack((g[rows],l[rows]),1))
        sign = torch.from_numpy(np.sign(truth[starts,rows])).double()
        N = sign[:,:,None]*(jac[ix[:,None],second[:,None],goals]-jac[ix[:,None],first[:,None],goals])
        b = eps[ix,None]-sign*torch.from_numpy(base[starts,rows])
        direction,size = closest(N,b)
        record = dict(ids=ids, eligible=int(valid.sum()),initial_wrong=len(rows),budget={})
        for angle in (.05,.2):
            limit = angle*radius
            def move(s,v):
                a = v.norm(dim=1)/radius[s].clamp_min(1e-18)
                return h[s,2].double()+e[s]*a.cos()[:,None]+normalize(v,dim=1)*(radius[s]*a.sin())[:,None]
            # Use a 10% overshoot, capped at the same radius, to check real nonlinear predictions.
            def permitted(v,length,cap):
                return torch.where((length<=cap)[:,None],normalize(v,dim=1)*torch.minimum(1.1*length,cap)[:,None],0.)
            feasible = size<=limit[ix]
            exact = torch.zeros(len(ix),dtype=torch.bool)
            with torch.no_grad():
                if feasible.any():
                    s = ix[feasible]
                    mid = move(s,permitted(direction[feasible],size[feasible],limit[s]))
                    a,bp = forecast(s,first[feasible],mid),forecast(s,second[feasible],mid)
                    targets = y[s[:,None],goals[feasible]].double()
                    gaps = (bp[:,None].double()-targets).square().mean(2)-(a[:,None].double()-targets).square().mean(2)
                    exact[feasible] = (gaps*sign[feasible]>0).all(1)
                v = permitted(witness,required,limit)
                length = v.norm(dim=1,keepdim=True)
                donor = witness.roll(1,0)
                gen = torch.Generator().manual_seed(117)
                donor = torch.where(donor.norm(dim=1,keepdim=True)>1e-12,donor,
                                    torch.randn(donor.shape,dtype=donor.dtype,generator=gen))
                donor = normalize(donor-(donor*normal).sum(1,keepdim=True)*normal,dim=1)
                adjustments = dict(witness=v, ordinary=-normalize(jac[:,0,0],dim=1)*length,
                                   wrong=donor*length)
                scored = {'native':[native]}
                for name,vec in adjustments.items():
                    torch.testing.assert_close(vec.norm(dim=1),length[:,0],atol=1e-8,rtol=1e-7)
                    mid = move(torch.arange(n),vec)
                    torch.testing.assert_close((mid-h[:,2].double()).norm(dim=1),radius)
                    pred = forecast(si,ai,mid[si]).double().reshape_as(y)
                    score = (pred[:,1:,None]-y[:,None,1:].double()).square().mean(3)
                    scored[name]=[pair_metrics(score.numpy(),physical[:,1:,1:])]
                record['budget'][str(angle)] = dict(linear=int(feasible.sum()),exact=int(exact.sum()),
                    witness_moves=int((length[:,0]>1e-10).sum()), witness_wrong=int((margin<0).any(1).sum()),
                    scores=summarize(scored,'native'),vs_ordinary=summarize(scored,'ordinary')['witness'])
        out[tag]=record
    (HERE/f'decision-reachability-{task}.json').write_text(json.dumps(out,allow_nan=False))
    print(task,out['natural']['initial_wrong'],out['natural']['budget']['0.05'],flush=True)


if __name__=='__main__':
    torch.set_num_threads(2)
    for task in ('cube','reacher','pusht','tworooms'):
        evaluate(task)
