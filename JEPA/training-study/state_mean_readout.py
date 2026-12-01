"""Can visible coordinates reconstruct the lost scalar, and does revealing the true scalar help?"""
import json
import sys

import numpy as np
import torch

from action_plane_summary import summarize
from forecast_rotation import branch,training_data
from method_pilot import HERE,SEEDS,model_for
from prefix_news_probe import ratios
from trace_offset import test_sets
from witness_switch import pair_metrics


def standardized(train,*others):
    mu = train.mean(0)
    sd = (train-mu).square().mean().sqrt().clamp_min(1e-10)
    return tuple((v-mu)/sd for v in (train,*others))


def ridge_series(x,y):
    mean_x,mean_y = x.mean(0),y.mean(0)
    left,s,right = torch.linalg.svd(x-mean_x,full_matrices=False)
    q = left.T@(y-mean_y)
    options = []
    for ratio in (1e-5,.001,.03,.3):
        w = (right.T*(s/(s.square()+ratio*s[0].square()).clamp_min(1e-20)))@q
        options.append((w,mean_y-mean_x@w))
    return options


def select(x,y,xval,yval):
    return min(ridge_series(x,y),key=lambda w:float((xval@w[0]+w[1]-yval).square().mean()))


def variables(model,h,pre,act,y,axis):
    # Each outcome is predicted from the same observed history, including the true middle token.
    z = h[:,2].double()
    p = branch(model,h,pre,act,h[:,2]).double()
    n,k,d = p.shape
    visible = lambda x:x-(x@axis)[:,None]*axis
    prior = h[:,1].double()
    history = torch.cat((visible(z),visible(z-prior)),-1)[:,None].expand(-1,k,-1)
    ac = act.double()
    scalar = (z@axis)[:,None,None].expand(-1,k,1)
    # The intercept scalar can change every endpoint together; its interaction can change their differences.
    extra = torch.cat((scalar,scalar*ac),-1)
    return p,y.double(),[history,p,ac],extra


@torch.no_grad()
def run(task):
    ids,z,u = training_data(task,set())
    panels = test_sets(task,set())
    assert all(set(ids).isdisjoint(v[0]) for v in panels.values())
    m = model_for(task,u.shape[-1]//5).eval().requires_grad_(False)
    d = z.shape[-1]
    axis = torch.ones(d,dtype=torch.double)/d**.5
    training = [variables(m,z[:,j:j+3],u[:,j:j+2],u[:,j+2:j+3],z[:,j+3:j+4],axis) for j in range(3)]
    pred,target,extra = [torch.cat([row[k] for row in training],1) for k in (0,1,3)]
    features = [torch.cat([row[2][k] for row in training],1) for k in range(3)]
    output = {}
    for tag,(held,h,pre,act,y,phys) in panels.items():
        pt,yt,xt,ut = variables(m,h,pre,act,y,axis)
        metrics,raw,action,recovery = {},{},{},[]
        for seed in SEEDS:
            perm = torch.randperm(len(z),generator=torch.Generator().manual_seed(seed))
            fit,val = perm[:80],perm[80:]
            # Separate probe using only the other coordinates of the very same real image.
            train_img, val_img, test_img = z[fit].flatten(0,1).double(),z[val].flatten(0,1).double(),h[:,2].double()
            def separate(x):
                b = (x@axis)[:,None]
                return x-b*axis,b
            x0,y0 = separate(train_img)
            x1,y1 = separate(val_img)
            x2,y2 = separate(test_img)
            w,b = select(x0,y0,x1,y1)
            recovery.append(((y2-x2@w-b).square()[:,0].numpy(),(y2-y0.mean()).square()[:,0].numpy()))
            sets = [standardized(v[fit].flatten(0,1),v[val].flatten(0,1),other.flatten(0,1)) for v,other in zip(features,xt)]
            xf,xv,xq = [torch.cat(col,1) for col in zip(*sets)]
            yf,yv = [(target[ix]-pred[ix]).flatten(0,1) for ix in (fit,val)]
            base,offset = select(xf,yf,xv,yv)
            fv = xv@base+offset
            fq = xq@base+offset
            estimates = {'visible':fq}
            moved = extra[fit,:,:1].roll(1,0)
            shuffled = torch.cat((moved,moved*features[2][fit]),-1)
            for key,supp in [('mean',extra[fit]),('wrong_episode',shuffled)]:
                ef,ev,eq = standardized(supp.flatten(0,1),extra[val].flatten(0,1),ut.flatten(0,1))
                # Remove the visible part of the extra features using training data alone.
                cw,cb = select(xf,ef,xv,ev)
                ef,ev,eq = [v-x@cw-cb for v,x in ((ef,xf),(ev,xv),(eq,xq))]
                choices = [(None,float((fv-yv).square().mean()))]
                for w,b in ridge_series(ef,yf-(xf@base+offset)):
                    choices.append(((w,b),float((fv+ev@w+b-yv).square().mean())))
                best = min(choices,key=lambda v:v[1])[0]
                estimates[key] = fq if best is None else fq+eq@best[0]+best[1]
            for key,v in estimates.items():
                yp = pt+v.reshape_as(pt)
                err = yp-yt
                raw.setdefault(key,[]).append(err.square().mean((1,2)).numpy())
                action.setdefault(key,[]).append((err-err.mean(1,keepdim=True)).square().mean((1,2)).numpy())
                score = (yp[:,:,None]-yt[:,None]).square().mean(-1).numpy()
                metrics.setdefault(key,[]).append(pair_metrics(score,phys))
        err0,den0 = [np.mean(arr,axis=0) for arr in zip(*recovery)]
        out = {'ids':held,'recovered_pct':ratios(100*(den0-err0),den0),
               'physical':{ref:summarize(metrics,ref)['mean'] for ref in ('visible','wrong_episode')}}
        for label,data in [('endpoint',raw),('action',action)]:
            mean = {k:np.mean(v,axis=0) for k,v in data.items()}
            out[label] = {ref:ratios(100*(mean[ref]-mean['mean']),mean['visible']) for ref in ('visible','wrong_episode')}
        output[tag] = out
    (HERE/f'state-mean-readout-{task}.json').write_text(json.dumps(output,allow_nan=False))
    print(task,output['shared']['recovered_pct'],output['shared']['action']['visible'],flush=True)


if __name__=='__main__':
    torch.set_num_threads(2)
    for task in sys.argv[1:]:
        run(task)
