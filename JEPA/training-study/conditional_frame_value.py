"""Can an independent readout obtain extra predictive value from the actual middle frame?"""
import json
import sys
import torch
import numpy as np
from action_plane_summary import summarize
from forecast_rotation import training_data
from method_pilot import HERE,SEEDS,model_for
from prefix_news_probe import forecasts,ratios
from trace_offset import test_sets
from witness_switch import pair_metrics


@torch.no_grad()
def pack(m,h,pre,cmd,real,y):
    q,p,t,_=forecasts(m,h,pre,cmd,real)
    mid=m.predict(h[:,:2],m.action_encoder(pre))[:,-1]
    short=m.predict(h[:,1:2],m.action_encoder(pre[:,1:2]))[:,-1]
    k=cmd.shape[1]
    expand=lambda x:x[:,None].expand(-1,k,-1)
    return {**{name:expand(value).double() for name,value in {
        'h0':h[:,0],'h1':h[:,1],'pre':pre.flatten(1),'mid':mid,
        'real':real-mid,'short':short-mid}.items()},'action':cmd.double(),
        'p':p,'past_revision':p-q,'t':t,'y':y.double()}


def stack(rows):
    return {k:torch.cat([v[k] for v in rows],1) for k in rows[0]}


def kernels(fit,query):
    def kernel(name):
        xf=fit[name].flatten(0,1)
        mean=xf.mean(0)
        xc=xf-mean
        xq=query[name].flatten(0,1)-mean
        return (xq@xc.T)/xc.square().sum(1).mean().clamp_min(1e-20)
    action=kernel('action')
    base=sum(kernel(k) for k in ('h0','h1','pre','mid','p','past_revision'))+action
    return {'prefix':base,'other_prediction':base+(1+action)*kernel('short'),
            'real_frame':base+(1+action)*kernel('real')}


def subset(data,idx):
    return {k:v[idx] for k,v in data.items()}


def run(task):
    tests=test_sets(task,set())
    ids,z,u=training_data(task,set())
    assert all(set(ids).isdisjoint(p[0]) for p in tests.values())
    m=model_for(task,u.shape[-1]//5).requires_grad_(False).eval()
    logs=stack([pack(m,z[:,j:j+2],u[:,j:j+2],u[:,j+2:j+3],z[:,j+2],z[:,j+3:j+4]) for j in range(3)])
    panels={k:pack(m,h,pre,cmd,h[:,2],y) for k,(_,h,pre,cmd,y,_) in tests.items()}
    records={k:{} for k in tests}
    ranks={k:{} for k in tests}
    def record(tag,kind,val):
        feat=panels[tag]
        y=feat['y']
        err=(val-y).square().mean((1,2)).numpy()
        records[tag].setdefault(kind,[]).append(err)
        cost=(val[:,:,None]-y[:,None]).square().mean(-1)
        ranks[tag].setdefault(kind,[]).append(pair_metrics(cost.numpy(),tests[tag][-1]))
    for seed in SEEDS:
        order=torch.randperm(len(z),generator=torch.Generator().manual_seed(seed))
        train=subset(logs,order[:80])
        valid=subset(logs,order[80:])
        design=kernels(train,train)
        cal=kernels(train,valid)
        held={k:kernels(train,v) for k,v in panels.items()}
        dy=(train['y']-train['p']).flatten(0,1)
        intercept=dy.mean(0)
        for kind,gram in design.items():
            eig,v=torch.linalg.eigh(gram)
            rhs=v.T@(dy-intercept)
            zero=torch.zeros_like(rhs)
            options=[(float((valid['y']-valid['p']).square().mean()),zero,torch.zeros_like(intercept))]
            for alpha in (.03,.3,3.,30.):
                w=v@(rhs/(eig.clamp_min(0)[:,None]+alpha*gram.diagonal().mean()))
                pred=cal[kind]@w+intercept
                mse=(pred-(valid['y']-valid['p']).flatten(0,1)).square().mean()
                options.append((float(mse),w,intercept))
            _,w,b=min(options,key=lambda x:x[0])
            for tag,v in panels.items():
                val=v['p']+(held[tag][kind]@w+b).reshape_as(v['p'])
                record(tag,kind,val)
        for tag,v in panels.items():
            record(tag,'native_true',v['t'])
            record(tag,'native_roll',v['p'])
    out={'train':ids.tolist(),'seeds':list(SEEDS),'panels':{}}
    for tag,sets in records.items():
        err={k:np.mean(v,axis=0) for k,v in sets.items()}
        base=err['native_roll']
        p=panels[tag]
        inputratio=p['real'].square().mean((1,2)).numpy()
        out['panels'][tag]={'ids':tests[tag][0],'middle_error_over_terminal_error':ratios(inputratio,base),
            'all_vs_roll':{k:ratios(100*(base-v),base) for k,v in err.items()},
            'extra_frame':{k:ratios(100*(v-err['real_frame']),base) for k,v in err.items()},
            'rank_vs_known':summarize(ranks[tag],'other_prediction')}
    (HERE/f'conditional-frame-value-{task}.json').write_text(json.dumps(out,allow_nan=False))
    v=out['panels']['shared']
    print(task,v['extra_frame']['prefix'],v['extra_frame']['other_prediction'],v['extra_frame']['native_true'],flush=True)


if __name__=='__main__':
    torch.set_num_threads(2)
    for name in sys.argv[1:]:
        run(name)
