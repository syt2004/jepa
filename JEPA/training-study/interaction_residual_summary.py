"""Report paired fixed-seed comparisons, retaining primary and reserve PushT starts."""
import json
from pathlib import Path

import numpy as np

HERE=Path(__file__).resolve().parent
SEEDS=(117,941,2027)
MODES=('ordinary','replicated_prefix','replicated_prefix_foreign','replicated','replicated_foreign',
       'causal','causal_foreign','mixed','foreign')


def bootstrap(n):
    return np.random.default_rng(86191).multinomial(n,np.full(n,1/n),6000)


def interval(estimate,samples):
    return [round(float(x),3) for x in [estimate,*np.nanquantile(samples,[.025,.975])]]


def gain(a,b,w):
    return interval(100*(1-a.sum()/b.sum()),100*(1-(w@a)/(w@b)))


def pixels(task,reserve):
    rates,by_seed,audits={},{},{}
    ids=None
    for mode in MODES:
        raw=[]
        aggregate=[]
        for seed in SEEDS:
            if task=='pusht':
                arm=mode if mode=='ordinary' else 'interaction_'+mode
                f=HERE/f'predictable-motion-spatial-384-{seed}-{arm}.json'
            elif mode=='ordinary':
                f=HERE/f'shared-goal-pixels-{task}-{seed}-ordinary.json'
            else:
                f=HERE/f'interaction-residual-{task}-{seed}-{mode}.json'
            d=json.loads(f.read_bytes())
            if d.get('audit'):
                aggregate.append(np.array(d['audit']).mean(0))
            r=(d['results']['5'] if task=='pusht' else d['scores'])['rollout']
            ix=slice(32,None) if reserve else slice(0,32) if task=='pusht' else slice(None)
            local=d['test'][ix]
            assert ids is None or ids==local
            ids=local
            raw.append(np.array([r['correct'][ix],r['trials'][ix]],float))
        if aggregate:
            a,b=np.mean(aggregate,axis=0)
            audits[mode]=round(100*(1-a/b),3)
        c=np.stack(raw)
        rates[mode]=c.mean(0)
        by_seed[mode]=(100*c[:,0].sum(1)/c[:,1].sum(1)).round(3).tolist()
    w=bootstrap(len(ids))
    def compare(a,b):
        hits,n=rates[a]
        control,other=rates[b]
        np.testing.assert_array_equal(n,other)
        denom=w@n
        d=hits-control
        return interval(100*d.sum()/n.sum(),100*(w@d)/np.where(denom,denom,np.nan))
    return dict(starts=len(ids), per_seed=by_seed, training_bias_gain=audits,
                rate={k:round(100*v[0].sum()/v[1].sum(),3) for k,v in rates.items()},
                comparisons={a+'-'+b:compare(a,b) for a,b in [('replicated_prefix','ordinary'),('replicated_prefix','replicated_prefix_foreign'),
                ('replicated','ordinary'),('replicated','replicated_foreign'),
                ('mixed','foreign'),('causal','causal_foreign'),('replicated','causal')]})


def native(task):
    results=json.loads((HERE/f'interaction-residual-native-{task}.json').read_bytes())
    out={}
    for k,row in results['panels'].items():
        w=bootstrap(len(row['ids']))
        def data(key,v):
            return np.array(row[key][v])
        report={'middle_gain':gain(data('error_prediction','model'),data('error_prediction','mean'),w)}
        for mode in ('realized','past'):
            dot,power=[data(mode+'_line',s) for s in ('dot','power')]
            report[mode]=dict(gain=gain(data(mode+'_mixed','error'),data(mode+'_base','error'),w),
                              best_test_scale=interval(dot.sum()/power.sum(),(w@dot)/(w@power)),
                              oracle_nonnegative_gain=round(float(100*max(0.,dot.sum())**2/
                              (power.sum()*data(mode+'_base','error').sum())),4))
        out[k]=report
        for mode in ('reader_past','reader_realized'):
            report[mode]=gain(data(mode,'error'),data('native','error'),w)
            correct=data(mode,'correct')-data('native','correct')
            trials=data('native','trials')
            report[mode+'_choices']=interval(100*correct.sum()/trials.sum(),100*(w@correct)/(w@trials))
    logs=results['single_log']
    w=bootstrap(len(logs['ids']))
    out['single_log']={s:gain(np.array(logs[s]['mixed']),np.array(logs[s]['base']),w) for s in ('realized','past')}
    return out


if __name__=='__main__':
    results={}
    for t in ('reacher','pusht','cube','tworooms'):
        results[t]=dict(pixel=pixels(t,False),native=native(t))
        if t=='pusht':
            results[t]['reserve']=pixels(t,True)
        print(t,results[t]['pixel']['comparisons'],flush=True)
    (HERE/'interaction-residual-summary.json').write_text(json.dumps(results,indent=2,allow_nan=False))
