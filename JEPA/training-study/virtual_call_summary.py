"""Keep the split and the replay start paired in each comparison."""
import json

import numpy as np

from assignment_odds_summary import HERE,read
from reference_credit_summary import scores


def error_gain(a,b):
    a,b=np.asarray(a),np.asarray(b)
    rng=np.random.default_rng(23013)
    ix=rng.integers(a.shape[1],size=(4000,1,a.shape[1]))
    # Overlapping calibration splits use the same held starts; bootstrap starts only.
    seeds=np.arange(a.shape[0])[None,:,None]
    samples=100*(1-a[seeds,ix].mean((1,2))/b[seeds,ix].mean((1,2)))
    return [100*(1-a.mean()/b.mean()),*np.percentile(samples,[2.5,97.5])]


def physical_starts(a,b):
    hits=np.asarray([v['correct'] for v in a])-np.asarray([v['correct'] for v in b])
    count=np.asarray([v['count'] for v in a])
    np.testing.assert_array_equal(count,np.asarray([v['count'] for v in b]))
    dx=hits.mean(0)
    count=count.mean(0)
    draws=np.random.default_rng(1901).integers(len(dx),size=(4000,len(dx)))
    reps=100*dx[draws].sum(1)/count[draws].sum(1)
    return dict(pp=100*dx.sum()/count.sum(),interval=np.percentile(reps,[2.5,97.5]).tolist())


def study(task):
    v=read('virtual-calls',task)
    tr=read('virtual-calls-transfer',task)
    assert v['ids']==tr['ids']
    result={}
    for doc,chosen,controls in [(v,'merged',['ordinary','opposite','reader','virtual']),
                                (tr,'transfer',['ordinary','wrong','all_data','validation'])]:
        assert all(x['fit']==y['fit'] and x['cal']==y['cal']
                   for x,y in zip(v['splits'],doc['splits']))
        matches={p:{} for p in doc['ids']}
        for panel,m in matches.items():
            rows=[s['panels'][panel] for s in doc['splits']]
            for c in controls:
                m[c]=error_gain([r[chosen]['matched'] for r in rows],[r[c]['matched'] for r in rows])
            if chosen=='merged':
                m['fidelity']=error_gain([r['merged']['fidelity'] for r in rows],
                                         [r['ordinary']['fidelity'] for r in rows])
                m['virtual_vs_ordinary']=error_gain([r['virtual']['matched'] for r in rows],
                                                    [r['ordinary']['matched'] for r in rows])
            else:
                m['physical_vs_all']=physical_starts([r[chosen]['score'] for r in rows],
                                            [r['all_data']['score'] for r in rows])
        result[chosen]=matches
    result['mix']=[s['calibration']['weight'] for s in tr['splits']]
    result['wrong_mix']=[s['calibration']['wrong_weight'] for s in tr['splits']]
    result['max_rms_deviation']=max(abs(r-1) for s in tr['splits']
                                      for r in s['calibration']['relative_rms'].values())
    return result


def training(task):
    left,right=read('virtual-call-pixels',task),read('virtual-call-descent-pixels',task)
    assert all(left[k]==right[k] for k in ('train','forecast','physical','seeds','steps'))
    assert set(left['train']).isdisjoint(left['forecast']+left['physical'])
    runs=left['runs']|right['runs']
    result={}
    for tag,controls in [('merged',('two_step','reverse','reader')),('transfer',('two_step','wrong','reader'))]:
        result[tag]={}
        for c in controls:
            sa,sb=runs[tag],runs[c]
            result[tag][c]=item={'physical':scores([s['physical'] for s in sa],[s['physical'] for s in sb])}
            fa,fb=[np.array([s['forecast'] for s in group]) for group in (sa,sb)]
            rng=np.random.default_rng(3187)
            seeds=rng.integers(len(sa),size=(4000,len(sa),1))
            ix=rng.integers(fa.shape[1],size=(4000,1,fa.shape[1]))
            def ratio(x):
                return x[...,0].sum(-1)/x[...,1].sum(-1)
            rep=100*(1-ratio(fa[seeds,ix]).mean(1)/ratio(fb[seeds,ix]).mean(1))
            item['forecast_gain']=[100*(1-ratio(fa).mean()/ratio(fb).mean()),*np.percentile(rep,[2.5,97.5])]
    result['mean_alpha']={k:np.mean([s['alpha'] for s in rr]) for k,rr in runs.items()}
    return result


def capacity(task):
    splits=read('role-span',task)
    result={}
    for panel in ('eight','twelve'):
        rows=[s[panel] for s in splits]
        oracle={k:np.mean([r['oracle'][k] for r in rows]) for k in ('tied','one','untied')}
        assert all(r['oracle']['tied']<=r['oracle']['one']+1e-7 and
                   r['oracle']['one']<=r['oracle']['untied']+1e-7 for r in rows)
        result[panel]=dict(oracle=oracle)
        for name in ('one','untied'):
            result[panel][name]={}
            for c in ('tied','three_tied','wrong'):
                result[panel][name][c]=dict(error_gain=error_gain([r[name] for r in rows],[r[c] for r in rows]),
                    physical=physical_starts([r['score'][name] for r in rows],[r['score'][c] for r in rows]))
    return result


if __name__=='__main__':
    out={}
    for t in ('reacher','pusht','cube','tworooms'):
        d,s=study(t),training(t)
        out[t]=dict(deployed=d,scratch=s,capacity=capacity(t))
        print(t,'weights',np.round(d['mix'],2),'matched',round(d['max_rms_deviation'],5))
        for p in ('eight','twelve'):
            print(p,'fidelity',np.round(d['merged'][p]['fidelity'],2),'transfer vs all and wrong',
                  np.round(d['transfer'][p]['all_data'],3),np.round(d['transfer'][p]['wrong'],3))
        for k in ('merged','transfer'):
            print(k,[(c,round(r['physical']['pp'],2),np.round(r['physical']['interval'],2).tolist(),
                      np.round(r['forecast_gain'],2).tolist()) for c,r in s[k].items()])
    (HERE/'virtual-call-summary.json').write_text(json.dumps(out,allow_nan=False))
