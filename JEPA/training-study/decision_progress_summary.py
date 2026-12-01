"""Paired comparisons for residual repair, logged supervision and head-only updates."""
import json
import numpy as np
from reference_credit_summary import HERE, read, scores
from virtual_call_summary import physical_starts


def paired(a,b,count):
    return physical_starts([dict(correct=a,count=count)],[dict(correct=b,count=count)])


def summarize(task):
    diagnostic = read('decision-path',task)
    rank = read('rank-witness',task)
    local = read('fractional-progress',task)
    short = read('decision-path-pixels',task)
    ranked = read('rank-witness-pixels',task)
    assert all(short[k]==ranked[k] for k in ('train','forecast','seeds','physical'))
    assert not set(short['train']).intersection(short['physical']+short['forecast'])
    runs = short['runs']|ranked['runs']
    out = dict(panels={},scratch={})
    for panel,d in diagnostic.items():
        n,t=d['count'],d['totals']
        r=rank['panels'][panel]
        assert local['test'][panel]==d['ids']==r['ids'] and n==r['count']
        out['panels'][panel]=q=dict(valid_starts=sum(k>0 for k in n),comparisons=sum(n),
            accuracy={k:100*sum(t[k])/sum(n) for k in ('initial','one','both','sync','equal_length')})
        q['sync_minus_one']=paired(t['sync'],t['one'],n)
        q['sync_minus_distance']=paired(t['sync'],t['equal_length'],n)
        q['calibrated_minus_native']=paired(r['arms']['log']['hits'],r['base'],n)
        for arm in ('ordinary','fraction','distance','log_error','shuffled'):
            rows = [v['arms'][arm][panel] for v in local['splits']]
            ordinary = [v['arms']['ordinary'][panel] for v in local['splits']]
            for v in local['splits']:
                assert set(v['fit']).isdisjoint(v['cal']+d['ids']) and set(v['cal']).isdisjoint(d['ids'])
            q[arm]=dict(vs_ordinary=physical_starts([v['score'] for v in rows],[v['score'] for v in ordinary]),
                        spread=float(np.mean([v['spread'] for v in rows])),
                        progress=float(np.mean([v['mean'] for v in rows])),
                        contrast_ratio=np.mean([v['contrast'] for v in rows])/np.mean([v['contrast'] for v in ordinary]))
    out['fit_max_deviation']=max(v['fit_max_deviation'] for v in local['splits'])
    out['max_rms_deviation']=max(abs(r['cal_rms_ratio']-1) for v in local['splits'] for r in v['arms'].values())
    mask = np.array(diagnostic['twelve']['count'])>0
    assert short['physical']==diagnostic['twelve']['ids']
    for mode,control in [('boundary','two_step'),('switch','two_step'),('rank','two_step'),('rank','rank_shuffle')]:
        out['scratch'][mode+'-'+control]=scores([v['physical'] for v in runs[mode]],
                                               [v['physical'] for v in runs[control]],mask)
    return out


if __name__=='__main__':
    out={t:summarize(t) for t in ('reacher','pusht','cube','tworooms')}
    for t,d in out.items():
        p=d['panels']['twelve']
        print(t,p['valid_starts'],p['sync_minus_one'],p['sync_minus_distance'],
              {k:round(p[k]['vs_ordinary']['pp'],3) for k in ('fraction','distance','log_error','shuffled')},
              {k:round(v['pp'],2) for k,v in d['scratch'].items()})
    (HERE/'decision-progress-summary.json').write_text(json.dumps(out,allow_nan=False))
