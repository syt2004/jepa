"""Paired finite-angle tests and rollout tests on untouched training episodes."""
import json

import numpy as np

from assignment_odds_summary import HERE,read
from reference_credit_summary import scores


def ratio(gain,scale):
    gain,scale=map(np.asarray,(gain,scale))
    assert gain.shape==scale.shape and gain.ndim==1 and scale.sum()>0
    draws=np.random.default_rng(311).integers(len(scale),size=(4000,len(scale)))
    return [100*gain.sum()/scale.sum(),
            *np.percentile(100*gain[draws].sum(1)/scale[draws].sum(1),[2.5,97.5]).tolist()]


def audit(task):
    doc=read('turn-credit',task)
    out={}
    for panel,row in doc.items():
        assert row['valid']==len(row['ids'])
        a,b=row['two_step'],row['turn']
        cols={key:ratio(np.array(a[key])-b[key],row['original_error']) for key in ('same','other') if key in a}
        out[panel]=dict(risk_savings=cols,n=len(row['ids']),flip=np.mean(row['switch_fraction']),
                        angle=np.median(row['angle_degrees']),native_accuracy=np.mean(a['agreement']),
                        controls={k:np.mean(row[k]['agreement']) for k in
                                  ('turn','chord_only','center_only','foreign_target','other_action_target','farthest_target') if k in row},
                        maximum=ratio(a['same'],row['original_error']))
    return out


def early_progress(task):
    seeds=read('turn-credit-early',task)
    result={}
    for step in ('0','8','24','48'):
        rows=[seq[step] for seq in seeds.values()]
        assert all(row['ids']==rows[0]['ids'] for row in rows)
        result[step]=dict(native_accuracy=np.mean([s['two_step']['agreement'] for s in rows]),
                          turn_accuracy=np.mean([s['turn']['agreement'] for s in rows]),
                          episode_count=len(rows[0]['ids']),
                          individual_seeds=[ratio(np.array(s['two_step']['same'])-s['turn']['same'],
                                                   s['original_error'])[0] for s in rows])
    return result


def scratch(task):
    doc=read('turn-credit-pixels',task)
    controls=read('assignment-pixels',task)
    assert all(doc[k]==controls[k] for k in ('train','seeds','old','new','steps'))
    assert set(doc['forecast_ids']).isdisjoint(doc['train'])
    runs=doc['runs']
    for a,b in zip(runs['two_step'],controls['runs']['two_step']):
        for p in ('old','new'):
            for k in a[p]:
                if k=='regret':
                    np.testing.assert_allclose(a[p][k],b[p][k],atol=1e-10,rtol=0)
                else:
                    np.testing.assert_array_equal(a[p][k],b[p][k])
    out={}
    for name in ('two_step','shuffle','erase'):
        a,b=runs['turn'],runs[name]
        panels={p:scores([s[p] for s in a],[s[p] for s in b]) for p in ('old','new')}
        fa,fb=[np.array([s['forecast'] for s in group]) for group in (a,b)]
        # The learned coordinates differ. Normalize each model by its own held target variation.
        def loss(table):
            return table[...,0].sum(-1)/table[...,1].sum(-1)
        estimate=100*(1-loss(fa).mean()/loss(fb).mean())
        rng=np.random.default_rng(13747)
        seeds=rng.integers(len(a),size=(4000,len(a),1))
        poses=rng.integers(fa.shape[1],size=(4000,1,fa.shape[1]))
        reps=100*(1-loss(fa[seeds,poses]).mean(1)/loss(fb[seeds,poses]).mean(1))
        out[name]=dict(panels=panels,scaled_forecast_gain=[estimate,*np.percentile(reps,[2.5,97.5])])
    out['median_gradient_change']=np.median([s['gradient_change'] for s in runs['turn']])
    return out


if __name__=='__main__':
    result={}
    for t in ('reacher','pusht','cube','tworooms'):
        a,s=audit(t),scratch(t)
        result[t]=dict(audit=a,scratch=s,early=early_progress(t))
        print(t,a,'physical',[(c,[(p,round(item['pp'],2),np.round(item['interval'],2).tolist())
                 for p,item in s[c]['panels'].items()]) for c in ('two_step','shuffle','erase')],
              'forecast',np.round(s['two_step']['scaled_forecast_gain'],2),'gradient',s['median_gradient_change'])
    (HERE/'turn-credit-summary.json').write_text(json.dumps(result,allow_nan=False))
