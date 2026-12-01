"""Evaluate paired effects, resampling training seeds and physical starts."""
import json
from pathlib import Path

import numpy as np


def compare(rows):
    s = len(rows['fitted'])
    n = len(rows['fitted'][0]['mse'])
    rng = np.random.default_rng(17017)
    ix = rng.integers(n,size=(4000,n))
    jx = rng.integers(s,size=(4000,s))
    def mean(a):
        return a.mean(), a[jx[:,:,None],ix[:,None]].mean((1,2))
    out = {}
    for ref in rows:
        if ref=='fitted':
            continue
        out[ref]={}
        for key in ['mse','physical_pp']+(['contrast'] if 'contrast' in rows[ref][0] else []):
            def get(arm):
                field='correct' if key=='physical_pp' else key
                a,b = mean(np.asarray([v[field] for v in rows[arm]]))
                if key=='physical_pp':
                    trials=np.asarray(rows[arm][0]['trials'])
                    return a/trials.mean(),b/trials[ix].mean(1)
                return a,b
            a,ab=get('fitted')
            b,bb=get(ref)
            delta,boot=(a-b,ab-bb) if key=='physical_pp' else (1-a/b,1-ab/bb)
            out[ref][key]=[100*delta,*np.quantile(100*boot,[.025,.975])]
    return out


if __name__=='__main__':
    p=Path(__file__).parent
    out={}
    for task in ['reacher','pusht','cube','tworooms']:
        out[task]={}
        for kind in ('train','readout','dynamics'):
            raw=json.loads((p/f'factual-action-anchor-{kind}-{task}.json').read_text())
            out[task][kind]={tag:compare(rows) for tag,rows in raw['rows'].items()}
            if kind=='dynamics':
                held=raw['logged_holdout']
                fitted=np.asarray([np.mean(row['mse']) for row in held['fitted']])
                by_arm={}
                for arm,values in held.items():
                    if arm=='fitted':
                        continue
                    assert all(a['ids']==b['ids'] for a,b in zip(values,held['fitted']))
                    ref=np.asarray([np.mean(row['mse']) for row in values])
                    by_arm[arm]={'reduction_pct':100*(1-fitted.mean()/ref.mean()),
                                 'wins_in_six_splits':int((fitted<ref).sum())}
                out[task][kind]['logged']=by_arm
        print(task, {kind:{key:[round(v,3) for v in vals] for key,vals in tab['twelve']['ordinary'].items()}
                     for kind,tab in out[task].items()})
    (p/'factual-action-anchor-summary.json').write_text(json.dumps(out,indent=2,allow_nan=False))
