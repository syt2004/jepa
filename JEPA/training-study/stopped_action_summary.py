import json
import numpy as np
from control_alias_identity import check
from reference_credit_summary import HERE,read,scores


def order(a,b):
    # Compare common simulated starts; some tasks provide very few separated endpoints.
    count=np.array([v['count'] for v in a])
    assert np.array_equal(count,np.array([v['count'] for v in b]))
    hits=np.array([v['correct'] for v in a])-np.array([v['correct'] for v in b])
    if not count.sum():
        return dict(pp=None,count=0,starts=0)
    rng=np.random.default_rng(4297)
    sd=rng.integers(len(a),size=(4000,len(a),1))
    ix=rng.integers(count.shape[1],size=(4000,1,count.shape[1]))
    den=count[sd,ix].sum(2)
    valid=(den>0).all(1)
    delta=100*(hits[sd,ix].sum(2)[valid]/den[valid]).mean(1)
    return dict(pp=100*float(hits.sum()/count.sum()),count=int(count[0].sum()),starts=int((count[0]>0).sum()),
                interval=np.percentile(delta,[2.5,97.5]).tolist() if len(delta) else None)


def summarize(task):
    primary=read('control-alias-0',task)
    panels={'first':primary}
    for tag,stem in [('second','control-alias-6'),('matched','control-alias-matched-6')]:
        if (HERE/f'{stem}-{task}.json').exists():
            panels[tag]=read(stem,task)
            assert panels[tag]['ids']==primary['ids'] and not set(primary['donors'])&set(panels[tag]['donors'])
    if 'matched' in panels and 'second' in panels:
        np.testing.assert_allclose(panels['second']['groups']['cancelled']['physical'],panels['matched']['groups']['cancelled']['physical'],rtol=1e-6,atol=1e-7)
    out=dict(replay={},training={})
    for name,p in panels.items():
        out['replay'][name]={}
        for mode,r in p['groups'].items():
            g=np.array(r['physical'])
            trials=sum(r['visible'])
            out['replay'][name][mode]=dict(mean=float(g.mean()),median=float(np.median(g)),over_one=int((g>1).sum()),
                    count=trials,starts=int((g>.01).any(1).sum()),total=int(g.size),
                    hit=sum(r['hits']),rate=100*sum(r['hits'])/trials if trials else None,
                    explained=100*(1-sum(r['error'])/sum(r['energy'])) if sum(r['energy']) else None)
    stages={}
    for tag,stem in [('first','stopped-action'),('new_seeds','stopped-action-repeat')]:
        if (HERE/f'{stem}-{task}.json').exists():
            stages[tag]=read(stem,task)
    if not stages:
        return out
    first=next(iter(stages.values()))
    if len(stages)==2:
        later=stages['new_seeds']
        assert all(first[k]==later[k] for k in ('train','validation','held','offsets'))
        assert set(first['seeds']).isdisjoint(later['seeds'])
    assert set(first['train']).isdisjoint(first['validation']+first['held']) and first['held']==primary['ids']
    with np.load(HERE/f'tick-pixels-{task}.npz') as f:
        np.testing.assert_array_equal(f['ids'],first['held'])
        valid=np.ptp(f['physical'],axis=(1,2))>1e-10
    for phase,doc in stages.items():
        rows=doc['runs']
        mine=rows['point']
        out['training'][phase]={}
        for mode,control in rows.items():
            if mode=='point':
                continue
            pair=scores([r['physical'] for r in mine],[r['physical'] for r in control],valid)
            def risk(group):
                e=np.array([v['curve'] for v in group]).sum(1)
                return float((e[:,0]/e[:,1]).mean())
            item=dict(physical=pair,curve_mse_ratio=risk(mine)/risk(control))
            if phase=='new_seeds':
                item['pairing']={k:order([v['reversal'][k] for v in mine],[v['reversal'][k] for v in control])
                                 for k in ('clock','cancelled')}
            out['training'][phase][mode]=item
    return out


if __name__=='__main__':
    out={t:summarize(t) for t in ('reacher','pusht','cube','tworooms')}
    (HERE/'stopped-action-summary.json').write_text(json.dumps(dict(identity=check(),tasks=out),allow_nan=False))
    for t,r in out.items():
        print(t,[(k,round(x['ordinary']['physical']['pp'],2)) for k,x in r['training'].items()])
