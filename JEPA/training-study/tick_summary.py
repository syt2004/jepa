import json
import numpy as np
from action_plane_summary import HERE,SEEDS,load,summarize


def fractions(error,energy):
    e,z=map(np.asarray,(error,energy))
    n=len(e)
    w=np.random.default_rng(93103).multinomial(n,np.ones(n)/n,6000)
    den=w@z
    values=1-(w[den>0]@e)/den[den>0]
    return [round(100*x,3) for x in (1-e.sum()/z.sum(),*np.quantile(values,[.025,.975]))]


def run():
    out={}
    for task in ('reacher','pusht','cube','tworooms'):
        primary,rep=[load(f'{stem}-{task}.json') for stem in ('tick-order','tick-order-repeat')]
        assert primary['ids']==rep['ids'] and not set(primary['donors'])&set(rep['donors'])
        out[task]={'physics':{}}
        for tag,r in [('first',primary),('second',rep)]:
            v={k:fractions(r[k]['error'],r[k]['energy']) for k in ('physics','encoding','forecast')}
            v['native_response']=fractions(r['response_error'],r['encoding']['energy'])
            move=np.array(r['movement'])
            visible=move>.01
            v['noticeable']=int(visible.sum())
            v['all']=move.size
            hit=(1+np.sign(np.asarray(r['individual_dot'])))/2
            v['matching_accuracy']=round(100*float(hit[visible].mean()),3)
            out[task]['physics'][tag]=v
        if task=='pusht':
            def collect(prefix,modes,measure=None):
                rows={}
                ids=None
                for mode in modes:
                    reps=[load(f'predictable-motion-spatial-384-{s}-{prefix}_{mode}.json') for s in SEEDS]
                    if ids is None: ids=reps[0]['test']
                    assert all(v['test']==ids for v in reps)
                    rows[mode]=[v['results']['5']['rollout'] if measure is None else v['order_audit'][measure] for v in reps]
                return rows
            loss=collect('tick',('point','odd','permuted','even','half'))
            modes=('ordinary','ordered','scramble','direct','symmetric','sum')
            arch=collect('micro',modes)
            audits={k:collect('micro',modes,k) for k in ('assignment','physical')}
            seeds=[load(f'predictable-motion-spatial-384-{s}-micro_ordered.json')['order_audit']['ids'] for s in SEEDS]
            out[task]['audit_ids']=seeds[0]
            assert all(x==seeds[0] for x in seeds)
            out[task]['loss_reserve']=summarize(loss,'point',slice(32,None))
            out[task]['arch_reserve']=summarize(arch,'ordinary',slice(32,None))
            ix=slice(32)
        else:
            raw,model=[load(f'{stem}-{task}.json') for stem in ('tick-supervision','tick-composition')]
            assert raw['train']==model['train'] and raw['test']==model['test']
            def arms(d):
                return {m:[d[str(s)][m] for s in SEEDS] for m in d[str(SEEDS[0])]}
            loss,arch=arms(raw['seeds']),arms(model['seeds'])
            audit=arms(model['audit'])
            additive=load(f'tick-sum-{task}.json')
            assert additive['train']==model['train'] and additive['test']==model['test']
            arch.update(arms(additive['seeds']))
            audit.update(arms(additive['audit']))
            if task=='cube':
                control=load('tick-rank-control-cube.json')
                assert control['train']==model['train'] and control['test']==model['test']
                arch.update(arms(control['seeds']))
                audit.update(arms(control['audit']))
            audits={k:{m:[r[k] for r in rows] for m,rows in audit.items()} for k in ('assignment','physical')}
            ids=audit['ordinary'][0]['ids']
            assert all(ids==r['ids'] for rows in audit.values() for r in rows)
            out[task]['audit_ids']=ids
            ix=slice(None)
        out[task]['loss']=summarize(loss,'point',ix)
        out[task]['arch']=summarize(arch,'ordinary',ix)
        out[task]['specific']=summarize(arch,'scramble',ix)['ordered']
        out[task]['audits']={k:summarize(r,'ordinary') for k,r in audits.items()}
    null=load('tick-null-cube.json')
    out['cube']['null_test']={k:{'median':float(np.median(null[k]['movement'])),
        'visible':int((np.array(null[k]['movement'])>.01).sum()),
        'visible_per_pose':(np.array(null[k]['movement'])>.01).sum(1).tolist(),
        'maximum':float(np.max(null[k]['movement'])),'encoded_max':null[k]['max_encoded_difference'],
        'forecast_max':null[k]['max_forecast_difference']} for k in ('null','row')}
    (HERE/'tick-summary.json').write_text(json.dumps(out,allow_nan=False,indent=2))


if __name__=='__main__':
    run()
