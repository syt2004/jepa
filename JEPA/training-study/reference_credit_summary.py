import json
from pathlib import Path

import numpy as np

from prefix_ordinal_summary import diff


HERE=Path(__file__).resolve().parent


def read(stem,task):
    return json.loads((HERE/f'{stem}-{task}.json').read_bytes())


def scores(a,b,pose_mask=None):
    def counts(items):
        data=np.array([np.stack((r['correct'],r['count'],r['correct'],r['count']),1) for r in items])
        return data if pose_mask is None else data[:,pose_mask]
    stats=diff(counts(a),counts(b))
    reg=np.array([r['regret'] for r in b])-np.array([r['regret'] for r in a])
    if pose_mask is not None:
        reg=reg[:,pose_mask]
    return dict(pp=stats['delta'][0],interval=stats['interval'][0],seeds=[v[0] for v in stats['seeds']],
                regret_decrease=reg.mean())


def unseen(data):
    out={}
    for source in ('log','replay'):
        out[source]={}
        for mode in ('hidden','center'):
            groups=[v['sources'][source][mode] for v in data.values()]
            base=np.concatenate([g['native'] for g in groups])
            method={}
            for name in ('all','center','shuffled'):
                dot,mag=[np.concatenate([g['arms'][name][k] for g in groups]) for k in ('dot','mag')]
                # Pre-specified half increment. Report reduction relative to native error.
                gain=dot-.25*mag
                ix=np.random.default_rng(2903).integers(len(base),size=(5000,len(base)))
                ci=np.percentile(100*gain[ix].sum(1)/base[ix].sum(1),[2.5,97.5])
                method[name]=dict(reduction=100*gain.sum()/base.sum(),interval=ci.tolist())
            out[source][mode]=method
    return out


def main():
    result={}
    for task in ('reacher','pusht','cube','tworooms'):
        old=read('bracket-reference',task)
        new=read('bracket-unseen-pair',task)
        ids=set(old['original']['ids'])|set(old['fresh']['ids'])
        assert not ids.intersection(new['timing']['ids']+new['replication']['ids'])
        assert set(new['timing']['ids']).isdisjoint(new['replication']['ids'])
        row=dict(unseen=unseen(new), diagnostic_count=sum(len(v['ids']) for v in new.values()))
        row['deployed']={}
        for mode,a in old['fresh']['sources']['log'].items():
            row['deployed'][mode]=sum(a['error'])/sum(old['fresh']['truth'])
        five={}
        for phase in ('short','repeat'):
            r=read('bracket-'+phase+'-reference',task)
            b=read('bracket-'+phase,task)
            assert all(b[k]==r[k] for k in ('train','seeds','held','steps'))
            five[phase]={m:scores(v,b['results']['two_step']) for m,v in r['results'].items()}
        row['five']=five
        four=read('four-frame-reference',task)
        route=read('contrast-credit-pixels',task)
        assert route['train']==four['train'] and route['first']==four['first']
        assert not set(route['new']).intersection(route['train']+route['first']+four['second'])
        with np.load(HERE/f'tick-pixels-{task}.npz') as f:
            np.testing.assert_array_equal(f['ids'],four['first'])
            primary_phys=f['physical'].max(axis=(1,2))
        for source,payload,tag,ctrls,panels in [
            ('four',four,'reference',('ordinary','raw','foreign'),('first','second')),
            ('route',route,'route',('ordinary','two_step','erase','foreign'),('first','new'))]:
            out={}
            for panel in panels:
                y=[x[panel] for x in payload['runs'][tag]]
                out[panel]={}
                for ctrl in ctrls:
                    b=[x[panel] for x in payload['runs'][ctrl]]
                    v=scores(y,b)
                    if panel=='first' or (panel=='new' and source=='route'):
                        diameter=primary_phys if panel=='first' else np.array(payload['diameter'])
                        # Remove starts whose entire physical range is within double-precision noise.
                        keep=diameter>1e-10
                        v['nondegenerate_pp']=scores(y,b,keep)['pp']
                        v['nondegenerate_starts']=int(keep.sum())
                    out[panel][ctrl]=v
            row[source]=out
        row['route_starts']=len(route['new'])
        result[task]=row
        print(task,'unseen',[(k,round(v['all']['reduction'],1)) for k,v in row['unseen']['log'].items()],
              'reference',[(k, round(r['ordinary']['pp'],2)) for k,r in row['four'].items()],
              'route', [(k,round(v['pp'],2)) for k,v in row['route']['new'].items()])
    (HERE/'reference-credit-summary.json').write_text(json.dumps(result,allow_nan=False))


if __name__=='__main__':
    main()
