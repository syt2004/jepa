"""Report full loss/geometry ablations, grouped by independent starts."""
import json
from action_plane_summary import HERE,SEEDS,load,summarize


def run(task):
    rows={}
    ids=None
    for mode in ('ordinary','exact','point','exact_scale','constraints','quotient','scale','foreign',
                 'near_exact','near_random','near_constraints','near_exact_scale'):
        reps=[]
        for s in SEEDS:
            if task=='pusht':
                arm=mode if mode=='ordinary' else 'line_'+mode
                v=load(f'predictable-motion-spatial-384-{s}-{arm}.json')
                r=v['results']['5']['rollout']
            else:
                stem='shared-goal-pixels' if mode=='ordinary' else 'goal-line-loss'
                v=load(f'{stem}-{task}-{s}-{mode}.json')
                r=v['scores']['rollout']
            assert ids is None or v['test']==ids
            ids=v['test']
            reps.append(r)
        rows[mode]=reps
    if task=='pusht':
        for mode in ('exact','point','constraints','foreign_pair'):
            reps=[load(f'predictable-motion-spatial-384-{s}-pairedline_{mode}.json') for s in SEEDS]
            assert all(r['test']==ids for r in reps)
            rows['paired_'+mode]=[r['results']['5']['rollout'] for r in reps]
        for mode in ('point','exact','exact_scale','constraints','foreign_pair'):
            reps=[load(f'predictable-motion-spatial-384-{s}-longline_{mode}.json') for s in SEEDS]
            assert all(r['test']==ids for r in reps)
            rows['long_'+mode]=[r['results']['5']['rollout'] for r in reps]
    ix=slice(32) if task=='pusht' else slice(None)
    out={'pixels':summarize(rows,'ordinary',ix),'against_point':summarize(rows,'point',ix),
         'against_scale':summarize(rows,'exact_scale',ix)['exact']}
    if task=='pusht':
        out['reserve']=summarize(rows,'ordinary',slice(32,None))
        out['fork']=summarize(rows,'paired_point',ix)
        out['five_step']=summarize(rows,'long_point',ix)
        out['five_step_reserve']=summarize(rows,'long_point',slice(32,None))
        off=load('goal-line-logged-pusht.json')['stats']
        out['long_oracle']=summarize({m:[off[m]] for m in ('original','matched','point','exact')},'matched')
        out['support_oracle']=summarize({m:[off[m]] for m in ('support_pooled','support_matched')},'support_matched')
        out['pooled_oracle']=summarize({m:[off[m]] for m in ('pooled','pooled_matched')},'pooled_matched')
        for label, region in [('primary',ix),('reserve',slice(32,None))]:
            out['five_step_controls_'+label]={m:summarize(rows,m,region)['long_exact']
                for m in ('long_exact_scale','long_constraints','long_foreign_pair','ordinary')}
        fitted=load('goal-line-logged-fit-pusht.json')
        for setting in ('terminal','recursive','switch'):
            arms={m:[seeds[str(s)][setting] for s in SEEDS] for m,seeds in fitted['arms'].items()}
            arms['native']=[fitted['native']]
            out['logged_'+setting]=summarize(arms,'point')
    v=load(f'goal-line-native-{task}.json')
    for key,p in v['panels'].items():
        arms={k:[p[k]] for k in ('original','point','exact','matched')}
        movement=100*sum(p['fraction'])/len(p['fraction'])
        scores=summarize(arms,'original')
        fit={mode:[v['fits'][str(s)][mode][key] for s in SEEDS] for mode in ('point','exact','exact_scale','constraints')}
        bands=[summarize({mode:[p[mode]['bands'][b]] for mode in arms},'matched') for b in (0,1)]
        out.setdefault('deployed',{})[key]={'oracle':scores,'move':round(movement,3),'writer':summarize(fit,'point'),
                                           'bands_vs_matched':bands}
    return out


if __name__=='__main__':
    out={t:run(t) for t in ('reacher','pusht','cube','tworooms')}
    (HERE/'goal-line-summary.json').write_text(json.dumps(out,indent=2,allow_nan=False))
    for t,v in out.items():
        print(t,v['pixels']['exact'],v['against_point']['exact'],v['deployed']['shared']['oracle']['exact'])
