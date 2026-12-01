"""Paired robot-start bootstrap for goal plane diagnostics and scratch models."""
import json
from pathlib import Path
import numpy as np

HERE=Path(__file__).resolve().parent
SEEDS=(117,941,2027)


def load(name):
    return json.loads((HERE/name).read_bytes())


def summarize(rows,ref,region=slice(None)):
    tally={}
    trials=None
    for arm,replicates in rows.items():
        counts=np.array([[r['correct'][region],r['trials'][region]] for r in replicates])
        totals=counts.mean(0)
        assert (counts[:,1]==totals[1]).all()
        if trials is not None:
            np.testing.assert_array_equal(trials,totals[1])
        trials=totals[1]
        tally[arm]=totals[0]
    n=len(trials)
    w=np.random.default_rng(83870).multinomial(n,np.full(n,1/n),6000)
    out={}
    for mode,correct in tally.items():
        gap=correct-tally[ref]
        denom=w@trials
        ci=np.nanquantile(100*(w@gap)/np.where(denom,denom,np.nan),[.025,.975])
        out[mode]=[round(float(x),3) for x in (100*correct.sum()/trials.sum(),100*gap.sum()/trials.sum(),*ci)]
    return out


def run(task):
    modes=('shared','command','fixed','shell','flat','free_radius',
           'goal_shell','goal_free','goal_foreign','ordinary')
    rows={}
    ids=None
    for mode in modes:
        rows[mode]=[]
        for s in SEEDS:
            if task=='pusht':
                arm=mode if mode=='ordinary' else 'plane_'+mode
                data=load(f'predictable-motion-spatial-384-{s}-{arm}.json')
                row=data['results']['5']['rollout']
            else:
                stem='shared-goal-pixels' if mode=='ordinary' else 'action-plane-pixels'
                data=load(f'{stem}-{task}-{s}-{mode}.json')
                row=data['scores']['rollout']
            assert ids is None or ids==data['test']
            ids=data['test']
            rows[mode].append(row)
    ix=slice(32) if task=='pusht' else slice(None)
    out={'pixels':summarize(rows,'ordinary',ix),'radius_control':summarize(rows,'free_radius',ix)['shell']}
    if task=='pusht':
        out['reserve']=summarize(rows,'ordinary',slice(32,None))
    audit=load(f'reachable-goal-plane-{task}.json')['panels']
    for name,r in audit.items():
        arms={key:[r[key]] for key in ('native','all_goals','logs','logs_shell','wrong_plane')}
        arms.update({key:[r['held_goals'][key]] for key in ('disjoint','shell')})
        out.setdefault('deployed',{})[name]={'rank':summarize(arms,'native'),
            'changes':{k:round(100*sum(v)/sum(r['native']['trials']),3) for k,v in r['decision_changes'].items()},
            'fraction':round(100*float(np.mean(r['normal_fraction'])),3)}
    fresh=load(f'goal-plane-new-commands-{task}.json')
    out['new']={'starts':len(fresh['ids']),'rank':summarize({k:[v] for k,v in fresh['arms'].items()},'native'),
                'coverage':{k:round(100*sum(v[0])/sum(v[1]),3) for k,v in fresh['coverage'].items()}}
    for name in ('natural','shared'):
        arms={}
        coverage={}
        for mode in ('shell','free_radius','flat','goal_shell','goal_free','goal_foreign'):
            reps=[load(f'action-plane-native-{task}-{s}-{mode}.json')['panels'][name] for s in SEEDS]
            arms[mode]=[r['rollout'] for r in reps]
            coverage[mode]=round(100*sum(sum(r['in_plane']) for r in reps)/sum(sum(r['goal_energy']) for r in reps),3)
            if mode=='shell':
                for k in ('flat_reader','flat_writer','foreign_angle','observed'):
                    arms[k]=[r[k] for r in reps]
        out.setdefault('native_fit',{})[name]={'rank':summarize(arms,'shell'),'coverage':coverage}
    return out


if __name__=='__main__':
    totals={t:run(t) for t in ('reacher','pusht','cube','tworooms')}
    (HERE/'action-plane-summary.json').write_text(json.dumps(totals,allow_nan=False,indent=2))
    for t,v in totals.items():
        print(t,v['pixels']['shell'],v['radius_control'],v['new']['rank']['shell_16'])
