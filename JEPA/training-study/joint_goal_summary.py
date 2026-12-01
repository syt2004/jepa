import json
from action_plane_summary import HERE,SEEDS,load,summarize


def run():
    oracle=load('joint-goal-oracle.json')
    out={'oracle':{t:{k:v['vs_matched'] for k,v in grids.items()} for t,grids in oracle.items()}}
    logged=load('joint-goal-logged-fit-pusht.json')
    out['head']={}
    for key in ('terminal','recursive','switch'):
        arms={m:[seeds[str(s)][key] for s in SEEDS] for m,seeds in logged['arms'].items()}
        arms['native']=[logged['native']]
        out['head'][key]=summarize(arms,'point')
    trans=load('joint-goal-transfer.json')
    out['transfer']={}
    for key in ('fit_label','switch'):
        rs={m:[options[key]['recursive']] for m,options in trans['arms'].items()}
        rs['native']=[trans['native']]
        out['transfer'][key]=summarize(rs,'point')
    for t in ('reacher','tworooms','cube','pusht'):
        if t=='pusht':
            arms={}
            for mode in ('point','exact','scale','foreign','pair','full'):
                v=[load(f'predictable-motion-spatial-384-{s}-joint_{mode}.json') for s in SEEDS]
                if arms:
                    assert all(w['test']==ids for w in v)
                ids=v[0]['test']
                arms[mode]=[w['results']['5']['rollout'] for w in v]
            out[t]={k:summarize(arms,'point',region) for k,region in [('primary',slice(32)),('reserve',slice(32,None))]}
        else:
            reg,full=[load(f'{stem}-{t}.json') for stem in ('joint-goal-prefix','joint-goal-prefix-full')]
            assert reg['train']==full['train'] and reg['test']==full['test']
            arms={m:[reg['seeds'][str(s)][m] for s in SEEDS] for m in ('point','exact','scale','foreign')}
            arms['full']=[full['seeds'][str(s)]['full'] for s in SEEDS]
            out[t]=summarize(arms,'point')
    (HERE/'joint-goal-summary.json').write_text(json.dumps(out,indent=2,allow_nan=False))


if __name__=='__main__':
    run()
