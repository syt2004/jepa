import json
from pathlib import Path

import numpy as np

from prefix_ordinal_summary import diff


HERE = Path(__file__).resolve().parent


def load(stem, task):
    return json.loads((HERE/f'{stem}-{task}.json').read_bytes())


def main():
    all_results = {}
    for task in ('reacher', 'pusht', 'cube', 'tworooms'):
        actions = load('bracket-actions', task)
        phys = load('bracket-physics', task)
        pilot = load('bracket-short', task)
        assert not set(actions['original']['ids']) & set(actions['fresh']['ids'])
        assert not set(pilot['train']) & set(pilot['held'])
        ratios = {}
        for split, group in actions.items():
            assert phys[split]['ids'] == group['ids']
            p = phys[split]['rows']
            total = lambda key:sum(item[key] for item in p)
            ref = group['methods']['native']
            energy = sum(group['truth'])
            ratios[split] = {'count':len(p), 'physical_signal_energy':total('effect'),
                             'physical_error_energy':total('error'),
                             'physical_one_side':total('one_side'),
                             'physical_error_over_signal':total('error')/max(1e-30,total('effect')),
                             'latent':{}}
            for mode, arm in group['methods'].items():
                src = actions['original']['methods'][mode]
                step = float(np.clip(sum(src['dot'])/max(1e-30,sum(src['move'])), 0., 1.))
                dot, mag = sum(arm['dot']), sum(arm['move'])
                ratios[split]['latent'][mode] = dict(error_over_signal=sum(arm['target_error'])/energy,
                    fit_step=step, fraction_positive=np.mean(np.array(arm['dot'])>0),
                    fractional_error_reduction=(2*step*dot-step*step*mag)/max(1e-30,sum(ref['target_error'])))
        def counts(name):
            return np.array([np.stack((r['correct'],r['count'],r['correct'],r['count']),1)
                             for r in pilot['results'][name]])
        comparison = {}
        for mode in ('two_step','shuffle','time_only'):
            a = diff(counts('bracket'),counts(mode))
            comparison[mode] = dict(delta=a['delta'][0], interval=a['interval'][0],
                                    seeds=[s[0] for s in a['seeds']])
        result = dict(signal=ratios, short=comparison)
        repeated = load('bracket-repeat', task)
        null = load('bracket-null', task)
        for split, g in null.items():
            assert g['ids'] == actions[split]['ids']
            ratios[split]['equal_action_false_energy'] = {
                'physical':sum(g['physical'])/ratios[split]['physical_signal_energy'],
                'latent':sum(g['latent'])/sum(actions[split]['truth'])}
            e=np.array([r['effect'] for r in phys[split]['rows']])
            ratios[split]['largest_physical_signal_share']=float(e.max()/e.sum())
            ix=np.random.default_rng(339).integers(len(e),size=(5000,len(e)))
            bounds={}
            for name,top,bot in [
                ('physical_log',[r['error'] for r in phys[split]['rows']],e),
                ('latent_log',actions[split]['methods']['logged']['target_error'],actions[split]['truth']),
                ('physical_equal_commands',g['physical'],e),('latent_equal_commands',g['latent'],actions[split]['truth'])]:
                num,den=np.asarray(top)[ix].sum(1),np.asarray(bot)[ix].sum(1)
                bounds[name]=np.percentile(num[den>0]/den[den>0],[2.5,97.5]).tolist()
            ratios[split]['start_intervals']=bounds
        probe=load('bracket-log-probe',task)
        result['log_probe_r2']={mode:{tag:1-sum(s['error'])/sum(s['signal']) for tag,s in panels.items()}
                                for mode,panels in probe['methods'].items()}
        result['panels'] = {}
        for phase, base in [('first',pilot), ('repeat',repeated)]:
            source = 'bracket-short-encoder' if phase=='first' else 'bracket-repeat-encoder'
            enc = load(source, task)
            assert base['held']==enc['held'] and base['train']==enc['train'] and base['seeds']==enc['seeds']
            null_fit=load(source.replace('encoder','null'),task)
            assert all(base[key]==null_fit[key] for key in ('held','train','seeds'))
            assert base['train']==pilot['train'] and not set(base['held'])&set(base['train'])
            if phase=='repeat':
                assert not set(base['held']) & set(pilot['held'])
                assert base['first']==pilot['held']
            methods = {**base['results'], **enc['results'], **null_fit['results']}
            for label in (['first'] if phase=='first' else ['repeat','repeat_seeds_original_poses']):
                obs = {}
                for mode, items in methods.items():
                    rows = [item['original'] for item in items] if label=='repeat_seeds_original_poses' else items
                    obs[mode] = np.array([np.stack([r['correct'],r['count'],r['correct'],r['count']],1) for r in rows])
                entries = {}
                for m in ('bracket','encoder'):
                    entries[m] = {}
                    for control in obs:
                        if m==control:
                            continue
                        q = diff(obs[m],obs[control])
                        entries[m][control]=dict(delta=q['delta'][0],interval=q['interval'][0],seeds=[u[0] for u in q['seeds']])
                result['panels'][label] = dict(starts=obs['two_step'].shape[1],seeds=base['seeds'],comparisons=entries)
        all_results[task] = result
        s = ratios['fresh']
        print(task, 'physical', round(s['physical_error_over_signal'],3),
              'latent',[(k,round(v['error_over_signal'],3),round(v['fractional_error_reduction'],3))
                         for k,v in s['latent'].items()], 'short',comparison)
    (HERE/'bracket-summary.json').write_text(json.dumps(all_results,allow_nan=False))


if __name__ == '__main__':
    main()
