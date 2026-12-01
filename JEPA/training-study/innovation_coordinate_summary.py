"""Paired physical goal reversal rates. Resample start groups, shared over seeds."""
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
SEEDS = (117, 941, 2027)


def rows(task, mode, panel, key='rollout'):
    counts, before_ids = [], None
    for seed in SEEDS:
        if panel in ('natural', 'shared', 'external'):
            f = HERE/f'innovation-native-{task}-{seed}-{mode}.json'
        elif task == 'pusht':
            arm = mode if mode == 'ordinary' else 'coord_'+mode
            f = HERE/f'predictable-motion-spatial-384-{seed}-{arm}.json'
        elif mode == 'ordinary':
            f = HERE/f'shared-goal-pixels-{task}-{seed}-ordinary.json'
        else:
            f = HERE/f'innovation-coordinate-{task}-256-{seed}-{mode}.json'
        data = json.loads(f.read_bytes())
        if 'panels' in data:
            row = data['panels'][panel]
            ids = row['ids']
        else:
            row = data['results']['5'] if task == 'pusht' else data['scores']
            ids = data['test']
        part = slice(32, None) if panel == 'reserve' else slice(0, 32) if panel == 'pixel' and task == 'pusht' else slice(None)
        ids = ids[part]
        assert before_ids is None or ids == before_ids
        before_ids = ids
        counts.append(np.array([row[key]['correct'][part], row[key]['trials'][part]]))
    return ids, np.stack(counts)


def summarize(task, panel, modes):
    counts = {}
    ids = None
    for mode in modes:
        arm, _, endpoint = mode.partition('/')
        local_ids, counts[mode] = rows(task, arm, panel, endpoint or 'rollout')
        assert ids is None or ids == local_ids
        ids = local_ids
    n = len(ids)
    weights = np.random.default_rng(200431).multinomial(n, np.full(n, 1/n), 6000)
    def rate(v):
        return np.divide(v[..., 0], v[..., 1], out=np.full(v.shape[:-1],np.nan), where=v[...,1]>0)*100
    ref = counts[modes[0]]
    def contrast(a, b):
        np.testing.assert_array_equal(a[:, 1], b[:, 1])
        delta = rate(weights@a.mean(0).T)-rate(weights@b.mean(0).T)
        return [round(float(v), 2) for v in [rate(a.sum((0, 2)))-rate(b.sum((0, 2))), *np.nanquantile(delta, [.025,.975])]]
    return {'rate': {k: round(float(rate(v.sum((0, 2)))), 2) for k,v in counts.items()},
            'per_seed': {k: np.round(rate(v.sum(2)), 2).tolist() for k,v in counts.items()},
            'main_minus': {k: contrast(ref,v) for k,v in counts.items() if k != modes[0]},
            'eligible': int(ref[0, 1].sum()), 'starts': n}


if __name__ == '__main__':
    result = {}
    for task in ('reacher','pusht','cube','tworooms'):
        modes = ['history_innovation','history_difference','raw','innovation','difference']
        panels = ['pixel','natural','shared']+(['reserve'] if task=='pusht' else [])
        for panel in panels:
            row = summarize(task, panel, modes+(['ordinary'] if panel in ('pixel','reserve') else []))
            if panel in ('natural','shared'):
                row['stopped_prior'] = summarize(task, panel, ['history_stop','history_innovation','history_difference','raw'])
                row['swap_reference'] = summarize(task, panel, ['history_innovation','history_innovation/same_weights_difference'])
            if panel in ('natural','shared') or (panel == 'pixel' and task != 'pusht'):
                row['observed_channel'] = summarize(task, panel, ['history_innovation/observed','history_innovation/suppress_observed'])
            result[f'{task}_{panel}'] = row
            print(task,panel,row['rate'],flush=True)
    (HERE/'innovation-coordinate-summary.json').write_text(json.dumps(result, indent=2,allow_nan=False))
