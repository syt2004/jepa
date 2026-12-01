"""Paired seed and start bootstrap for the deployed-model pilot."""
import json
from pathlib import Path

import numpy as np


def summarize(task):
    base = Path(__file__).parent
    raw = json.loads((base / f'action-tangent-center-{task}.json').read_text())
    full = json.loads((base / f'action-tangent-full-{task}.json').read_text())
    assert raw['test'] == full['test'] and raw['seeds'] == full['seeds']
    raw['rows']['full'] = full['rows']
    n, s = len(raw['test']), len(raw['seeds'])
    rng = np.random.default_rng(6213)
    ix = rng.integers(n, size=(3000, n))
    jx = rng.integers(s, size=(3000, s))
    result = {}
    for degrees, rows in raw['rows'].items():
        controls = ('ordinary', 'foreign_history', 'two') if degrees == 'full' else ('ordinary', 'foreign_history')
        for label in controls:
            for metric in ('contrast', 'end', 'physical', 'map_error'):
                if degrees == 'full' and metric == 'map_error':
                    continue
                def sample(arm):
                    if metric == 'map_error':
                        a = np.array([v[metric] for v in rows[arm]])
                        return a.mean(), a[jx].mean(1)
                    if metric == 'physical':
                        a = np.array([v[metric]['correct'] for v in rows[arm]])
                        total = np.array(rows[arm][0][metric]['trials'])
                        return a.mean(0).sum()/total.sum(), (a[jx[:,:,None], ix[:,None,:]].mean(1).sum(1)
                                                            / total[ix].sum(1))
                    a = np.array([v[metric] for v in rows[arm]])
                    return a.mean(), a[jx[:,:,None], ix[:,None,:]].mean((1, 2))
                a, ab = sample('center')
                b, bb = sample(label)
                delta, boot = ((a-b)*100,(ab-bb)*100) if metric == 'physical' else (
                    100*(1-a/b), 100*(1-ab/bb))
                result[f'{degrees}/{label}/{metric}'] = [delta, *np.quantile(boot,[.025,.975])]
    return result


if __name__ == '__main__':
    base = Path(__file__).parent
    results = {task:summarize(task) for task in ('reacher','pusht','cube','tworooms')}
    (base/'action-tangent-summary.json').write_text(json.dumps(results, indent=2, allow_nan=False))
    for task,r in results.items():
        print(task, {k:np.round(v,2).tolist() for k,v in r.items() if '/ordinary/' in k})
