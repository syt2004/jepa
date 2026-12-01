"""Paired differences in percentage points, resampling starts and initialization seeds."""
import json

import numpy as np

from pathlib import Path


HERE = Path(__file__).resolve().parent
SEEDS = (117, 941, 2027)


def diff(a, b):
    # Counts have axes (seed, start, local hits / trials / external hits / trials).
    np.testing.assert_array_equal(a[..., 1::2], b[..., 1::2])
    rng = np.random.default_rng(183)
    chance = lambda x: 100*x[..., ::2]/x[..., 1::2]
    pooled = a.sum(1)
    reference = b.sum(1)
    per_seed = chance(pooled)-chance(reference)
    si = rng.integers(len(a), size=(5000, len(a), 1))
    ix = rng.integers(a.shape[1], size=(5000, 1, a.shape[1]))
    reps = (chance(a[si, ix].sum(2))-chance(b[si, ix].sum(2))).mean(1)
    return dict(delta=per_seed.mean(0).tolist(), seeds=per_seed.tolist(),
                interval=np.percentile(reps, [2.5, 97.5], axis=0).T.tolist())


def main():
    result = {}
    for task in ('reacher', 'pusht', 'cube', 'tworooms'):
        d = json.loads((HERE/f'prefix-ordinal-{task}.json').read_bytes())
        rec = {k: np.asarray(v)[None] for k, v in d['records'].items()}
        files = [json.loads((HERE/f'prefix-short-{task}-{s}.json').read_bytes()) for s in SEEDS]
        assert all(x['ids'] == d['ids'] and x['train'] == d['train'][:64] for x in files)
        def take(mode, readout='active'):
            return np.asarray([x['records'][mode][readout] for x in files])
        active = take('midpoint')
        result[task] = dict(
            already_satisfied=np.mean(d['zero_feasible']),
            deployed={k: diff(v, rec['native']) for k, v in rec.items()},
            short={'two_step': diff(active, take('two_step')), 'shuffled': diff(active, take('shuffle')),
                   'head_off': diff(active, take('midpoint', 'off'))},
        )
        r = result[task]
        print(task, 'short', {k:np.round(v['delta'],2).tolist() for k,v in r['short'].items()},
              'CI', np.round(r['short']['two_step']['interval'],2).tolist())
    (HERE/'prefix-ordinal-summary.json').write_text(json.dumps(result, allow_nan=False))


if __name__ == '__main__':
    main()
