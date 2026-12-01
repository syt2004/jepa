"""Summarize paired effects over held starts and training seeds for the actuator-path test."""
import json

import numpy as np

from action_calibration_paths import HERE,rotation


def paired_reduction(reference,other):
    a,b=np.asarray(reference),np.asarray(other)
    assert a.shape==b.shape and a.ndim==2 and a.sum()>0
    rng=np.random.default_rng(876022)
    s=rng.integers(len(a),size=(8000,len(a),1))
    e=rng.integers(a.shape[1],size=(8000,1,a.shape[1]))
    def rate(x,y):
        return 100*(x-y).sum(axis=(-2,-1))/x.sum(axis=(-2,-1))
    return [float(rate(a,b)),*np.quantile(rate(a[s,e],b[s,e]),[.025,.975]).tolist()]


def summary(task):
    result=json.loads((HERE/f'action-calibration-paths-{task}.json').read_bytes())
    n=len(result['seeds'])
    with np.load(HERE/('aligned-natural-reacher.npz' if task=='reacher' else f'choice-branches-{task}.npz')) as f:
        np.testing.assert_array_equal(f['ids'],result['test'])
        act=f['branches'].reshape(len(f['ids']),-1,f['branches'].shape[-1]//5)
    d=act.shape[-1]
    identity=np.eye(d)
    def discrepancy(matrix):
        return ((act@(matrix-identity))**2).mean((1,2))
    out={}
    for deg,cond in result['conditions'].items():
        sets=cond['rows']
        q=rotation(d,int(deg)).numpy()
        base=np.broadcast_to(discrepancy(q),(n,len(act)))
        def mse(mode):
            return [v['end']['mse'] for v in sets[mode]]
        metrics={name:paired_reduction(mse(ref),mse(mode)) for name,ref,mode in [
            ('correct_vs_misassigned','misassigned','ordinary'),('baseline_gain','before','ordinary'),
            ('cut_vs_ordinary','ordinary','cut_replay'),('cut_vs_one','one','cut_replay'),
            ('cut_vs_reverse','cut_state','cut_replay'),('cut_vs_native','native','cut_replay')]}
        if deg!='0':
            metrics['action_error_removed']={mode:paired_reduction(base,[discrepancy(np.array(v['effective_map'])) for v in sets[mode]])
                    for mode in ('ordinary','misassigned','cut_replay','one','cut_state')}
        out[deg]=metrics
    return out


if __name__=='__main__':
    results={task:summary(task) for task in ('reacher','pusht','cube','tworooms')}
    (HERE/'action-calibration-summary.json').write_text(json.dumps(results,allow_nan=False))
    for task,r in results.items():
        print(task,'repair',r['30']['action_error_removed']['ordinary'],'clean',r['0']['cut_vs_ordinary'],flush=True)
