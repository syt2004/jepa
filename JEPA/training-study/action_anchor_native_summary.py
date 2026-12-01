"""Summarize matched native training, label accuracy, and branch-supervised calibration."""
import json
from pathlib import Path

import numpy as np

from factual_action_anchor_summary import compare


def summarize(task):
    root=Path(__file__).parent
    def load(stem):
        return json.loads((root/f'{stem}-{task}.json').read_text())
    prior=load('factual-action-anchor-dynamics')
    out={}
    for name in ('action-anchor-native-step','action-residual-native-train'):
        data=load(name)
        assert data['seeds']==prior['seeds'] and data['test']==prior['test']
        out[name]={tag:compare(rows) for tag,rows in data['rows'].items()}
        held=data['logged_holdout']
        for ref,old in zip(held['one'],prior['logged_holdout']['one']):
            assert ref['ids']==old['ids']
            np.testing.assert_allclose(ref['mse'],old['mse'],atol=2e-5,rtol=.002)
        out[name]['logged']={}
        for arm,rows in held.items():
            for a,b in zip(rows,held['one']):
                assert a['ids']==b['ids']
            out[name]['logged'][arm]={key:100*(1-np.mean([v[key] for v in rows])/
                                                np.mean([v[key] for v in held['one']]))
                                      for key in ('mse','one_mse')}
    oracle=load('action-contrast-oracle-step')['rows']
    out['oracle']={}
    for arm,rows in oracle.items():
        def get_contrast(values,tag):
            return np.mean([v['calibration']['loo_contrast'] if tag=='eight_loo' else v[tag]['contrast']
                            for v in values])
        out['oracle'][arm]={tag:100*(1-get_contrast(rows,tag)/get_contrast(oracle['zero'],tag))
                            for tag in ('eight','eight_loo','twelve','twelve_calibrated')}
        out['oracle'][arm]['mean_calibrated_scale']=np.mean([v['calibration']['scale_for_twelve'] for v in rows])
    return out


if __name__=='__main__':
    results={task:summarize(task) for task in ('reacher','pusht','cube','tworooms')}
    root=Path(__file__).parent
    (root/'action-anchor-native-summary.json').write_text(json.dumps(results,indent=2,allow_nan=False))
    for task,row in results.items():
        print(task,{arm:round(s['twelve_calibrated'],2) for arm,s in row['oracle'].items()},
              row['action-residual-native-train']['logged']['fitted'])
