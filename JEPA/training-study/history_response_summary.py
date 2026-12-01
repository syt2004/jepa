"""Pair panels by start and small training runs by both start and seed."""
import json
import numpy as np
from decision_progress_summary import paired
from reference_credit_summary import HERE,read,scores
from virtual_call_summary import error_gain


def summarize(task):
    mechanism=read('history-response',task)
    update=read('unseen-head',task)
    assert mechanism['fit']==update['fit']
    out={'mechanism':{},'unseen':{},'scratch':{}}
    for tag,p in mechanism['panels'].items():
        h=update['panels'][tag]
        assert p['ids']==h['ids'] and not set(p['ids']).intersection(mechanism['fit'])
        for label,panel,reference in [('mechanism',p,'one'),('unseen',h,'ordinary')]:
            base=panel['arms'][reference]
            metrics={}
            for name,row in panel['arms'].items():
                item=dict(accuracy=100*sum(row['hits'])/sum(panel['count']),
                          physical=paired(row['hits'],base['hits'],panel['count']),
                          mse_gain=error_gain([row['error']],[base['error']]))
                if 'full_error' in row:
                    item['full_mse_gain']=error_gain([row['full_error']],[base['full_error']])
                metrics[name]=item
            out[label][tag]=dict(arms=metrics,starts=len(p['ids']),informative=sum(v>0 for v in panel['count']))
            if label=='mechanism':
                out[label][tag]['direction_vs_matched_gain']=error_gain(
                    [panel['arms']['shared']['error']],[panel['arms']['matched_carry']['error']])
                out[label][tag]['constant_factor']=mechanism['constant']
    core=read('history-response-pixels',task)
    control=read('history-response-control',task)
    guarded=read('conditional-readout-pixels',task)
    assert all(core[k]==control[k]==guarded[k] for k in ('train','physical','seeds','forecast'))
    assert set(core['train']).isdisjoint(core['forecast']+core['physical'])
    assert core['physical']==mechanism['panels']['twelve']['ids']
    trials=core['runs']|control['runs']
    valid=np.array(mechanism['panels']['twelve']['count'])>0
    for c in ('two_step','carry','wrong','same_action'):
        out['scratch'][c]=scores([r['physical'] for r in trials['shared']],
                                 [r['physical'] for r in trials[c]],valid)
    constrained=guarded['runs']
    out['guarded']={c:scores([r['physical'] for r in constrained['shared']],
                             [r['physical'] for r in group],valid)
                    for c,group in [('two_step',trials['two_step']),('carry',constrained['carry']),
                                    ('zero',constrained['zero'])]}
    logs=np.array([r['log'] for r in constrained['shared']])
    out['readout']=dict(max_leak=float(logs[:,:,1].max()),positive=float((logs[:,:,0]>0).mean()),
                        mean_relative_effect=float(logs[:,:,2].mean()))
    optimal=read('conditional-readout-optimal',task)
    assert all(core[k]==optimal[k] for k in ('train','physical','seeds','forecast'))
    opt=optimal['runs']
    out['trust_region']={c:scores([r['physical'] for r in opt['shared']],
                                  [r['physical'] for r in group],valid)
                         for c,group in [('two_step',trials['two_step']),('carry',opt['carry']),('zero',opt['zero'])]}
    opt_log=np.array([r['log'] for r in opt['shared']])
    out['trust_motion']=dict(effect=float(opt_log[:,:,2].mean()),ceiling=float(opt_log[:,:,3].mean()),
                             leak=float(opt_log[:,:,1].max()))
    tuned=read('conditional-deployed',task)
    assert tuned['fit']==mechanism['fit'] and tuned['seeds']==core['seeds']
    out['deployed_training']={}
    for panel,held in tuned['held'].items():
        assert held==mechanism['panels'][panel]['ids']
        mask=np.array(mechanism['panels'][panel]['count'])>0
        results=tuned['runs']
        out['deployed_training'][panel]={
            ref:scores([v[panel]['score'] for v in results['shared']],
                       [v[panel]['score'] for v in results[ref]],mask)
            for ref in ('ordinary','zero','matched')}
    return out


if __name__=='__main__':
    result={t:summarize(t) for t in ('reacher','pusht','cube','tworooms')}
    for t,r in result.items():
        print(t)
        for tag in ('eight','twelve'):
            a=r['mechanism'][tag]['arms']
            b=r['unseen'][tag]['arms']
            print(tag,'shared',np.round(a['shared']['mse_gain'],2),'full',round(a['shared']['full_mse_gain'][0],2),
                  'shrink',round(a['matched_carry']['mse_gain'][0],2),'unseen',
                  [(k,round(b[k]['mse_gain'][0],2),round(b[k]['physical']['pp'],3)) for k in ('shared','oracle','shrink','wrong')])
        print('scratch',[(k,round(v['pp'],2)) for k,v in r['scratch'].items()])
    (HERE/'history-response-summary.json').write_text(json.dumps(result,allow_nan=False))
