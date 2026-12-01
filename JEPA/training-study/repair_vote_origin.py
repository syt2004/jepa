"""Which prediction can consistently judge two repairs to an imperfect earlier state?"""
import json
import sys

import torch

from forecast_rotation import branch
from matched_repair_choice import repair_pair
from method_pilot import HERE, model_for
from prefix_news_probe import ratios
from trace_offset import test_sets


@torch.no_grad()
def measure(model, panel, sweep=False):
    ids, h, pre, commands, y, _ = panel
    mid, center, sides = repair_pair(model, h, pre)
    evaluate = lambda state: branch(model, h, pre, commands, state.float()).double()
    p, t, central, q, r = [evaluate(state) for state in (mid,h[:,2],center,*sides)]
    c, n = (q+r)/2, r-q
    def margin(x):
        return ((x-c)*n).mean(-1)
    raw, teacher, truth = map(margin, (p,t,y))
    base = (p-y).square().mean((1,2)).numpy()
    def average(v):
        return v.mean(1).numpy()
    def stats(numerator, denominator):
        return ratios(100*average(numerator), average(denominator))
    unity = torch.ones_like(truth)
    vote = lambda s: torch.sign(s)
    if sweep:
        out = {}
        half_width = (sides[1]-sides[0])/2
        residual = h[:,2].double()-mid.double()
        for alpha in (.25,.75,1.,1.25):
            origin = mid.double() + alpha*residual
            lo, hi = (evaluate(origin+j*half_width) for j in (-1,1))
            chord = hi-lo
            bisector = (lo+hi)/2
            scores = [((v-bisector)*chord).mean(-1) for v in (p,t,y)]
            left, right, observed = scores
            out[str(alpha)] = {
                'opposite_judges_pct':stats((1-vote(left)*vote(right))/2,unity),
                'teacher_vote_accuracy':stats((1+vote(right)*vote(observed))/2,unity),
                'teacher_margin_relative_rms':float(right.norm()/((t-p)*chord).mean(-1).norm()),
                'distinct_preferences':int(((observed>0).any(1)&(observed<0).any(1)).sum())}
        return out
    # A strict preference opposes its affine prediction when these signs agree.
    agreement = {k:stats((1+vote(v)*vote(truth))/2, unity)
                 for k,v in [('rolled',raw),('opposite',-raw),('true_input',teacher)]}
    # Difference in true endpoint errors of the two repairs is exactly twice this margin.
    regret = {k:average(truth.abs()-vote(v)*truth) for k,v in [('rolled',raw),('opposite',-raw),('true_input',teacher)]}
    curve = margin(t)-(-3*raw)
    # Two locations can break the affine identity independently.
    along_residual = ((t - p - 4*(central-p))*n).mean(-1)
    along_tangent = (4*(central-c)*n).mean(-1)
    torch.testing.assert_close(curve, along_residual+along_tangent)
    return {'ids':ids, 'choice_accuracy':agreement,
            'opposite_matches_true_input':stats((1-vote(raw)*vote(teacher))/2,unity),
            'teacher_over_opposite':ratios(100*(regret['opposite']-regret['true_input']),base),
            'opposite_over_rolled':ratios(100*(regret['rolled']-regret['opposite']),base),
            'curvature_nrmse':float(curve.norm()/teacher.norm()),
            'residual_curvature_nrmse':float(along_residual.norm()/teacher.norm()),
            'tangent_curvature_nrmse':float(along_tangent.norm()/teacher.norm())}


if __name__ == '__main__':
    torch.set_num_threads(2)
    sweep = '--sweep' in sys.argv
    for task in (v for v in sys.argv[1:] if v!='--sweep'):
        panels = test_sets(task,set())
        m = model_for(task,panels['shared'][2].shape[-1]//5).eval().requires_grad_(False)
        result = {k:measure(m, panel, sweep) for k,panel in panels.items() if not sweep or k=='shared'}
        name = 'sweep' if sweep else 'origin'
        (HERE/f'repair-vote-{name}-{task}.json').write_text(json.dumps(result, allow_nan=False))
        s = result['shared']
        print(task, s if sweep else s['teacher_over_opposite'],flush=True)
