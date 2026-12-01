"""Cross the origin of a preference label with the input that receives its update."""
import json
import sys

import numpy as np
import torch

from action_moment import collect
from action_plane_summary import summarize
from forecast_rotation import branch, training_data
from goal_log_odds import rollout
from matched_repair_choice import repair_pair
from method_pilot import HERE, SEEDS, model_for
from native_twelve_geometry import native_bank
from prefix_news_probe import ratios
from repair_vote_step import adjustment, probes, signed
from trace_offset import test_sets
from witness_switch import pair_metrics


@torch.no_grad()
def run(task):
    ids, z, u = training_data(task, set())
    panels = test_sets(task, set())
    panels['twelve'] = native_bank(task)
    assert set(panels['shared'][0]).isdisjoint(panels['twelve'][0])
    assert all(set(ids).isdisjoint(p[0]) for p in panels.values())
    model = model_for(task, u.shape[-1]//5).eval().requires_grad_(False)
    head = model.pred_proj.net[-1]
    w, b = head.weight.clone(), head.bias.clone()
    training = []
    for t in range(3):
        h, a = z[:,t:t+3], u[:,t:t+3]
        mid, c, n = probes(model,h,a[:,:2],a[:,2:])
        ac = model.action_encoder(a)
        features = [collect(model, torch.cat((h[:,:2], state[:,None]),1), ac) for state in (mid, h[:,2])]
        predictions = [head(f.float()).double() for f in features]
        training.append((*features,*predictions,z[:,t+3].double(),c[:,0],n[:,0]))
    columns = [torch.stack(v,1) for v in zip(*training)]
    frozen = {}
    for tag, (_,h,pre,a,y,phys) in panels.items():
        if h.shape[1]<3:
            continue
        mid, _, sides = repair_pair(model,h,pre)
        p, q, r = [branch(model,h,pre,a,s.float()).double() for s in (mid,*sides)]
        gap = (q-y).square().mean(-1)-(r-y).square().mean(-1)
        frozen[tag] = ((q+r)/2,r-q,gap,(p-y).square().mean((1,2)).numpy())
    plans = {k:{} for k in panels}
    regrets = {k:{} for k in frozen}
    strengths = []
    for seed in SEEDS:
        pick = torch.randperm(len(ids),generator=torch.Generator().manual_seed(seed))[:80]
        xp, xt, p, t, y, c, n = [col[pick].flatten(0,1) for col in columns]
        xp, xt = [torch.cat((v,torch.ones_like(v[:,:1])),1) for v in (xp,xt)]
        gp = (y-p).T @ xp
        norm = .1*(y-p).norm()*gp.norm()/(xp@gp.T).norm()
        vp, vt = [adjustment(j,y,c,n) for j in (p,t)]
        steps = {'native':torch.zeros_like(gp), 'ordinary':gp, 'factual_mse':(y-t).T@xt,
                 'roll_to_roll':vp.T@xp, 'roll_to_true':vp.T@xt,
                 'true_to_roll':vt.T@xp, 'true_to_true':vt.T@xt,
                 'true_shuffled':adjustment(t,y,c,n.roll(3,0)).T@xt}
        strengths.append({'roll_disagrees':float((vp.norm(dim=-1)>0).double().mean()),
                          'true_disagrees':float((vt.norm(dim=-1)>0).double().mean())})
        for mode, direction in steps.items():
            delta = direction * (norm / direction.norm().clamp_min(1e-30))
            head.weight.copy_(w+delta[:,:-1].to(w))
            head.bias.copy_(b+delta[:,-1].to(b))
            for tag, (_,h,pre,a,y,phys) in panels.items():
                yp = rollout(model,h,pre,a).double()
                costs = (yp[:,:,None]-y[:,None].double()).square().mean(-1)
                plans[tag].setdefault(mode,[]).append(pair_metrics(costs.numpy(),phys))
                if tag in frozen:
                    center, chord, gap, _ = frozen[tag]
                    teacher = branch(model,h,pre,a,h[:,2]).double()
                    sign = signed(teacher,center,chord)[:,:,0].sign()
                    regret = (gap.abs()-sign*gap)/2
                    regrets[tag].setdefault(mode,[]).append(regret.mean(1).numpy())
    out = {'seeds':list(SEEDS), 'train_disagreement':strengths, 'panels':{}}
    candidate = 'true_to_true'
    for tag, rows in plans.items():
        data = {'ids':panels[tag][0], 'physical':{k:summarize(rows,k)[candidate] for k in rows}}
        if tag in frozen:
            means = {k:np.mean(v,0) for k,v in regrets[tag].items()}
            data['teacher_regret_saved_pct'] = {k:ratios(100*(v-means[candidate]),frozen[tag][-1]) for k,v in means.items()}
        out['panels'][tag] = data
    (HERE/f'repair-vote-teacher-{task}.json').write_text(json.dumps(out,allow_nan=False))
    print(task,'ordinary',out['panels']['shared']['physical']['ordinary'],'twelve',out['panels']['twelve']['physical']['ordinary'],flush=True)


if __name__ == '__main__':
    torch.set_num_threads(2)
    for name in sys.argv[1:]:
        run(name)
