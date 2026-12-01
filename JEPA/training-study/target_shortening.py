"""Separate target-side credit that shortens a logged transition from label-free motion expansion."""
import json
import sys

import numpy as np
import torch

from action_plane_summary import summarize
from forecast_rotation import branch,training_data
from goal_log_odds import rollout
from method_pilot import HERE,SEEDS,model_for
from native_twelve_geometry import native_bank
from prefix_news_probe import ratios
from protected_pixels import SIGReg
from trace_offset import test_sets
from witness_switch import pair_metrics


def partition(pred,previous,target):
    motion = target-previous
    unit = torch.nn.functional.normalize(motion,dim=-1,eps=1e-12)
    signed = ((target-pred)*unit).sum(-1,keepdim=True)
    return unit,signed


def routed_loss(pred,previous,target,mode):
    loss = (pred-target).square().mean()
    if mode=='ordinary':
        return loss
    unit,s = partition(pred.detach(),previous.detach(),target.detach())
    if mode=='shuffled':
        # Keep each transition direction, but assign its share from a different whole trajectory.
        s = s.roll(1,dims=0)
    routed = s.clamp_min(0)*unit
    v = previous-target
    return loss+((v-v.detach())*routed).mean()


def run(task):
    ids,z,u = training_data(task,set())
    panels = test_sets(task,set())
    panels['twelve'] = native_bank(task)
    assert all(set(ids).isdisjoint(v[0]) for v in panels.values())
    m = model_for(task,u.shape[-1]//5).eval().requires_grad_(False)
    reg = SIGReg(num_proj=128)
    d = z.shape[-1]
    eye = torch.eye(d,dtype=torch.double)
    result = {'panels':{},'train':[]}
    scores = {tag:{} for tag in panels}
    stats = {tag:{} for tag in panels}
    for seed in SEEDS:
        ix = torch.randperm(len(ids),generator=torch.Generator().manual_seed(seed))[:80]
        frozen = torch.cat([z[ix,t:t+4] for t in range(3)])
        ac = m.action_encoder(torch.cat([u[ix,t:t+3] for t in range(3)]))
        mat = eye.clone().requires_grad_()
        frame = (frozen.double()@mat).float()
        prev,y = frame[:,:3],frame[:,1:]
        p = m.predict(prev,ac)
        torch.manual_seed(seed)
        main = (p-y).square().mean()+.09*reg(frame.transpose(0,1))
        g = torch.autograd.grad(main,mat,retain_graph=True)[0]
        gt = torch.autograd.grad((p.detach()-y).square().mean(),mat)[0]
        previous,target,pred = prev.detach().double(),y.detach().double(),p.detach().double()
        unit,s = partition(pred,previous,target)
        def addition(weight):
            return (target-previous).reshape(-1,d).T@(unit*weight).reshape(-1,d)/target.numel()
        inward = addition(s.clamp_min(0))
        shuffled = addition(s.clamp_min(0).roll(1,dims=0))
        shuffled *= inward.norm()/shuffled.norm().clamp_min(1e-20)
        uniform = eye*torch.trace(inward)/d
        torch.testing.assert_close(inward,inward.T)
        assert torch.linalg.eigvalsh(inward).min() >= -1e-14
        # Check factor of two, routing signs, and which graph edges receive gradients.
        test_mat = eye.clone().requires_grad_()
        chk = frozen.double()@test_mat
        standard = (pred-chk[:,1:]).square().mean()
        corrected = routed_loss(pred,chk[:,:3],chk[:,1:],'protected')
        torch.testing.assert_close(torch.autograd.grad(corrected-standard,test_mat)[0],-inward)
        sx = frozen.flatten(0,1).double()
        rate = .05*(target-pred).square().mean().sqrt()/(sx@g).square().mean().sqrt()
        transforms = {'native':eye,'target':eye-rate*gt,'ordinary':eye-rate*g,
                      'routed':eye-rate*(g-inward),'shuffled':eye-rate*(g-shuffled),
                      'uniform':eye-rate*(g-uniform),'stop':eye-rate*(g-gt)}
        result['train'].append({'seed':seed,'inward_fraction':float((s>0).double().mean()),
                                'removed_over_total_norm':float(inward.norm()/g.norm())})
        for tag,(_,h,pre,acts,end,phys) in panels.items():
            Y = end.double()
            cent = lambda v:v-v.mean(1,keepdim=True)
            per = lambda v:v.flatten(1).mean(1).numpy()
            yc = cent(Y)
            p0 = rollout(m,h,pre,acts).double()
            stats[tag].setdefault('base_scatter',[]).append(per(yc.square()))
            stats[tag].setdefault('latent_shortening',[]).append(per((yc-cent(p0))*yc))
            if h.shape[1]>=3:
                true_mid = branch(m,h,pre,acts,h[:,2]).double()
                stats[tag].setdefault('true_input_shortening',[]).append(per((yc-cent(true_mid))*yc))
            for k,t in transforms.items():
                yy = Y@t
                hh = (h.double()@t).float()
                pp = rollout(m,hh,pre,acts).double()
                score = (pp[:,:,None]-yy[:,None]).square().mean(-1)
                scores[tag].setdefault(k,[]).append(pair_metrics(score.numpy(),phys))
                stats[tag].setdefault(k,[]).append(per(cent(yy).square()))
    for tag,rows in scores.items():
        means = {k:np.mean(v,0) for k,v in stats[tag].items()}
        base = means['base_scatter']
        row = {'ids':panels[tag][0],'independent_target_contraction':ratios(means['latent_shortening'],base),
               'actual_scatter_change_pct':{k:ratios(100*(means[k]-base),base) for k in rows},
               'physical':{k:summarize(rows,k)['routed'] for k in rows}}
        if 'true_input_shortening' in means:
            row['true_input_contraction'] = ratios(means['true_input_shortening'],base)
        result['panels'][tag] = row
    (HERE/f'target-shortening-{task}.json').write_text(json.dumps(result,allow_nan=False))
    print(task,result['panels']['shared']['true_input_contraction'],result['panels']['twelve']['physical']['ordinary'],flush=True)


if __name__=='__main__':
    torch.set_num_threads(2)
    for name in sys.argv[1:]:
        run(name)
