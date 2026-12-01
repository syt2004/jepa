"""Can unlabeled action alternatives reduce noise in two-step credit to the middle state?"""
import json
import sys
import numpy as np
import torch

from action_plane_summary import summarize
from forecast_rotation import training_data
from goal_log_odds import rollout
from method_pilot import HERE, SEEDS, model_for
from native_twelve_geometry import native_bank
from trace_offset import test_sets
from witness_switch import pair_metrics


def signals(model, history, pre, middle, real, commands, targets):
    """One vector per (start, action). The second reader is fixed for both derivatives."""
    n, k, _ = commands.shape
    def expand(t):
        return t.repeat_interleave(k, 0)
    actions = model.action_encoder(torch.cat((expand(pre), commands.flatten(0, 1)[:, None]), 1)).detach()
    def read(m):
        return model.predict(torch.cat((expand(history), m[:, None]), 1), actions)[:, -1]
    m = expand(middle.detach()).requires_grad_()
    pred = read(m)
    with torch.no_grad():
        teacher = read(expand(real))
    def pull(diff, retain):
        return torch.autograd.grad(pred, m, diff.detach() * (2 / pred.shape[-1]), retain_graph=retain)[0].reshape(n, k, -1)
    proxy = pull(pred - teacher, targets is not None)
    actual = None if targets is None else pull(pred - targets.flatten(0, 1), False)
    return proxy.detach(), actual


def center(x):
    return x - x.mean(1, keepdim=True)


def reduction(base, trial):
    w = np.random.default_rng(7816).multinomial(len(base), np.full(len(base), 1/len(base)), 4000)
    def rate(b, t):
        return 100 * (1-t/b)
    ci = np.quantile(rate(w@base, w@trial), [.025,.975])
    return [float(rate(base.sum(), trial.sum())), *ci.tolist()]


def mechanism(model, panel):
    ids,h,pre,cmd,y,_ = panel
    with torch.no_grad():
        m = model.predict(h[:,:2],model.action_encoder(pre))[:,-1]
    proxy, actual = signals(model,h[:,:2],pre,m,h[:,2],cmd,y)
    g,s = center(actual.double()),center(proxy.double())
    def energy(x):
        return x.square().sum(-1).mean(1).numpy()
    base = energy(g)
    # Mean of one independent proxy draw has variance Var(S). Full menu is exact.
    budgets = {'all':energy(g-s),'one':energy(g-s)+energy(s)}
    # Exact average over uniformly permuted proxy labels.
    budgets['permuted_all'] = base+energy(s)
    # Optimistic ceiling even if each start can tune its own scalar using real branches.
    ss = s.square().sum((1,2))
    beta = (s*g).sum((1,2))/ss.clamp_min(1e-30)
    budgets['oracle_scalar_all'] = energy(g-beta[:,None,None]*s)
    return {'starts':len(ids),'actions':cmd.shape[1],
            'action_fraction':float(base.sum()/energy(actual.double()).sum()),
            'reduction_pct':{k:reduction(base,v) for k,v in budgets.items()}}


def train(model,z,u,seed,mode):
    gen = torch.Generator().manual_seed(seed)
    head = model.pred_proj.net[-1]
    head.requires_grad_(True)
    opt = torch.optim.AdamW(head.parameters(),lr=5e-5,weight_decay=.001)
    for step in range(16):
        rows = torch.randperm(len(z),generator=gen)[:16]
        t = torch.randint(3,(16,1),generator=gen)+torch.arange(4)
        x,raw = z[rows[:,None],t],u[rows[:,None],t[:,:3]]
        a = model.action_encoder(raw)
        teacher = model.predict(x[:,:3],a)
        mid = teacher[:,1]
        pred = model.predict(torch.cat((x[:,:2],mid[:,None]),1),a)[:,-1]
        loss = (teacher-x[:,1:]).square().mean()+(pred-x[:,3]).square().mean()
        # Every arm executes the same counterfactual calls, with identical mini-batches.
        alt = raw[:,2].roll(1,0)
        cmds = torch.stack((raw[:,2],alt),1)
        s,_ = signals(model,x[:,:2],raw[:,:2],mid,x[:,2],cmds,None)
        diff = s[:,1]-s[:,0]
        if mode=='permuted':
            diff = diff.roll(1,0)
        if mode!='ordinary':
            loss = loss+(mid*diff.detach()).sum(-1).mean()
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(head.parameters(),1.)
        opt.step()
    head.requires_grad_(False)


def run(task):
    native = native_bank(task)
    tests = test_sets(task,set(native[0]))
    ids,z,u = training_data(task,set())
    assert all(set(ids).isdisjoint(p[0]) for p in [native,*tests.values()])
    m = model_for(task,u.shape[-1]//5).eval().requires_grad_(False)
    out = {'mechanism':{tag:mechanism(m,p) for tag,p in tests.items()}}
    head = m.pred_proj.net[-1]
    init = {k:v.detach().clone() for k,v in head.state_dict().items()}
    panels = {'six':tests['natural'],'twelve':native}
    rows = {tag:{} for tag in panels}
    for seed in SEEDS:
        for mode in ('ordinary','matched','permuted'):
            head.load_state_dict(init)
            train(m,z,u,seed,mode)
            with torch.no_grad():
                for tag,(_,h,pre,cmd,y,d) in panels.items():
                    p = rollout(m,h,pre,cmd)
                    cost = (p.double()[:,:,None]-y.double()[:,None]).square().mean(-1)
                    rows[tag].setdefault(mode,[]).append(pair_metrics(cost.numpy(),d))
    out['physical'] = {tag:{ref:summarize(v,ref) for ref in ('ordinary','permuted')} for tag,v in rows.items()}
    out['seeds'] = list(SEEDS)
    out['ids'] = {tag:p[0] for tag,p in panels.items()}
    (HERE/f'action-gradient-variate-{task}.json').write_text(json.dumps(out,allow_nan=False))
    print(task,json.dumps(out['mechanism']['shared']),out['physical']['twelve']['ordinary']['matched'],flush=True)


if __name__=='__main__':
    torch.set_num_threads(2)
    for name in sys.argv[1:]:
        run(name)
