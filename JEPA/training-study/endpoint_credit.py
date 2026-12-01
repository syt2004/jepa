"""Withhold the part of an endpoint residual predictable by the direct readout on other trajectories."""
import json
import sys

import numpy as np
import torch

from channel_reference import evaluate, prepare
from dropout_credit_pixels import objective, setup
from forecast_rotation import training_data
from method_pilot import HERE, model_for, panel
from prefix_news_probe import ratios
from protected_pixels import images, resize, SIGReg
from target_shortening_replication import compare


SEEDS = (523, 1537, 3929, 6151, 8191, 12007)


def features(model, context, actions):
    hidden = model.predictor(context, actions)
    head_input = model.pred_proj.net[:-1](hidden.flatten(0, 1)).reshape(*hidden.shape[:2], -1)
    return head_input[:, -1]


def ridge_predict(train, labels, query, penalty):
    xc = train - train.mean(0)
    return labels.mean(0) + ((query - train.mean(0)) @ xc.T) @ torch.linalg.solve(
        xc @ xc.T + penalty * torch.eye(len(train), dtype=train.dtype, device=train.device), labels-labels.mean(0))


@torch.no_grad()
def held_prediction(x, labels, mode, check=False):
    if mode == 'mean':
        return (labels.sum(0) - labels) / (len(labels)-1)
    if mode == 'shuffle':
        x = x.roll(1, 0)
    x, labels = x.double(), labels.double()
    centered = x - x.mean(0)
    gram = centered @ centered.T
    penalty = gram.diag().mean().clamp_min(1e-10)
    ident = torch.eye(len(x), dtype=x.dtype, device=x.device)
    hat = torch.linalg.solve(gram+penalty*ident, gram) + 1/len(x)
    coefficients = hat.clone()
    coefficients.fill_diagonal_(0.)
    coefficients /= (1-hat.diag())[:, None]
    predicted = coefficients @ labels
    if check:
        explicit = ridge_predict(x[1:], labels[1:], x[:1], penalty)
        torch.testing.assert_close(predicted[0], explicit[0], atol=1e-7, rtol=1e-7)
        torch.testing.assert_close(coefficients.sum(1), torch.ones_like(penalty).expand(len(x)))
    return predicted


def training_loss(model, z, actions, mode):
    first = model.predict(z[:, :3], actions)
    mid = first[:, 1]
    h = features(model, torch.cat((z[:, :2], mid[:, None]), 1), actions)
    end = model.pred_proj.net[-1](h)
    loss = ((first-z[:,1:]).square().mean() + (end-z[:,3]).square().mean()) / 2
    estimate = held_prediction(h.detach(), (end-z[:,3]).detach(), mode).to(end)
    correction, = torch.autograd.grad(end, mid, estimate/end.numel(), retain_graph=True)
    return loss - ((mid-mid.detach()) * correction.detach()).sum()


def logged_probe(task):
    ids, z, u = training_data(task, set())
    hz, hu, test = panel(task, HERE/f'fresh-{task}.npz')
    assert set(ids).isdisjoint(test)
    model = model_for(task, u.shape[-1]//5).eval().requires_grad_(False)
    def measure(z, u):
        actions = model.action_encoder(u[:,:3])
        mid = model.predict(z[:,:2], actions[:,:2])[:,-1].detach().requires_grad_()
        phi = features(model, torch.cat((z[:,:2],mid[:,None]),1), actions)
        future = model.pred_proj.net[-1](phi)
        oracle = model.predict(z[:,:3], actions)[:,-1]
        return phi.detach().double(), (future-z[:,3]).detach().double(), (oracle-z[:,3]).double(), future, mid
    train, residual, _, _, _ = measure(z, u)
    query, total, direct, future, mid = measure(hz, hu)
    def pull(signal):
        return torch.autograd.grad(future, mid, signal.to(future), retain_graph=True)[0].detach().double()
    ref = pull(direct)
    square = lambda v: v.square().mean(-1).numpy()
    errs = {k: [] for k in ('matched','shuffle','mean','zero')}
    sizes = {k: [] for k in errs}
    draws = torch.randperm(len(ids), generator=torch.Generator().manual_seed(54172)).split(12)
    for ix in draws:
        if len(ix) != 12:
            continue
        x, r = train[ix], residual[ix]
        penalty = (x-x.mean(0)).square().sum(1).mean().clamp_min(1e-10)
        held_prediction(x, r, 'matched', check=True)
        for k, predicted in [('matched', ridge_predict(x,r,query,penalty)),
                             ('shuffle', ridge_predict(x.roll(1,0),r,query,penalty)),
                             ('mean', r.mean(0).expand_as(total)), ('zero', torch.zeros_like(total))]:
            sizes[k].append(square(direct-predicted))
            errs[k].append(square(ref-pull(predicted)))
    def gains(rows):
        means = {k: np.mean(v,0) for k,v in rows.items()}
        return {k: ratios(100*(v-means['matched']), means['zero']) for k,v in means.items()}
    return {'held':test.tolist(), 'fitting':ids.tolist(), 'batches':len(errs['zero']),
            'factual_target_error_removed':gains(sizes), 'middle_gradient_error_removed':gains(errs)}


def run(task):
    diagnostic = logged_probe(task)
    px, u, ids, test, bank = prepare(task)
    x = resize(px[:64])
    del px
    rows = {}
    for seed in SEEDS:
        for mode in ('two_step','matched','mean','shuffle','single'):
            torch.manual_seed(seed)
            model = setup(u.shape[-1])
            opt = torch.optim.AdamW(model.parameters(), lr=4e-4, weight_decay=.001)
            reg = SIGReg(num_proj=128)
            gen = torch.Generator().manual_seed(seed+791)
            for j in range(72):
                ix = torch.randperm(64, generator=gen)[:12]
                t = torch.randint(3,(12,1),generator=gen) + torch.arange(4)
                model.train()
                torch.manual_seed(50177*seed+j)
                out = model.encode({'pixels':images(x[ix[:,None],t]), 'action':u[ix[:,None],t[:,:3]]})
                z, a = out['emb'], out['act_emb']
                main = objective(model,z,a,mode) if mode in ('two_step','single') else training_loss(model,z,a,mode)
                torch.manual_seed(seed*139+j)
                loss = main + .09*reg(z.transpose(0,1))
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
                opt.step()
            rows.setdefault(mode,[]).append(evaluate(model,bank))
        print(task, seed, flush=True)
    result = {'diagnostic':diagnostic, 'seeds':SEEDS, 'steps':72, 'train_ids':ids[:64].tolist(),
              'test_ids':test.tolist(), 'counts':rows, 'accuracy':{
                  name:compare(dict(rows, protected=rows['matched']), name) for name in rows}}
    (HERE/f'endpoint-credit-{task}.json').write_text(json.dumps(result,allow_nan=False))
    print(task, result['accuracy']['two_step'], flush=True)


if __name__=='__main__':
    torch.set_num_threads(2)
    for task in sys.argv[1:]:
        run(task)
