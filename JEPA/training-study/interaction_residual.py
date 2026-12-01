"""Train on the endpoint residual associated with middle error by next command."""
import json
import sys

import numpy as np
import torch

from method_pilot import HERE, SEEDS


def span(x, limit=None):
    u, s, _ = torch.linalg.svd(x, full_matrices=False)
    if limit is not None:
        u, s = u[:, :limit], s[:limit]
    return u[:, s > 1e-7 * s[0].clamp_min(1e-12)]


@torch.no_grad()
def contrast(error, command):
    e, a = [span(x.double()-x.double().mean(0), 2) for x in (error,command)]
    main = span(torch.cat((torch.ones_like(error[:, :1], dtype=torch.double), e, a), 1))
    products = (e[:, :, None]*a[:, None]).flatten(1)
    if not products.shape[1]:
        return products.to(error)
    remainder = products-main@(main.T@products)
    if remainder.norm() < 1e-8*products.norm():
        return remainder[:, :0].to(error)
    return span(remainder).to(error)


def endpoint_loss(q, target, middle, true_middle, action, mode, paired=False):
    residual = q-target
    ordinary = residual.square().mean()
    if mode == 'ordinary':
        return ordinary
    error = middle-true_middle
    if mode == 'foreign':
        error = error.roll(2 if paired else 1, 0)
    basis = contrast(error, action)
    if not basis.shape[1]:
        return ordinary
    moment = (basis.T@residual).square().mean()
    return (ordinary+moment)/2


class PastErrors:
    """Estimate the conditional error from recent, distinct training trajectories."""
    def __init__(self):
        self.batches = []
        self.audit = []

    @torch.no_grad()
    def estimate(self, context, commands, mid, true_mid, ids, permute, prefix_only=False):
        # Input to the estimator ends before the action whose effect is tested.
        blocks = [context.flatten(1),commands.flatten(1)]
        if not prefix_only:
            blocks.append(mid)
        key = torch.cat([v.detach().double()/v.shape[1]**.5 for v in blocks], 1)
        error = (mid-true_mid).detach().double()
        estimate = None
        if self.batches:
            xs, ys, groups = (torch.cat(v) for v in zip(*self.batches))
            keep = ~torch.isin(groups, ids)
            xs, ys = xs[keep], ys[keep]
            if len(xs) >= 16:
                if permute:
                    ys = ys.roll(len(ys)//2, 0)
                dist = torch.cdist(xs,xs).square()
                width = dist.median().clamp_min(1e-9)
                k = (-dist/width).exp()
                k.diagonal().add_(1.)
                weights = (-torch.cdist(key,xs).square()/width).exp()
                estimate = ys.mean(0) + weights@torch.linalg.solve(k,ys-ys.mean(0))
                self.audit.append([float((error-estimate).square().mean()),
                                   float((error-ys.mean(0)).square().mean())])
        self.batches.append((key,error,ids.clone()))
        self.batches = self.batches[-8:]
        return None if estimate is None else estimate.to(mid)


def causal_loss(memory, q, target, context, commands, mid, true_mid, action, ids, mode):
    e = memory.estimate(context,commands,mid,true_mid,ids,mode == 'causal_foreign',
                        prefix_only=mode.startswith('replicated_prefix'))
    if e is None:
        return (q-target).square().mean()
    if mode.startswith('replicated'):
        basis = contrast(e,action)
        cross = between_groups(basis,ids)
        if mode.endswith('_foreign'):
            # Preserve the entire spectrum, zero within-pose blocks, and
            # distribution of weights. Rotate the assignment of complete poses.
            shift = 2 if ids[0] == ids[1] else 1
            cross = cross.roll((shift,shift),(0,1))
        residual = q-target
        return residual.square().mean()+((cross@residual)*residual).mean()
    return endpoint_loss(q,target,e,torch.zeros_like(e),action,'mixed')


def between_groups(basis,ids):
    p = basis@basis.T
    return p.masked_fill(ids[:,None] == ids[None],0.)


def pixels(task, causal=False, replicated=False, prefix=False):
    from shared_goal_pixels import prepare, score
    from protected_pixels import images, SIGReg
    from spatial_reference import make_spatial
    z,u,ids,held,bank = prepare(task)
    for seed in SEEDS:
        gen = torch.Generator().manual_seed(seed+1301)
        batches = [(torch.randperm(len(z), generator=gen)[:16],
                    torch.randint(3, (16,1), generator=gen)+torch.arange(4)) for _ in range(256)]
        modes = ('replicated','replicated_foreign') if replicated else ('causal','causal_foreign') if causal else ('mixed','foreign')
        if prefix:
            modes = ('replicated_prefix','replicated_prefix_foreign')
        for mode in modes:
            torch.manual_seed(seed)
            model = make_spatial(u.shape[-1])
            reg = SIGReg(num_proj=128)
            opt = torch.optim.AdamW(model.parameters(), lr=4e-4, weight_decay=.001)
            memory = PastErrors()
            for j,(ix,t) in enumerate(batches):
                model.train()
                emb = model.encode({'pixels': images(z[ix[:,None],t])})['emb']
                raw = u[ix[:,None],t[:,:3]]
                ac = model.action_encoder(raw)
                pred = model.predict(emb[:,:3],ac)
                torch.manual_seed(seed*1103+j)
                base = (pred-emb[:,1:]).square().mean()+.09*reg(emb.transpose(0,1))
                model.pred_proj.eval()
                mid = model.predict(emb[:,:2],ac[:,:2])[:,-1]
                q = model.predict(torch.cat((emb[:,:2],mid[:,None]),1),ac)[:,-1]
                if causal or replicated or prefix:
                    end = causal_loss(memory,q,emb[:,3],emb[:,:2],raw[:,:2],mid,emb[:,2],raw[:,2],ix,mode)
                else:
                    end = endpoint_loss(q,emb[:,3],mid,emb[:,2],raw[:,2],mode)
                loss = base+end
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
                opt.step()
            out = dict(scores=score(model,bank),test=held.tolist(),train=ids.tolist(),seed=seed,mode=mode,audit=memory.audit)
            (HERE/f'interaction-residual-{task}-{seed}-{mode}.json').write_text(json.dumps(out,allow_nan=False))
            print(task,seed,mode,flush=True)


if __name__ == '__main__':
    torch.set_num_threads(1)
    pixels(sys.argv[1],'--causal' in sys.argv[2:],'--replicated' in sys.argv[2:],'--prefix' in sys.argv[2:])
