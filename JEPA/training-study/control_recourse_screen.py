"""Compare propagated error and its residual after a local change of the next command."""
import json
import sys
from pathlib import Path

import numpy as np
import torch
from torch import nn

from witness_switch import pair_metrics


HERE = Path(__file__).resolve().parent


def coordinates(frames):
    """Fixed PushT optical positive control. All six coordinates come from RGB."""
    shape = frames.shape[:-3]
    side = frames.shape[-2]
    yy, xx = np.mgrid[:side, :side].astype(np.float32) / side
    out = []
    for slab in np.array_split(frames.reshape(-1, side, side, 3), np.prod(shape) // 12 + 1):
        r, g, b = np.moveaxis(slab.astype(np.int16), -1, 0)
        agent = (b-r > 115) & (b-g > 65)
        block = (b-r > 22) & (b-r < 90) & (g > r+4) & (b > g+3) & (b < 220)
        def moments(mask):
            n = mask.sum((1, 2)).clip(1)
            mean = lambda f: (mask * f).sum((1, 2)) / n
            x, y = mean(xx), mean(yy)
            dx, dy = xx-x[:, None, None], yy-y[:, None, None]
            # The third central moment of a T points along its asymmetric axis.
            radius = dx**2 + dy**2
            vx, vy = mean(dx*radius), mean(dy*radius)
            norm = np.maximum(np.hypot(vx, vy), 1e-9)
            return x, y, vx/norm, vy/norm
        out.append(np.stack((*moments(agent)[:2], *moments(block)), -1))
    return torch.from_numpy(np.concatenate(out).astype(np.float32)).reshape(*shape, 6)


class Model(nn.Module):
    def __init__(self, impulse=None):
        super().__init__()
        self.step = nn.Sequential(nn.Linear(16, 96), nn.SiLU(), nn.Linear(96, 96), nn.SiLU(), nn.Linear(96, 6))
        self.register_buffer("impulse", impulse)
        if impulse is not None:
            nn.init.zeros_(self.step[-1].weight)
            nn.init.zeros_(self.step[-1].bias)

    def drift(self, z, a):
        if self.impulse is None:
            return z
        motion = a @ self.impulse[:-1]+self.impulse[-1]
        return torch.cat((z[..., :2]+motion, z[..., 2:]), -1)

    def forward(self, z, a):
        return self.drift(z, a) + self.step(torch.cat([z, a], dim=-1))


@torch.no_grad()
def screen(model, z, actions, distance):
    n, k, t, dim = actions.shape
    h = z[:, :1, 0].expand(-1, k, -1)
    for j in range(t):
        h = model(h, actions[:, :, j])
    y = z[:, :, -1]
    def score(pred, goal):
        cost = (pred[:, :, None]-goal[:, None]).square().mean(-1).numpy()
        return pair_metrics(cost, distance)
    return {tag: score(pred, goal) for tag, pred, goal in (
        ("trained", h, y), ("wrong_plan", h.roll(1, 1), y), ("wrong_goal", h, y.roll(1, 1)), ("observed", y, y))}


def directions(model, middle, action):
    # Change the mean horizontal or vertical command over its five primitive steps.
    # The metric and these two cheap, differentiable actuator probes are fixed across arms.
    with torch.no_grad():
        basis = torch.eye(2).repeat(1, 5).to(action) * .1
        plus = model(middle[:, None].expand(-1, 2, -1), action[:, None]+basis)
        minus = model(middle[:, None].expand(-1, 2, -1), action[:, None]-basis)
        b = ((plus-minus)/.2).transpose(1, 2)
        u, s, _ = torch.linalg.svd(b, full_matrices=False)
        return u * (s > 1e-5)[:, None]


@torch.no_grad()
def anchored_score(model, z, a, dist):
    def endpoints(z, a):
        h = z[:,:1,0].expand(-1,a.shape[1],-1)
        anchor = h
        for command in a.unbind(2):
            h = model(h,command)
            anchor = model.drift(anchor,command)
        return anchor, h-anchor
    ac, dc = endpoints(z[64:80], a[64:80])
    qt, dt = endpoints(z[80:], a[80:])
    y = z[80:,:,-1]
    out = {}
    for name, width in (("position",2),("whole",6)):
        v = dc[...,:width].double()
        target = (z[64:80,:,-1]-ac)[...,:width].double()
        mix = ((v*target).sum()/v.square().sum().clamp_min(1e-12)).clamp(0,1)
        pred = (qt+mix*dt)[...,:width]
        goal = y[...,:width]
        score = lambda h,g:pair_metrics((h[:,:,None]-g[:,None]).square().mean(-1).numpy(),dist[80:])
        out[name] = {"mix":mix.item(),"trained":score(pred,goal),"anchor":score(qt[...,:width],goal),
                     "raw":score((qt+dt)[...,:width],goal),"wrong_plan":score(pred.roll(1,1),goal),
                     "wrong_goal":score(pred,goal.roll(1,1))}
    return out


def experiment(anchored=False):
    with np.load(HERE/"logged-forks-raw-pusht.npz") as f:
        z = coordinates(f["frames"])
        actions = torch.from_numpy(f["actions"])
        groups, distance = f["groups"], f["dist"]
    assert len(set(groups)) == len(z) == 112
    # Equal position units, rotation in fixed image-length units. No physical labels in fit.
    z[..., -2:] *= .12
    z *= 4
    impulse = None
    if anchored:
        x = actions[:64].reshape(-1,10).double()
        y = (z[:64,:,1:,:2]-z[:64,:,:-1,:2]).reshape(-1,2).double()
        impulse = torch.linalg.lstsq(torch.cat([x, torch.ones_like(x[:,:1])],1),y).solution.float()
    pack = {"train": groups[:64].tolist(), "test": groups[80:].tolist(), "arms": {}}
    for seed in (117, 941, 2027):
        for mode in ("two", "irreducible", "removable", "permuted", "total"):
            torch.manual_seed(seed)
            model = Model(impulse)
            opt = torch.optim.AdamW(model.parameters(), lr=.001)
            gen = torch.Generator().manual_seed(seed+315)
            for step in range(700):
                traj = torch.randint(384, (48,), generator=gen)
                t = torch.randint(4, (48,), generator=gen)
                i, j = traj//6, traj%6
                true = z[i, j, t+1]
                mid = model(z[i, j, t], actions[i, j, t])
                next_action = actions[i, j, t+1]
                pred = model(mid, next_action)
                loss = (mid-true).square().mean() + (pred-z[i, j, t+2]).square().mean()
                if mode != "two":
                    u = directions(model, true, next_action)
                    if mode == "permuted":
                        u = u.roll(1, 0)
                    # Only the early state writer is trained by this term.
                    from torch.func import functional_call
                    fixed = {k:v.detach() for k,v in model.named_parameters()}
                    d = functional_call(model, fixed, (mid, next_action))-model(true, next_action).detach()
                    removed = (u @ (u.transpose(1,2) @ d.unsqueeze(2))).squeeze(2)
                    v = d if mode=="total" else removed if mode=="removable" else d-removed
                    weight = (d.detach().norm()/v.detach().norm().clamp_min(1e-6)).clamp(max=10)
                    loss = loss + weight.square()*v.square().mean()
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1, error_if_nonfinite=True)
                opt.step()
            scores = screen(model, z[80:], actions[80:], distance[80:])
            if anchored:
                scores["calibrated"] = anchored_score(model,z,actions,distance)
            pack["arms"].setdefault(mode, {})[str(seed)] = scores
            print(seed,mode, sum(scores["trained"]["correct"])/sum(scores["trained"]["trials"]),flush=True)
    dest = "control-recourse-anchored.json" if anchored else "control-recourse-screen.json"
    (HERE/dest).write_text(json.dumps(pack,allow_nan=False))


if __name__ == "__main__":
    torch.set_num_threads(1)
    experiment("--anchored" in sys.argv)
