"""Does the first sampling bank explain which successful plans CEM will damage?"""
import sys

import numpy as np
import torch
from torch.nn import functional as F

from action_bounds import dump
from alias_start import OUT, load
from gradient_conflict import costs
from loss import forecast
from path_margin_report import describe, weights
from prospective import model_for
from time_warning import TASKS


def archive(task, cohort):
    if cohort == "suffix":
        folder = OUT / ("repeat-" + task)
        inputs = folder / "input.npz"
        plans = np.load(folder / "starts.npy")
        cases = [(r["index"], r) for r in load(folder / "forecast.json") if "index" in r]
        seeds = (691207, 347843)
    else:
        folder = OUT / ("value-" + task)
        inputs = OUT.parent / "timing" / task / "observations.npz"
        plans = np.load(folder / "actions.npy")
        cases = [(r["i"], r) for r in load(folder / "forecast.json") if all(r["before"])]
        seeds = (863591, 349129)
    with np.load(inputs) as z:
        pack = dict(z)
    for i, r in cases:
        q = r["q"]
        assert pack["eps"][q] == r["episode"]
        files = [folder / f"search-{s}-{i}.json" for s in seeds] if cohort == "suffix" else [
            folder / f"result-{i}.json", folder / f"repeat-{seeds[1]}-{i}.json"]
        runs = [load(f) for f in files]
        assert all(v["episode"] == r["episode"] for v in runs)
        key = "first" if cohort == "suffix" else "full"
        yield (pack, r, plans[i], [s + (i if cohort == "suffix" else q) for s in seeds],
               np.array([v["actions"] for v in runs]), [v[key] for v in runs])


def gradients(model, pack, q, initial, temperature):
    center = torch.tensor((initial-pack["mean"])/pack["sd"], dtype=torch.float32).reshape(2,5,-1)
    h = torch.from_numpy(pack["start"][q]).reshape(1,1,-1)
    g = torch.from_numpy(pack["goal"][q]).reshape(1,-1)
    center.requires_grad_()
    end, early = costs(model, h.expand(2,-1,-1), g[:,None], center, temperature)
    a = torch.autograd.grad(end.sum(), center, retain_graph=True)[0].flatten(1)
    b = torch.autograd.grad(early.sum(), center)[0].flatten(1)
    assert torch.all(a.norm(dim=1)>0) and torch.all(b.norm(dim=1)>0)
    return h, g, center.detach(), F.normalize(a), F.normalize(b)


@torch.inference_mode()
def movement(model, h, g, center, a, b, seed):
    gen = torch.Generator().manual_seed(seed)
    noise = torch.randn((300,*center.shape[1:]), generator=gen)
    noise[0] = 0
    flat = noise.flatten(1)
    predicted = (a @ flat.T).topk(30, largest=False).indices
    output = []
    for arm in (0,1):
        candidate = center[arm] + noise
        cost = (forecast(model, h.expand(300,-1,-1), candidate)-g).square().sum(-1)
        chosen = cost.topk(30,largest=False).indices
        projected = flat @ b[arm]
        output.append([projected[predicted[arm]].mean().item(), projected[chosen].mean().item(),
                       len(set(chosen.tolist()) & set(predicted[arm].tolist()))])
    return np.array(output)


def run(task):
    torch.set_num_threads(1)
    temp = load(OUT.parent/"first-hit"/task/"forecast.json")["temperature"]
    model = None
    rows = []
    for cohort in ("suffix","rotated"):
        for p,r,plans,seeds,final,times in archive(task,cohort):
            if model is None:
                model = model_for(task,len(p["sd"])).requires_grad_(False)
            h,g,center,a,b = gradients(model,p,r["q"],plans,temp)
            scores = np.stack([movement(model,h,g,center,a,b,s) for s in seeds])
            edits = ((final - plans[None])/p["sd"]).reshape(2,2,-1)
            projected = (edits*b.numpy()[None]).sum(-1)
            rows.append(dict(task=task,cohort=cohort,episode=r["episode"],group=r["group"],
                             seeds=seeds,times=times,forecast=scores[:,:,0].tolist(),
                             first=scores[:,:,1].tolist(),overlap=scores[:,:,2].tolist(),final=projected.tolist()))
    dump(OUT/f"seed-risk-{task}.json",rows)


def summarize(rows):
    w = weights(rows)
    w /= w.sum(axis=1,keepdims=True)
    def field(key):
        return np.array([r[key] for r in rows],dtype=float)
    def estimate(x):
        return describe(w @ x.reshape(len(rows),-1).mean(1))
    p, first, final, hit = field("forecast"),field("first"),field("final"),(field("times")>0).astype(float)
    def difference(x):
        return x[:,1,:]-x[:,0,:]
    ds = np.sign(difference(p))
    dh = difference(hit)
    gain = -ds*dh/2
    def agree(a,b):
        return estimate((1+np.sign(difference(a))*np.sign(difference(b)))/2)
    return dict(pairs=len(rows), actions=2*len(rows), groups=len({(r["task"],r["group"]) for r in rows}),
                successes=hit.sum(axis=(0,2)).astype(int).tolist(),different=int(np.abs(dh).sum()),
                correct=int((gain>0).sum()), gain=estimate(gain),first_choice_agreement=agree(p,first),
                final_choice_agreement=agree(p,final),first_to_final=agree(first,final),
                first_oracle_seed_gain=estimate(-np.sign(difference(first))*dh/2),
                seed_specific_plan_gain=estimate(-np.sign(p[:,:,1]-p[:,:,0])*(hit[:,:,1]-hit[:,:,0])/2),
                overlap=estimate(field("overlap")))


def report():
    rows = sum([load(OUT/f"seed-risk-{t}.json") for t in TASKS],[])
    out = {"all":summarize(rows)}
    for field in ("cohort","task"):
        out[field] = {v:summarize([r for r in rows if r[field]==v]) for v in sorted({r[field] for r in rows})}
    dump(OUT/"seed-risk.json",out)


if __name__ == "__main__":
    if sys.argv[1] == "report":
        report()
    else:
        run(sys.argv[1])
