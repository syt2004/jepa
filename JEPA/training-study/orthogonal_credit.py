"""A finite, equal-size signed intervention on the part of credit no scalar routing can express."""
import json

import numpy as np
import torch
from torch.nn import functional as F

from method_pilot import HERE, ROOT, TASKS, panel, model_for


def run(task):
    clips = [panel(task,ROOT/p/task/"observations.npz") for p in ("prospective","timing","replication")]
    z,u = (torch.cat([p[i] for p in clips]) for i in (0,1))
    ids = np.concatenate([p[2] for p in clips])
    m = model_for(task,u.shape[-1]//5).requires_grad_(False).eval()
    layer = m.pred_proj.net[-1]
    base = torch.cat([layer.weight,layer.bias[:,None]],1)
    def head(h,w):
        return F.linear(h,w[:,:-1],w[:,-1])
    def feat(x,a):
        hidden = m.predictor(x[:,-3:],a[:,-3:])
        return m.pred_proj.net[:-1](hidden[:,-1])
    def windows(x,length):
        return torch.stack([x[:,off:off+length] for off in range(3)],1).flatten(0,1)
    x = windows(z,4)
    a = windows(m.action_encoder(u),3)
    directions = {}
    energies = []
    for xx,aa in zip(x.split(48),a.split(48)):
        w = base.detach().requires_grad_()
        h = feat(xx[:,:2],aa[:,:2])
        middle = head(h,w)
        g = feat(torch.cat([xx[:,:2],middle[:,None]],1),aa)
        read = head(g,w)
        with torch.no_grad():
            clean = head(feat(xx[:,:3],aa),w)
            full = read-xx[:,3]
            changed = read-clean
            axis = full.double()
            origin = changed.double()
            parallel = axis*((origin*axis).sum(-1,keepdim=True)/axis.square().sum(-1,keepdim=True).clamp_min(1e-60))
            transverse = (origin-parallel).float()
            energies.append(torch.stack([changed.square().sum(),transverse.square().sum(),full.square().sum()]))
        # Direct Jacobian for the reader, and the Jacobian through the middle for the writer.
        write_branch = head(g,w.detach())
        read_branch = head(g.detach(),w)
        pair = {"origin":((write_branch-read_branch)*transverse).sum(),
                "parallel":(write_branch*parallel.float()+read_branch*(full-parallel.float())).sum(),
                "two":(read*full).sum(),
                "current":(middle*(middle.detach()-xx[:,2])).sum(),
                "source_writer":(write_branch*changed).sum(),
                "source_reader":(read_branch*(full-changed)).sum()}
        for name,val in pair.items():
            grad, = torch.autograd.grad(val,w,retain_graph=True)
            directions[name] = directions.get(name,0)+grad.detach()
    totals = torch.stack(energies).sum(0)
    htrain = feat(x[:,:2],a[:,:2]).detach()
    mid = head(htrain,base)
    residual_rms = (mid-x[:,2]).square().mean().sqrt()
    # Match how far each intervention changes predictions on real training prefixes.
    scaled = {k:g*(.01*residual_rms/head(htrain,g).square().mean().sqrt().clamp_min(1e-30))
              for k,g in directions.items()}
    for edit in scaled.values():
        torch.testing.assert_close(head(htrain,edit).square().mean().sqrt(),.01*residual_rms,rtol=1e-4,atol=1e-8)
    pack = {"train":ids.tolist(),"transverse_fraction":float(totals[1]/totals[0]),
            "propagation_over_endpoint":float(totals[0]/totals[2]),"eval":{}}
    def risks(tz,act,w):
        path = tz[:,:1]
        for j in range(5):
            pred = head(feat(path,act[:,max(j-2,0):j+1]),w)
            path = torch.cat([path,pred[:,None]],1)
        truth = tz[:,1:]
        return (path[:,1:]-truth).square().mean(-1).T.tolist()
    with torch.no_grad():
        for name,prefix in (("A","separation-holdout"),("B","fresh")):
            tz,tu,tids = panel(task,HERE/f"{prefix}-{task}.npz")
            assert not set(tids)&set(ids)
            act = m.action_encoder(tu)
            mse = {"native":risks(tz,act,base)}
            for k,edit in scaled.items():
                mse[k] = risks(tz,act,base-edit)
                mse[k+"_reversed"] = risks(tz,act,base+edit)
            xx,aa = windows(tz,4),windows(act,3)
            hw = feat(xx[:,:2],aa[:,:2])
            def crossed(writer,reader):
                middle = head(hw,writer)
                hx = feat(torch.cat([xx[:,:2],middle[:,None]],1),aa)
                return (head(hx,reader)-xx[:,3]).square().mean(-1).reshape(len(tids),3).mean(1).tolist()
            cells = {"native":crossed(base,base)}
            for src in ("source_writer","source_reader"):
                after = base-scaled[src]
                for location,w,r in (("writer",after,base),("reader",base,after),("both",after,after)):
                    cells[src+"_"+location] = crossed(w,r)
            pack["eval"][name] = {"ids":tids.tolist(),"mse":mse,"crossed":cells}
    (HERE/f"orthogonal-credit-{task}.json").write_text(json.dumps(pack,allow_nan=False))
    print(task,pack["transverse_fraction"],flush=True)


if __name__=="__main__":
    torch.set_num_threads(2)
    for task in TASKS:
        run(task)
