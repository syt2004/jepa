"""Test whether the origin of a successor residual matters to the two temporal uses of LeWM."""
import json
import sys
import time
from copy import deepcopy

import numpy as np
import torch

from method_pilot import HERE, ROOT, TASKS, SEEDS, panel, model_for
from module import ARPredictor, Embedder, MLP


def signals(total, origin, arm):
    if arm == "split":
        writer = origin
    elif arm in ("parallel","mirror"):
        axis = total.double()
        component = origin.double()
        projection = axis * ((component*axis).sum(-1,keepdim=True) /
                             axis.square().sum(-1,keepdim=True).clamp_min(1e-60))
        writer = (projection if arm=="parallel" else 2*projection-component).to(total.dtype)
    elif arm == "half":
        writer = total*.5
    elif arm == "writer":
        writer = total
    elif arm == "reader":
        writer = torch.zeros_like(total)
    else:
        raise ValueError(arm)
    return writer, total-writer


def train(task, start, seeds, arms, physical=False):
    parts = [panel(task,ROOT/p/task/"observations.npz") for p in ("prospective","timing","replication")]
    z, u = (torch.cat([part[i] for part in parts]) for i in (0,1))
    ids = np.concatenate([part[2] for part in parts])
    evalsets = {name:panel(task,HERE/f"{prefix}-{task}.npz") for name,prefix in
                (("A","separation-holdout"),("B","fresh"))}
    original_start = "cold" if start=="burn" else start
    ref = json.loads((HERE/f"separation-{original_start}-{task}.json").read_bytes())
    assert ref["ids"] == evalsets["A"][2].tolist() and ref["train_ids"] == ids.tolist()
    assert all(len(set(np.r_[ids, v[2]]))==len(ids)+len(v[2]) for v in evalsets.values())
    cfg = json.loads((HERE.parent/"le-wm/local-pusht/config.json").read_bytes())
    def cfgargs(k):
        return {key:val for key,val in cfg[k].items() if key not in ("_target_","norm_fn")}
    path = HERE/f"transition-credit-{start}-{task}.json"
    if physical:
        from transition_plans import rank
        path = HERE/f"transition-choice-{start}-{task}.json"
        if set(arms)=={"one"}:
            path = HERE/f"transition-choice-one-{start}-{task}.json"
    result = {"train":ids.tolist(),"test":{k:v[2].tolist() for k,v in evalsets.items()},"runs":{}}
    if path.exists():
        saved = json.loads(path.read_bytes())
        assert saved["train"]==result["train"] and saved["test"]==result["test"]
        result = saved
    for seed in seeds:
        burn_state = None
        for arm in np.random.default_rng(seed).permutation(arms):
            runs = result["runs"].setdefault(arm,{})
            if str(seed) in runs:
                continue
            torch.manual_seed(seed)
            if original_start=="cold":
                dyn = ARPredictor(**cfgargs("predictor"))
                action = Embedder(input_dim=u.shape[-1],emb_dim=192)
                proj = MLP(**cfgargs("pred_proj"),norm_fn=torch.nn.BatchNorm1d)
            else:
                model = model_for(task,u.shape[-1]//5)
                dyn, action, proj = model.predictor, model.action_encoder, model.pred_proj
            params = [*dyn.parameters(),*action.parameters(),*proj.parameters()]
            opt = torch.optim.AdamW(params,lr=5e-5,weight_decay=.001)
            sample = torch.Generator().manual_seed(seed+315)
            def predict(x,a):
                h = dyn(x,a)
                return proj(h.flatten(0,1)).reshape(len(x),x.shape[1],-1)
            @torch.no_grad()
            def evaluate(tz,tu):
                dyn.eval()
                proj.eval()
                actions = action(tu)
                rolled = tz[:,:1]
                for j in range(5):
                    new = predict(rolled[:,-3:],actions[:,max(0,j-2):j+1])[:,-1:]
                    rolled = torch.cat([rolled,new],1)
                return (rolled[:,1:]-tz[:,1:]).square().mean(-1).T.numpy()
            refrow = next(r for r in ref["results"]["two"] if r["seed"]==seed)
            np.testing.assert_allclose(evaluate(*evalsets["A"][:2]),refrow["initial"],rtol=8e-5,atol=3e-6)
            if start=="burn":
                modules = [dyn,action,proj,opt]
                if burn_state is None:
                    warmup_rng = torch.Generator().manual_seed(seed+8039)
                    probe_rows = []
                    for j in range(257):
                        if j in (0,32,128,256):
                            dyn.eval()
                            proj.eval()
                            with torch.no_grad():
                                # Same windows across checkpoints. These training labels never select the switch.
                                true = z[:,:4]
                                ac = action(u[:,:3])
                                middle = predict(true[:,:2],ac[:,:2])[:,-1]
                                self_out = predict(torch.cat([true[:,:2],middle[:,None]],1),ac)[:,-1]
                                clean = predict(true[:,:3],ac)[:,-1]
                                self_mse = (self_out-true[:,3]).square().mean()
                                clean_mse = (clean-true[:,3]).square().mean()
                                probe_rows.append([j,float(1-clean_mse/self_mse),
                                                   float((self_out-clean).square().mean()/self_mse)])
                        if j==256:
                            break
                        dyn.train()
                        proj.train()
                        ix = torch.randint(len(z),(16,),generator=warmup_rng)
                        t = torch.randint(3,(16,1),generator=warmup_rng)+torch.arange(4)
                        window = z[ix[:,None],t]
                        torch.manual_seed(seed*991+j)
                        observed = predict(window[:,:3],action(u[ix[:,None],t[:,:3]]))
                        one = (observed-window[:,1:]).square().mean()
                        opt.zero_grad()
                        one.backward()
                        torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True)
                        opt.step()
                    burn_state = [deepcopy(module.state_dict()) for module in modules]
                    result.setdefault("burn",{})[str(seed)] = {"diagnostic":probe_rows,
                        "mse":{k:evaluate(*v[:2]).tolist() for k,v in evalsets.items()}}
                else:
                    for module,state in zip(modules,burn_state):
                        module.load_state_dict(deepcopy(state))
                    np.testing.assert_array_equal(evaluate(*evalsets["A"][:2]),result["burn"][str(seed)]["mse"]["A"])
            if physical and "native" not in result:
                result["native"] = rank(task,action,predict)
            seconds = time.perf_counter()
            checks = []
            for step in range(32):
                idx = torch.randint(len(ids),(16,),generator=sample)
                offsets = torch.randint(3,(16,),generator=sample)
                times = offsets[:,None]+torch.arange(4)
                x = z[idx[:,None],times]
                dyn.train()
                proj.train()
                torch.manual_seed(seed*1009+step)
                a = action(u[idx[:,None],times[:,:3]])
                pred = predict(x[:,:3],a)
                base = (pred-x[:,1:]).square().mean()
                mid = pred[:,1]
                dyn.eval()
                proj.eval()
                out = predict(torch.cat([x[:,:2],mid[:,None]],1),a)[:,-1]
                if arm=="one":
                    loss = base
                elif arm=="two":
                    loss = base+(out-x[:,3]).square().mean()
                else:
                    with torch.no_grad():
                        clean = predict(x[:,:3],a)[:,-1]
                        total = out.detach()-x[:,3]
                        origin = out.detach()-clean
                        writer, reader = signals(total,origin,arm)
                        torch.testing.assert_close(writer+reader,total,rtol=2e-5,atol=2e-6)
                        if arm=="mirror":
                            for new,old in ((writer,origin),(reader,total-origin)):
                                torch.testing.assert_close(new.norm(dim=1),old.norm(dim=1),rtol=2e-5,atol=2e-6)
                        checks.append(float(origin.square().mean()/total.square().mean().clamp_min(1e-20)))
                    # One reader graph. Replace only the VJP into the predicted middle token.
                    scale = 2/out.numel()
                    back, = torch.autograd.grad(out,mid,scale*writer,retain_graph=True)
                    mid.register_hook(lambda g: back)
                    loss = base+(out*reader).sum()*scale
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True)
                opt.step()
            duration = time.perf_counter()-seconds
            mse = {k:evaluate(*v[:2]) for k,v in evalsets.items()}
            assert all(np.isfinite(a).all() for a in mse.values())
            if arm=="two" and start!="burn":
                np.testing.assert_allclose(mse["A"],refrow["mse"],rtol=2e-4,atol=3e-6)
            if arm=="one" and start!="burn":
                original_one = next(r for r in ref["results"]["one"] if r["seed"]==seed)
                np.testing.assert_allclose(mse["A"],original_one["mse"],rtol=2e-4,atol=3e-6)
            runs[str(seed)] = {"mse":{k:v.tolist() for k,v in mse.items()},"seconds":duration,
                               "mean_origin_power_ratio":float(np.mean(checks)) if checks else None}
            if physical:
                runs[str(seed)]["choice"] = rank(task,action,predict)
            tmp = path.with_suffix(".tmp")
            tmp.write_text(json.dumps(result,allow_nan=False))
            tmp.replace(path)
        print(start,task,seed,flush=True)


if __name__=="__main__":
    torch.set_num_threads(2)
    task = sys.argv[1]
    assert task in TASKS
    train(task,sys.argv[2], [int(s) for s in sys.argv[3].split(",")],
          sys.argv[4].split(",") if len(sys.argv)>4 else ["split","two","half","mirror"],"--physical" in sys.argv[5:])
