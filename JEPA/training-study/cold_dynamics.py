"""Random-initialized LeWM dynamics and action encoder on frozen original video embeddings."""
import json
import time
import sys
import numpy as np
import torch
from method_pilot import HERE, ROOT, TASKS, SEEDS, panel, model_for
from module import ARPredictor, Embedder, MLP
from batch_ellipse import batch_update


def run(task, teacher_test=False):
    parts = [panel(task, ROOT/name/task/"observations.npz") for name in ("prospective","timing","replication")]
    all_z, all_u = (torch.cat([p[j] for p in parts]) for j in (0,1))
    ids = np.concatenate([p[2] for p in parts])
    z0,u0,ids0 = panel(task,HERE/f"fresh-{task}.npz")
    perm = np.random.default_rng(5538063).permutation(len(ids))
    held,train = perm[:32],perm[32:]
    z,u = all_z[train],all_u[train]
    test_z,test_u = torch.cat([z0,all_z[held]]),torch.cat([u0,all_u[held]])
    test_ids = np.r_[ids0,ids[held]]
    assert len(np.unique(np.r_[ids[train],test_ids]))==len(train)+len(test_ids)
    cfg = json.loads((HERE.parent/"le-wm/local-pusht/config.json").read_text())
    options = lambda section: {k:v for k,v in cfg[section].items() if k not in ("_target_","norm_fn")}
    if teacher_test:
        teacher = model_for(task,u.shape[-1]//5).requires_grad_(False).eval()
        teacher_actions = teacher.action_encoder(u)
    pack = {"ids":test_ids.tolist(),"train_ids":ids[train].tolist(),"steps":32,"arms":{}}
    for seed in SEEDS:
        arms = ["equal","shuffled"] if teacher_test else ["mse","two_step","equal","shuffled"]
        for arm in np.random.default_rng(seed).permutation(arms):
            torch.manual_seed(seed)
            dyn = ARPredictor(**options("predictor"))
            action = Embedder(input_dim=u.shape[-1],emb_dim=192)
            proj = MLP(**options("pred_proj"),norm_fn=torch.nn.BatchNorm1d)
            head = proj.net[-1]
            trunk = [*dyn.parameters(),*action.parameters(),*proj.net[:-1].parameters()]
            opt = torch.optim.AdamW(trunk,lr=5e-5,weight_decay=.001)
            head_opt = torch.optim.AdamW(head.parameters(),lr=5e-5,weight_decay=.001)
            def features(x,a):
                h = dyn(x,a)
                return proj.net[:-1](h.flatten(0,1)).reshape(len(x),x.shape[1],-1)
            def next_features(x,mid,a):
                return features(torch.cat([x[:,:2],mid[:,None]],1),a)[:,-1]
            @torch.no_grad()
            def evaluate():
                dyn.eval()
                proj.eval()
                path = test_z[:,:1]
                a = action(test_u)
                for j in range(5):
                    pred = head(features(path[:,-3:],a[:,max(0,j-2):j+1]))[:,-1:]
                    path = torch.cat([path,pred],1)
                return (path[:,1:]-test_z[:,1:]).square().mean(-1).T.tolist()
            start = evaluate()
            gen = torch.Generator().manual_seed(seed+315)
            head_errors = []
            tick = time.perf_counter()
            for step in range(pack["steps"]):
                batch = torch.randint(len(z),(16,),generator=gen)
                off = torch.randint(3,(16,),generator=gen)
                t = off[:,None]+torch.arange(4)
                x, act = z[batch[:,None],t], u[batch[:,None],t[:,:3]]
                # First optimize the trunk, holding the old head. Reset dropout RNG per paired batch.
                torch.manual_seed(seed*1009+step)
                dyn.train()
                proj.train()
                head.requires_grad_(False)
                a = action(act)
                pred = head(features(x[:,:3],a))
                loss = (pred-x[:,1:]).square().mean()
                if arm == "two_step":
                    out = head(next_features(x,pred[:,1],a))
                    loss = loss+(out-x[:,3]).square().mean()
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(trunk,1.,error_if_nonfinite=True)
                opt.step()
                # All arms refresh features once and take a deterministic head substep.
                dyn.eval()
                proj.eval()
                head.requires_grad_(True)
                with torch.no_grad():
                    a = action(act)
                    h = features(x[:,:3],a)
                pred = head(h)
                residual = pred.detach()-x[:,1:]
                loss = (pred-x[:,1:]).square().mean()
                if arm == "two_step":
                    out = head(next_features(x,pred[:,1],a))
                    loss = loss+(out-x[:,3]).square().mean()
                if arm in ("equal","shuffled"):
                    mid = pred[:,1].detach().requires_grad_()
                    if teacher_test:
                        ctx = torch.cat([x[:,:2],mid[:,None]],dim=1)
                        out = teacher.predict(ctx,teacher_actions[batch[:,None],t[:,:3]])[:,-1]
                    else:
                        out = head(next_features(x,mid,a))
                    credit = torch.autograd.grad((out-x[:,3]).square().mean(),mid)[0].detach()
                    if arm == "shuffled":
                        credit = credit.roll(1,0)
                    before = torch.cat([head.weight.detach(),head.bias.detach()[:,None]],dim=1)
                head_opt.zero_grad()
                grads = torch.autograd.grad(loss,tuple(head.parameters()))
                for param, grad in zip(head.parameters(),grads):
                    param.grad = grad
                torch.nn.utils.clip_grad_norm_(head.parameters(),1.,error_if_nonfinite=True)
                head_opt.step()
                if arm in ("equal","shuffled"):
                    with torch.no_grad():
                        base_loss = (head(h)-x[:,1:]).square().mean()
                        delta = torch.cat([head.weight,head.bias[:,None]],dim=1)-before
                        weights = before+batch_update(delta,h,residual,credit)
                        head.weight.copy_(weights[:,:-1])
                        head.bias.copy_(weights[:,-1])
                        head_errors.append(float(((head(h)-x[:,1:]).square().mean()/base_loss-1).abs()))
            elapsed = time.perf_counter()-tick
            mse = evaluate()
            assert np.isfinite(mse).all() and max(head_errors,default=0)<1e-5
            pack["arms"].setdefault(arm,[]).append(dict(seed=seed,seconds=elapsed,mse=mse,start=start,
                                                        head_gap=max(head_errors,default=0)))
        name = "teacher-swap" if teacher_test else "cold-dynamics"
        (HERE/f"{name}-{task}.json").write_text(json.dumps(pack,allow_nan=False))
        print(task,seed,flush=True)


if __name__ == "__main__":
    torch.set_num_threads(2)
    for task in TASKS:
        run(task,"--teacher-swap" in sys.argv)
