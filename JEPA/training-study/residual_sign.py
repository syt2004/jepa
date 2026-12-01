"""Train LeWM with one actual or sign-reflected self-error in the intermediate frame."""
import json
import time
import sys
import numpy as np
import torch
from method_pilot import HERE, ROOT, SEEDS, TASKS, panel, model_for
from module import ARPredictor, Embedder, MLP
from separation_cost import separation_loss


def run(task, start, separation=False, matched=False, credit_test=False, extended=False):
    parts = [panel(task,ROOT/s/task/"observations.npz") for s in ("prospective","timing","replication")]
    codes, inputs = (torch.cat([p[i] for p in parts]) for i in (0,1))
    groups = np.concatenate([p[2] for p in parts])
    test_z, test_u, ids = panel(task,HERE/f"fresh-{task}.npz")
    perm = np.random.default_rng(5538063).permutation(len(groups))
    h,tr = perm[:32],perm[32:]
    test_z, test_u = torch.cat([test_z,codes[h]]),torch.cat([test_u,inputs[h]])
    test_ids = np.r_[ids,groups[h]]
    if separation:
        tr=np.arange(len(groups))
        test_z,test_u,test_ids=panel(task,HERE/f"separation-holdout-{task}.npz")
    assert len(set(np.r_[test_ids,groups[tr]]))==len(test_ids)+len(tr)
    z,u = codes[tr],inputs[tr]
    config = json.loads((HERE.parent/"le-wm/local-pusht/config.json").read_text())
    options = lambda key:{k:v for k,v in config[key].items() if k not in ("_target_","norm_fn")}
    pack = {"ids":test_ids.tolist(),"train_ids":groups[tr].tolist(),"results":{},"steps":128 if extended else 32}
    experiment="writer-credit" if credit_test else "separation-matched" if matched else "separation" if separation else "residual-sign"
    if extended:
        experiment="long-credit"
    dest=HERE/f"{experiment}-{start}-{task}.json"
    if dest.exists():
        saved=json.loads(dest.read_bytes())
        assert all(saved[key]==pack[key] for key in ("ids","train_ids","steps"))
        pack=saved
    for seed in SEEDS:
        arms=["one","two","factual","shuffled","persistence"] if separation else ["one","two","axis","coordinates","clean"]
        if matched:
            arms=["factual","shuffled","persistence"]
        if credit_test:
            arms=["credit","permuted_credit","reader_only"]
        if extended:
            arms=["credit","two","permuted_credit","reader_only"]
        if all(any(row["seed"]==seed for row in pack["results"].get(arm,[])) for arm in arms):
            continue
        for arm in np.random.default_rng(seed).permutation(arms):
            torch.manual_seed(seed)
            if start=="cold":
                dyn = ARPredictor(**options("predictor"))
                action = Embedder(input_dim=u.shape[-1],emb_dim=192)
                proj = MLP(**options("pred_proj"),norm_fn=torch.nn.BatchNorm1d)
            else:
                model = model_for(task,u.shape[-1]//5)
                dyn,action,proj = model.predictor,model.action_encoder,model.pred_proj
            params = [*dyn.parameters(),*action.parameters(),*proj.parameters()]
            opt = torch.optim.AdamW(params,lr=5e-5,weight_decay=.001)
            sampler = torch.Generator().manual_seed(seed+315)
            signs = torch.Generator().manual_seed(seed+7919)
            def predict(x,a):
                h=dyn(x,a)
                return proj(h.flatten(0,1)).reshape(len(x),x.shape[1],-1)
            @torch.no_grad()
            def evaluate():
                dyn.eval()
                proj.eval()
                a=action(test_u)
                path=test_z[:,:1]
                for j in range(5):
                    pred=predict(path[:,-3:],a[:,max(0,j-2):j+1])[:,-1:]
                    path=torch.cat([path,pred],1)
                return (path[:,1:]-test_z[:,1:]).square().mean(-1).T.tolist()
            initial=evaluate()
            ratios=[]
            tick=time.perf_counter()
            for step in range(pack["steps"]):
                batch=torch.randint(len(tr),(16,),generator=sampler)
                off=torch.randint(3,(16,),generator=sampler)
                t=off[:,None]+torch.arange(4)
                x=z[batch[:,None],t]
                torch.manual_seed(seed*1009+step)
                dyn.train()
                proj.train()
                raw=u[batch[:,None],t[:,:3]]
                a=action(raw)
                pred=predict(x[:,:3],a)
                loss=(pred-x[:,1:]).square().mean()
                if arm in ("factual","shuffled","persistence"):
                    # A single cyclic permutation of a randomly ordered batch preserves all future distances.
                    mid=pred[:,1]
                    aux=separation_loss(mid,x,raw,batch,arm,torch.arange(len(batch)).roll(1))
                    if matched:
                        aux_gradient=torch.autograd.grad(aux,mid,retain_graph=True)[0].detach()
                        one_strength=(2*(mid.detach()-x[:,2])/pred.numel()).norm()
                        strength=aux_gradient.norm()
                        ratios.append(float(strength/one_strength.clamp_min(1e-15)))
                        aux=aux*torch.where(strength>1e-15,one_strength/strength.clamp_min(1e-15),0)
                    loss=loss+aux
                elif arm!="one":
                    # Keep the reader deterministic, including BN, while preserving all parameter gradients.
                    dyn.eval()
                    proj.eval()
                    residual=pred[:,1]-x[:,2]
                    if arm=="axis":
                        sign=torch.ones(len(x),1)
                        sign[torch.randperm(len(x),generator=signs)[:len(x)//2]]=-1
                        mid=x[:,2]+sign*residual
                    elif arm=="coordinates":
                        sign=torch.randint(2,residual.shape,generator=signs)*2-1
                        mid=x[:,2]+sign*residual
                    elif arm=="clean":
                        mid=x[:,2]
                    else:
                        mid=pred[:,1]
                    if arm=="reader_only":
                        mid=mid.detach()
                    if arm in ("credit","permuted_credit"):
                        # Hook only the contribution from the second prediction, not the primary MSE.
                        target_credit=(2./pred.numel())*(mid.detach()-x[:,2])
                        def assign(grad):
                            squared=grad.square().sum(-1,keepdim=True)
                            alpha=((target_credit*grad).sum(-1,keepdim=True)/squared.clamp_min(1e-30)).clamp(0,1)
                            ratios.append(float(alpha.mean()))
                            if arm=="permuted_credit":
                                alpha=alpha.roll(1,0)
                            return alpha*grad
                        mid.register_hook(assign)
                    nxt=predict(torch.cat([x[:,:2],mid[:,None]],1),a)[:,-1]
                    loss=loss+(nxt-x[:,3]).square().mean()
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True)
                opt.step()
            elapsed=time.perf_counter()-tick
            mse=evaluate()
            assert np.isfinite(mse).all()
            pack["results"].setdefault(arm,[]).append(dict(seed=seed,mse=mse,seconds=elapsed,initial=initial,
                                                           strength_ratio=ratios))
        temp=dest.with_suffix(".tmp")
        temp.write_text(json.dumps(pack,allow_nan=False))
        temp.replace(dest)
        print(start,task,seed,flush=True)


if __name__=="__main__":
    torch.set_num_threads(2)
    for start in (("cold",) if "--extended" in sys.argv else ("cold","warm")):
        for task in [t for t in TASKS if t in sys.argv] or TASKS:
            run(task,start,any(arg in sys.argv for arg in ("--separation","--matched","--credit","--extended")),
                "--matched" in sys.argv,"--credit" in sys.argv or "--extended" in sys.argv,"--extended" in sys.argv)
