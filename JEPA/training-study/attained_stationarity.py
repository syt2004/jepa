"""A logged action sequence reaches its logged goal, so its true goal cost is stationary."""
import json
import sys
import torch
from method_pilot import HERE, SEEDS
from trace_offset import assemble, evaluate, test_sets


@torch.no_grad()
def action_tangents(model, z, u):
    generator = torch.Generator().manual_seed(13265)
    probe = torch.randn(u[:,0].shape,generator=generator)
    probe = probe / probe.square().mean(1,keepdim=True).sqrt()
    def endpoint(states, actions):
        hist = states[:,:1]
        embedded = model.action_encoder(actions)
        for j in range(3):
            step = model.predict(hist,embedded[:,:j+1])[:,-1:]
            hist = torch.cat((hist,step),1)
        return hist[:,-1].double()
    def difference(step,count):
        factors = torch.zeros_like(u[:count])
        factors[:,0] = probe[:count]*step
        return (endpoint(z[:count],u[:count]+factors)-endpoint(z[:count],u[:count]-factors))/(2*step)
    full = difference(.01,len(z))
    check = difference(.005,24)
    agreement = torch.nn.functional.cosine_similarity(full[:24],check)
    return torch.nn.functional.normalize(full,dim=-1,eps=1e-14),float(agreement.median())


def solve(H,E,F,R,V,fit,val):
    feat = F[fit,-1]
    target = R[fit,-1]
    test = F[val,-1]
    baseline_X = torch.cat([H[fit].flatten(0,1),feat])
    baseline_Y = torch.cat([E[fit].flatten(0,1),target])
    s,U = torch.linalg.eigh(baseline_X@baseline_X.T)
    scale = H[fit].square().sum(-1).mean()
    gram = feat@baseline_X.T
    dim = target.shape[-1]
    options = {}
    def select(name,delta,penalty):
        mov = test@delta
        amp = ((mov*R[val,-1]).sum()/mov.square().sum().clamp_min(1e-16)).clamp(0,1)
        err = float((amp*mov-R[val,-1]).square().mean())
        if name not in options or err<options[name][0]:
            options[name] = (err,penalty,float(amp),amp*delta)
    for penalty in (.01,.1,1.,10.):
        lam = penalty*scale
        inv = (U/(s.clamp_min(0)+lam))@U.T
        weight = baseline_X.T@(inv@baseline_Y)
        select("ordinary",weight,penalty)
        prop = (feat.T-baseline_X.T@(inv@gram.T))/lam
        kernel = feat@prop
        remain = target-feat@weight
        eye = torch.eye(len(fit),dtype=kernel.dtype)
        select("repeat",weight+prop@torch.linalg.solve(kernel+eye,remain),penalty)
        for name,unit in (("action",V[fit]),("wrong",V[fit].roll(3,0))):
            dual = torch.linalg.solve(kernel*(unit@unit.T)+eye/dim,(remain*unit).sum(1))
            delta = weight + prop@(unit*dual[:,None])
            # Each dual coordinate equals the weighted residual along its own tangent.
            torch.testing.assert_close(dim*((target-feat@delta)*unit).sum(1),dual,atol=1e-6,rtol=1e-5)
            select(name,delta,penalty)
    return options


@torch.no_grad()
def run(task):
    model,z,u,ids,H,E,F,R = assemble(task)
    tangents,check = action_tangents(model,z,u)
    layer = model.pred_proj.net[-1]
    initial = layer.weight.clone()
    sources = test_sets(task,set(ids))
    groups = torch.arange(len(ids)*3).reshape(-1,3)
    records = {}
    for seed in SEEDS:
        idx = torch.randperm(len(ids),generator=torch.Generator().manual_seed(seed))
        fit,val = groups[idx[:80]].flatten(),groups[idx[80:]].flatten()
        options = solve(H,E,F,R,tangents,fit,val)
        ordinary = options["ordinary"][-1]
        matched = ordinary*(options["action"][-1].norm()/ordinary.norm().clamp_min(1e-16))
        options["matched"] = (None,None,None,matched)
        action = options["action"][-1]
        contracted = action * (ordinary.norm()/action.norm().clamp_min(1e-16))
        options["action_at_ordinary_norm"] = (None,None,None,contracted)
        row = {}
        for k,(_,_,_,move) in options.items():
            layer.weight.copy_(initial+move.T.float())
            row[k] = evaluate(model,task,sources)
        records[str(seed)] = {"fit":ids[idx[:80]].tolist(),"cal":ids[idx[80:]].tolist(),"arms":row}
        layer.weight.copy_(initial)
    result = {"ids":{k:v[0] for k,v in sources.items()},"half_step_cosine":check,"splits":records}
    (HERE/f"attained-stationarity-{task}.json").write_text(json.dumps(result,allow_nan=False))


if __name__=="__main__":
    torch.set_num_threads(1)
    run(sys.argv[1])
