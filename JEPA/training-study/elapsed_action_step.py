"""First update in a fixed deployed visual coordinate system, with a matched parameter norm."""
import json
import sys

import numpy as np
import torch

from action_interaction import shared,grid
from action_landmarks import centred,relation
from choice_pixels import new_model
from elapsed_action import ElapsedJEPA,packed_hidden,timed_actions
from forecast_rotation import training_data
from method_pilot import HERE
from spatial_current import scoring


def check_packed(m,z,raw):
    torch.manual_seed(14331)
    with torch.no_grad():
        for layer in m.predictor.transformer.layers:
            layer.adaLN_modulation[-1].weight.normal_(0,.025)
    x=z[:3].clone().requires_grad_()
    a=timed_actions(m.action_encoder(raw[:3]))
    out=packed_hidden(m.predictor,x,a)
    observed=m.predictor(x,a)
    refs=[]
    for t in range(x.shape[1]):
        ac=torch.cat((a[:,:t],torch.zeros_like(a[:,t:t+1])),dim=1)
        refs.append(m.predictor(x[:,:t+1],ac)[:,-1:])
    ref=torch.cat((observed,*refs),1)
    torch.testing.assert_close(out,ref,rtol=1e-4,atol=5e-6)
    probe=torch.randn_like(out)
    pars=(x,m.predictor.transformer.layers[0].adaLN_modulation[-1].weight)
    g=torch.autograd.grad((out*probe).sum(),pars,retain_graph=True)
    expected=torch.autograd.grad((ref*probe).sum(),pars)
    for p,q in zip(g,expected):
        torch.testing.assert_close(p,q,rtol=5e-4,atol=8e-5)
    return float((out-ref).abs().max().detach())


@torch.no_grad()
def measure(m,h,pre,a,y,dist):
    q=grid(m,h,pre,a,False)
    x=centred(q)
    v=centred(y)
    denom=x.flatten(1).norm(dim=1)*v.flatten(1).norm(dim=1)
    angles=(x*v).sum((1,2))/denom.clamp_min(1e-15)
    g,f=relation(q),relation(y)
    own=(g*f).sum((1,2))
    foreign=((g.sum(0,keepdim=True)-g)*f).sum((1,2))/(len(g)-1)
    cost=(q[:,:,None]-y[:,None]).square().mean(-1).numpy()
    r=scoring(cost,dist)
    r.update(orientation=angles.tolist(),context_advantage=(own-foreign).tolist())
    return r


def run(task):
    held,h,pre,options,y,dist=shared(task)
    ids,z,u=training_data(task,set(held))
    modes=("native","live","zero_head","detached","clock","clock_shuffle")
    rows={k:[] for k in modes}
    check=None
    for seed in (547,1783,3257):
        rng=torch.Generator().manual_seed(seed*43)
        ix=torch.randperm(len(ids),generator=rng)[:32]
        tt=torch.randint(3,(len(ix),1),generator=rng)+torch.arange(4)
        state,raw=z[ix[:,None],tt],u[ix[:,None],tt[:,:3]]
        for mode in modes:
            torch.manual_seed(seed)
            m=new_model(u.shape[-1]).eval()
            del m.encoder,m.projector
            m.__class__=ElapsedJEPA
            m.configure(mode.removesuffix("_shuffle"))
            actions=raw.roll(1,0) if mode.endswith("_shuffle") else raw
            pred=m.predict(state[:,:3],m.action_encoder(actions))
            loss=(pred-state[:,1:]).square().mean()
            loss.backward()
            params=[p for p in m.parameters() if p.grad is not None]
            norm=sum(p.grad.double().square().sum() for p in params).sqrt().item()
            gates=[layer.adaLN_modulation[-1] for layer in m.predictor.transformer.layers]
            def gnorm(pars):
                return sum(p.grad.double().square().sum().item() for p in pars if p.grad is not None)**.5
            extra=dict(gate_weight=gnorm(l.weight for l in gates),gate_bias=gnorm(l.bias for l in gates),
                       readout=gnorm(m.pred_proj.parameters()),initial_copy=float((pred-state[:,:3]).abs().max().detach()))
            with torch.no_grad():
                for p in params:
                    p.add_(p.grad,alpha=-.02/norm)
            score=measure(m,h,pre,options,y,dist)
            score.update(extra)
            rows[mode].append(score)
            if check is None and mode=="clock":
                check=check_packed(m,state[:,:3],raw)
    (HERE/f"elapsed-action-step-{task}.json").write_text(json.dumps(dict(train=ids.tolist(),held=held,seeds=[547,1783,3257],
                            rows=rows,packed_check=check),allow_nan=False))
    print(task,{k:round(np.mean([v["orientation"] for v in r]),3) for k,r in rows.items()},flush=True)


if __name__=="__main__":
    torch.set_num_threads(2)
    for task in sys.argv[1:]:
        run(task)
