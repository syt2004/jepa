"""One hypothetical action tests whether a prefix-invisible translation changes an independent choice."""
import json
import sys

import numpy as np
import torch

from action_interaction import grid
from method_pilot import HERE,model_for
from prefix_comparisons import equivalent,predict_three
from spatial_current import scoring


def remove_direction(v, edge, site):
    """Closest translation perpendicular to the logged edges and one proposed action edge."""
    _,s,vt = torch.linalg.svd(site-site.mean(1,keepdim=True),full_matrices=False)
    active = s>1e-7*s[:,:1]
    perpendicular = edge-(((edge[:,None]@vt.mT)*active[:,None])@vt)[:,0]
    norm = perpendicular.norm(dim=-1,keepdim=True)
    unit = perpendicular/norm.clamp_min(1e-15)
    unit = torch.where(norm>1e-7*edge.norm(dim=-1,keepdim=True),unit,0.)
    return v-(v*unit).sum(-1,keepdim=True)*unit


def contrasts(v,sites):
    values = (v[:,None]*sites).sum(-1)
    return values-values.mean(1,keepdim=True)


def boot(a,b):
    rng = np.random.default_rng(761)
    ix = rng.integers(len(a),size=(6000,len(a)))
    vals = 100*(a[ix].sum(1)/b[ix].sum(1).clip(1e-25))
    return [float(100*a.sum()/b.sum()),*np.percentile(vals,[2.5,97.5]).tolist()]


def pair_gain(factual,alternative,reference,other,goal,move):
    """Best scalar shift in [-1,1] for a single pair and the mean witnessed goal."""
    delta=lambda a,b: ((a-b)*(a+b-2*goal)).sum(-1)
    error=delta(factual,alternative)-delta(reference,other)
    change=2*(move*(factual-alternative)).sum(-1)
    den=change.square()
    return torch.where(den>1e-20,(change*error)/den.clamp_min(1e-20),0.).clamp(-1,1)


def best_physical(before,effect,physical,valid):
    """Maximum count for one shared coefficient per start, including endpoint ties."""
    counts=[]
    for m,h,d,ok in zip(before.numpy(),effect.numpy(),physical,valid):
        a=m[ok]*np.sign(d[ok])
        b=h[ok]*np.sign(d[ok])
        score=lambda t: ((1+np.sign(a-t*b))/2).sum()
        nonzero=b!=0
        crossing=a[nonzero]/b[nonzero]
        inside=(crossing>-1)&(crossing<1)
        events=crossing[inside]
        if events.size:
            unique,idx=np.unique(events,return_inverse=True)
            jumps=np.bincount(idx,weights=-np.sign(b[nonzero][inside]))
            first=score((-1+unique[0])/2)
            maximum=max(first,first+np.cumsum(jumps).max())
        else:
            maximum=score(0)
        maximum=max(maximum,score(-1),score(1),score(0))
        assert maximum<=len(a)
        counts.append(maximum)
    return counts


@torch.no_grad()
def panel(task,phase):
    src = "aligned-actions" if task=="reacher" else "shared-actions"
    with np.load(HERE/f"{src}-primary-{task}.npz") as file:
        ids,h,pre,actions,y,dist = [file[k] for k in ("ids","pre","prefix","branches","end","dist")]
    h,pre,actions,y = [torch.from_numpy(x) for x in (h,pre,actions,y)]
    model = model_for(task,actions.shape[-1]//5).eval()
    if phase=="independent":
        from factual_action_anchor_transfer import with_middle
        from native_twelve_geometry import native_bank
        new_ids,h,pre,actions,y,dist=with_middle(task,native_bank(task))
        assert set(ids).isdisjoint(new_ids)
        ids=np.asarray(new_ids)
    log_actions = torch.cat((pre,actions[:,:1]),1)
    logged = torch.cat((h[:,1:],y[:,:1]),1).double()
    observed = grid(model,h,pre,actions,True)
    rolled = grid(model,h,pre,actions,False)
    prediction = predict_three(model,h,log_actions).double()
    base = (equivalent(prediction,logged,"exact")[0]-logged)[:,0]
    truth = y.double()
    truth_delta = truth[:,1:]-truth[:,:1]
    own_delta = observed[:,1:]-observed[:,:1]
    # Other starts take different factual actions on the primary panel. Evaluate the
    # same factual and alternative commands at a different history for this control.
    if phase=="primary":
        other = grid(model,h.roll(1,0),pre.roll(1,0),actions,True)
        wrong_delta = other[:,1:]-other[:,:1]
    else:
        wrong_delta = own_delta.roll(1,0)
    actual = contrasts(base,truth[:,1:])
    norm = actual.square().sum(1).numpy()
    proxies={}
    for name,sites in (("own",own_delta),("wrong_history",wrong_delta)):
        residual = contrasts(base,sites)-actual
        proxies[name] = boot(norm-residual.square().sum(1).numpy(),norm)
    measurements = {}
    choices = {}
    for j in range(truth_delta.shape[1]):
        keep = [a for a in range(truth_delta.shape[1]) if a!=j]
        xx = truth[:,1:][:,keep]
        local = remove_direction(base,own_delta[:,j],logged)
        oracle = remove_direction(base,truth_delta[:,j],logged)
        # Every candidate method gets the same norm and remains in the prefix-null space.
        radius = local.norm(dim=1,keepdim=True)
        for key,v in (("unmodified",base),("same_direction",base),("own",local),
                      ("wrong_history",remove_direction(base,wrong_delta[:,j],logged)),("oracle",oracle)):
            if key!="unmodified":
                v = torch.nn.functional.normalize(v)*radius
            en = contrasts(v,xx).square().sum(1)
            measurements.setdefault(key,[]).append(en.numpy())
        real_ids = [k+1 for k in keep]
        raw = rolled[:,real_ids]
        adjustment = base-local
        length = adjustment.norm(dim=1,keepdim=True)
        swapped = base-remove_direction(base,wrong_delta[:,j],logged)
        goal=logged.mean(1)
        scale=lambda other: pair_gain(rolled[:,0],rolled[:,j+1],truth[:,0],other,goal,adjustment)
        visible=scale(truth[:,0]+own_delta[:,j])
        oracle_pair=scale(truth[:,j+1])
        # Held-out latent oracle can inspect every remaining endpoint and third goal.
        k=len(keep)
        legal=~torch.eye(k,dtype=torch.bool)
        pairs=torch.triu_indices(k,k,1)
        game=legal[pairs[0]] & legal[pairs[1]]
        def margins(sites):
            cost=(sites[:,:,None]-xx[:,None]).square().sum(-1)
            return (cost[:,pairs[0]]-cost[:,pairs[1]])[:,game]
        before=margins(raw)
        effect=before-margins(raw-adjustment[:,None])
        local_dist=dist[:,real_ids][:,:,real_ids]
        pa,pb=pairs.numpy()
        phys=(local_dist[:,pa]-local_dist[:,pb])[:,game.numpy()]
        valid=abs(phys)>.01*np.ptp(local_dist,axis=(1,2))[:,None]
        ceiling=choices.setdefault("physical_ceiling",{})
        ceiling.setdefault("count",[]).append(valid.sum(1))
        ceiling.setdefault("correct",[]).append(best_physical(before,effect,phys,valid))
        den=effect.square().sum(1)
        best=torch.where(den>1e-20,((before-margins(xx))*effect).sum(1)/den.clamp_min(1e-20),0.).clamp(-1,1)
        for key,move in (("original",torch.zeros_like(base)),("own",adjustment),("opposite",-adjustment),
                         ("toward",length*torch.nn.functional.normalize(base)),
                         ("wrong",length*torch.nn.functional.normalize(swapped)),
                         ("oracle",length*torch.nn.functional.normalize(base-oracle)),
                         ("logged_scale",visible[:,None]*adjustment),("real_pair_scale",oracle_pair[:,None]*adjustment),
                         ("held_scale",best[:,None]*adjustment),("unsigned_scale",visible.abs()[:,None]*adjustment),
                         ("exchanged_scale",visible.roll(1)[:,None]*adjustment)):
            c=(raw[:,:,None]-move[:,None,None]-xx[:,None]).square().mean(-1).numpy()
            r=scoring(c,dist[:,real_ids][:,:,real_ids])
            r["latent_margin_mse"]=(margins(raw-move[:,None])-margins(xx)).square().mean(1).numpy()
            for field in ("correct","count","regret","latent_margin_mse"):
                choices.setdefault(key,{}).setdefault(field,[]).append(r[field])
        # The fitted translation must keep the original witnesses and its proposed edge fixed.
        prefix_defect = contrasts(local,logged).abs().max().item()
        edge_defect = (local*own_delta[:,j]).sum(1).abs().max().item()
        assert max(prefix_defect,edge_defect)<1e-7
    energy = {k:np.mean(v,axis=0) for k,v in measurements.items()}
    stats = {k:boot(v-energy["own"],energy["unmodified"]) for k,v in energy.items() if k!="own"}
    oracle_gain = boot(energy["same_direction"]-energy["oracle"],energy["unmodified"])
    choice_rows={m:{f:np.mean(records,axis=0).tolist() for f,records in rs.items()} for m,rs in choices.items()}
    return dict(ids=ids.tolist(),energy={k:v.tolist() for k,v in energy.items()},own_gain_over=stats,
                oracle_gain=oracle_gain,proxy_r2_pct=proxies,choice_rows=choice_rows)


if __name__=="__main__":
    torch.set_num_threads(2)
    independent = "--independent" in sys.argv
    phase = "independent" if independent else "primary"
    for task in (t for t in sys.argv[1:] if not t.startswith("--")):
        out=panel(task,phase)
        (HERE/f"action-witness-{phase}-{task}.json").write_text(json.dumps(out,allow_nan=False))
        print(task,out["proxy_r2_pct"],out["own_gain_over"]["same_direction"],flush=True)
