"""Keep candidate actions fixed and transfer a fitted bias to goal images from other episodes."""
import json
from itertools import combinations

import numpy as np
import torch

from goal_independent_offsets import shared_bias
from goal_log_odds import rollout
from method_pilot import HERE,model_for
from native_twelve_geometry import native_bank
from task_units import error_units


def rows(c,metric,local):
    k,ng=metric.shape
    a,b,g=np.array([(a,b,g) for a,b in combinations(range(k),2) for g in range(ng)
                    if not local or g not in (a,b)]).T
    delta=metric[a,g]-metric[b,g]
    # Scale near-ties by the options available for this particular goal.
    keep=abs(delta)>.01*np.ptp(metric,axis=0)[g]
    return a[keep],b[keep],(c[a,g]-c[b,g])[keep],np.sign(delta[keep])


@torch.no_grad()
def run(task):
    ids,h,pre,act,y,native=native_bank(task)
    model=model_for(task,act.shape[-1]//5).eval()
    q=rollout(model,h,pre,act).double()
    y=y.double()
    with np.load(HERE/f"native-twelve-{task}.npz") as bank:
        state=bank["state"]
    with np.load(HERE/f"tick-pixels-{task}.npz") as bank:
        np.testing.assert_array_equal(ids,bank["ids"])
        np.testing.assert_allclose(native,bank["physical"],rtol=1e-6,atol=1e-7)
        pixels=torch.from_numpy(bank["goal"]).permute(0,1,4,2,3).float()/255
    blurred=torch.nn.functional.avg_pool2d(pixels.flatten(0,1),4).reshape(
        len(ids),y.shape[1],-1)
    np.testing.assert_allclose(error_units(task,state[:,:,None],state[:,None],local=True),native,
                               rtol=1e-6,atol=1e-7)
    records={}
    for i in range(len(ids)):
        costs=lambda goals:(q[i,:,None]-goals[None]).square().mean(-1).numpy()
        local=costs(y[i])
        latent=(y[i,:,None]-y[i,None]).square().mean(-1).numpy()
        k=local.shape[0]
        biases={"physical_local":shared_bias(k,*rows(local,native[i],True)),
                "latent_local":shared_bias(k,*rows(local,latent,True)),
                "pixels_local":shared_bias(k,*rows(local,torch.cdist(pixels[i].flatten(1),pixels[i].flatten(1)).square().numpy(),True)),
                "blurred_local":shared_bias(k,*rows(local,torch.cdist(blurred[i],blurred[i]).square().numpy(),True)),
                "original":np.zeros(k)}
        # Only an episode different from the current start can provide an external goal.
        foreign=np.arange(len(ids))!=i
        goals=y[foreign].flatten(0,1)
        goal_states=state[foreign].reshape(-1,state.shape[-1])
        phys=error_units(task,state[i,:,None],goal_states[None],local=True)
        external=costs(goals)
        a,b,m,s=rows(external,phys,False)
        # Learn a foreign-goal oracle on separate goal EPISODES, then exchange the folds.
        goal_ids=np.repeat(np.asarray(ids)[foreign],k)
        groups=np.array_split(np.random.default_rng(931).permutation(np.asarray(ids)[foreign]),2)
        result={"external_count":len(a),"local_count":len(rows(local,native[i],True)[0])}
        for name,bias in biases.items():
            aa,bb,mm,ss=rows(local,native[i],True)
            result[f"local_{name}"]=((1+ss*np.sign(mm+bias[aa]-bias[bb]))/2).sum()
            result[f"ext_{name}"]=((1+s*np.sign(m+bias[a]-bias[b]))/2).sum()
        cross=0.
        for learn,test in (groups,groups[::-1]):
            use=np.isin(goal_ids,learn)
            bias=shared_bias(k,*rows(external[:,use],phys[:,use],False))
            a1,b1,m1,s1=rows(external[:,~use],phys[:,~use],False)
            cross+=((1+s1*np.sign(m1+bias[a1]-bias[b1]))/2).sum()
        result["ext_foreign_fit"]=cross
        for key,value in result.items():
            records.setdefault(key,[]).append(value)
    (HERE/f"action-offset-external-{task}.json").write_text(json.dumps(dict(ids=ids,**records),allow_nan=False))


if __name__=="__main__":
    import sys
    torch.set_num_threads(1)
    for name in sys.argv[1:]:
        run(name)
