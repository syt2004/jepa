"""Check sensitivity of the real PushT switch panel with an optical impulse-response model."""
import json
import numpy as np
import torch
from control_recourse_screen import coordinates, HERE
from witness_switch import pair_metrics


def run():
    with np.load(HERE/"logged-forks-raw-pusht.npz") as data:
        z = coordinates(data["frames"]).double()
        a = torch.from_numpy(data["actions"]).reshape(len(z), 6, 25, 2).double()
        ids, dist = data["groups"], data["dist"]
    assert len(set(ids)) == 112
    # A baseline for visual pusher displacement. Learn five phase coefficients and one
    # shared intercept per axis by least squares. Each example is an observed motion.
    train = a[:64].reshape(-1, 10)
    windows = z[:64].reshape(-1, 6, 6)
    motion = (windows[:,1:,:2]-windows[:,:-1,:2]).reshape(-1,2)
    def fit(x,y):
        x = torch.cat((x,torch.ones_like(x[:,:1])),1)
        return torch.linalg.lstsq(x,y).solution
    w = fit(train,motion)
    def rollout(a,z0):
        x = a.reshape(*a.shape[:2],5,10)
        return z0+torch.cat((x,torch.ones_like(x[...,:1])),-1).matmul(w).sum(-2)
    # Independent point of comparison: fit the same physical sensor over a 25-step window
    # with one shared response and five separate terminal coefficients.
    def impulse(a):
        return torch.cat((a[:,:,:-5].sum(-2),a[:,:,-5:].flatten(-2)), -1)
    inputs = impulse(a[:64]).flatten(0,1)
    y = (z[:64,:,-1,:2]-z[:64,:,0,:2]).flatten(0,1)
    w_end = fit(inputs,y)
    results = {}
    for label, ix in (("cal",slice(64,80)),("test",slice(80,None))):
        y=z[ix,:,-1,:2]
        s=z[ix,:1,0,:2]
        x=impulse(a[ix])
        p=s+torch.cat((x,torch.ones_like(x[...,:1])),-1)@w_end
        q=rollout(a[ix],s)
        for key, pred, goal in (("one",q,y),("one_wrong_plan",q.roll(1,1),y),
                                ("one_wrong_goal",q,y.roll(1,1)),("long",p,y),
                                ("wrong",p.roll(1,1),y),("observed",y,y)):
            score=pair_metrics((pred[:,:,None]-goal[:,None]).square().mean(-1).numpy(), dist[ix])
            results.setdefault(label,{})[key]=score
            print(label,key,sum(score["correct"]),sum(score["trials"]),flush=True)
    (HERE/"control-recourse-calibration.json").write_text(json.dumps(dict(groups=ids.tolist(),results=results)))


if __name__ == "__main__":
    torch.set_num_threads(1)
    run()
