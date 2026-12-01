"""Hold all candidate executions and the elite indices fixed; change only how elites are averaged."""
import sys
import numpy as np
import torch

from alias_start import OUT, PREVIOUS, dump, hash_file, load
from gradient_conflict import first
from loss import forecast
from path_margin import replay_path
from physics import environment
from prospective import model_for
from task_units import FIELD, error_units, native


@torch.inference_mode()
def run(task, first_hit_oracle=False):
    torch.set_num_threads(1)
    dest = OUT / task
    assert all(hash_file(dest/k)==v for k,v in load(dest/"seal.json").items())
    with np.load(PREVIOUS/task/"fresh.npz") as z:
        pack = dict(z)
    starts = np.load(dest/"starts.npy")
    env, push = environment(task)
    model = model_for(task,len(pack["sd"]))
    rows = []
    for r in load(dest/"forecast.json"):
        if "index" not in r:
            continue
        q = r["q"]
        base = np.clip(starts[r["index"],0],-1,1)
        rng = torch.Generator().manual_seed(616871+q)
        noise = torch.randn((300,5,5*len(pack["sd"])),generator=rng).reshape(300,*base.shape).numpy()
        noise[0] = 0
        raw = base+noise*pack["sd"]
        bounded = np.clip(raw,-1,1)
        goal = native(task,pack[FIELD[task]][2*q+1])
        paths = np.stack([replay_path(task,env,push,pack,q,a) for a in bounded])
        # Both environments clip each component before applying the action.
        # Verify every simulated path using the independently re-executed raw command.
        for a, path in zip(raw,paths,strict=True):
            np.testing.assert_equal(replay_path(task,env,push,pack,q,a),path)
        true_cost = error_units(task,paths[:,-1],goal)
        u = torch.tensor((bounded-pack["mean"])/pack["sd"], dtype=torch.float32).reshape(300,5,-1)
        h = torch.from_numpy(pack["start"][q]).reshape(1,1,-1).expand(300,1,-1)
        model_cost = (forecast(model,h,u)-torch.from_numpy(pack["goal"][q]).reshape(1,-1)).square().sum(-1).numpy()
        orders = {"physics":np.argsort(true_cost,kind="stable"),"model":np.argsort(model_cost,kind="stable")}
        if first_hit_oracle:
            hits = np.array([first(task,env,push,pack,q,a) for a in bounded])
            margin = error_units(task,paths,goal).min(1)
            orders["first_hit"] = np.lexsort((np.arange(300),margin,hits==0))
        result = {}
        for key,order in orders.items():
            elite = order[:30]
            means = [bank[elite].mean(0) for bank in (raw,bounded)]
            hits = [first(task,env,push,pack,q,a) for a in means]
            traces = [replay_path(task,env,push,pack,q,a) for a in means]
            result[key] = dict(elite=elite.tolist(),first=hits,
                               action_rms=float(np.mean((np.clip(means[0],-1,1)-means[1])**2)**.5),
                               max_state_difference=float(np.abs(traces[0]-traces[1]).max()),
                               endpoint=[float(error_units(task,p[-1],goal)) for p in traces])
        rows.append(dict(task=task,q=q,episode=r["episode"],results=result))
        print(task,q,"pool",flush=True)
    if first_hit_oracle:
        original=load(dest/"pool.json")
        for r,previous in zip(rows,original,strict=True):
            for key in ("physics","model"):
                assert r["results"][key]==previous["results"][key]
        dump(dest/"hit-pool.json",rows)
    else:
        dump(dest/"pool.json",rows)


if __name__=="__main__":
    run(sys.argv[1],"--hit" in sys.argv)
