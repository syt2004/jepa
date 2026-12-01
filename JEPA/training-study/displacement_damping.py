"""Test whether a displacement readout's effect survives a no-label persistence control."""
import sys
import json
import torch
import numpy as np
from episodic_displacement import rollout,readouts,probe
from log_displacement import views,test
from method_pilot import HERE,ROOT,SEEDS,model_for,panel


@torch.no_grad()
def run(task):
    parts=[panel(task,ROOT/d/task/"observations.npz") for d in ("prospective","timing","replication")]
    z,u=(torch.cat([v[i] for v in parts]) for i in (0,1))
    ids=np.concatenate([v[2] for v in parts])
    m=model_for(task,u.shape[-1]//5).eval()
    tests,plan=views(task,ids)
    previous=json.loads((HERE/f"log-displacement-{task}.json").read_bytes())
    fork=None
    if task=="pusht":
        with np.load(HERE/"logged-forks-pusht.npz") as f:
            keep=~np.isin(f["groups"],ids)
            s,y,commands=[torch.from_numpy(f[k][keep]) for k in ("start","end","actions")]
            fork=(s[:,:1],y,m.action_encoder(commands.flatten(0,1)),f["dist"][keep])
            fid=f["groups"][keep].tolist()
    def extra(reader):
        if fork is None:
            return None
        s,y,ac,d=fork
        q=rollout(reader,s.repeat_interleave(y.shape[1],0),ac)[:,-1].reshape_as(y)
        return probe(q,y,d)
    out={"fork_ids":fid if fork else [],"native":extra(m.predict),"splits":{}}
    for seed in SEEDS:
        order=np.random.default_rng(seed).permutation(len(ids))
        tr,cal=order[:80],order[80:]
        assert previous["splits"][str(seed)]["train"]==ids[tr].tolist()
        ac=m.action_encoder(u[cal])
        ref=readouts(m,z[tr],u[tr])
        out["splits"][str(seed)]={}
        for name in ("copy","motion","wrong"):
            def make(scale):
                return lambda h,a:m.predict(h,a).lerp(ref[name](h,a),scale)
            if name=="copy":
                opt=[]
                for scale in (0.,.0625,.25,.5,1.):
                    q=rollout(make(scale),z[cal,:1],ac)[:,1:]
                    opt.append((float((q-z[cal,1:]).square().mean()),scale))
                scale=min(opt)[1]
            else:
                scale=previous["splits"][str(seed)]["arms"][name]["scale"]
            pred=make(scale) if scale else m.predict
            stats=test(m,pred,tests,plan) if name=="copy" else previous["splits"][str(seed)]["arms"][name]["test"]
            out["splits"][str(seed)][name]={"scale":scale,"test":stats,"fork":extra(pred)}
    (HERE/f"displacement-damping-{task}.json").write_text(json.dumps(out,allow_nan=False))
    print(task,flush=True)


if __name__=="__main__":
    torch.set_num_threads(1)
    for task in sys.argv[1:]:
        run(task)
