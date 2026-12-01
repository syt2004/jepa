"""Control whether comparable observations and actions support transfer of real displacements."""
import json
import sys
import torch
import numpy as np
from log_displacement import views,test
from method_pilot import HERE,ROOT,model_for,panel
from episodic_displacement import rollout


class TransitionReadout:
    def __init__(self,z,u,y,mode,width=1.):
        self.mode=mode
        # A single transition is the unit of a reference observation. No test labels enter the bank.
        self.z=z.flatten(0,1).double()
        self.u=u.flatten(0,1).double()
        self.sz=self.bandwidth(self.z)*width
        self.su=self.bandwidth(self.u)*width
        target=(y-z if mode!="endpoint" else y).flatten(0,1).double()
        self.mean=target.mean(0)
        kernel=self.kernel(self.z,self.u)
        self.weight=torch.linalg.solve(kernel+.1*torch.eye(len(kernel),device=kernel.device,dtype=kernel.dtype),target-self.mean)

    @staticmethod
    def bandwidth(x):
        return torch.pdist(x).square().median().clamp_min(1e-16)

    def kernel(self,z,u):
        dz=torch.cdist(z,self.z).square()/self.sz
        du=torch.cdist(u,self.u).square()/self.su
        if self.mode=="state":
            return (-dz).exp()
        if self.mode=="action":
            return (-du).exp()
        return (-(dz+du)).exp()

    def __call__(self,z,u):
        k=self.kernel(z.flatten(0,1).double(),u.flatten(0,1).double())
        value=(k@self.weight+self.mean).reshape_as(z).to(z)
        return value if self.mode=="endpoint" else z+value


@torch.no_grad()
def run(task):
    parts=[panel(task,ROOT/d/task/"observations.npz") for d in ("prospective","timing","replication")]
    z,u=(torch.cat([p[i] for p in parts]) for i in (0,1))
    ids=np.concatenate([p[2] for p in parts])
    model=model_for(task,u.shape[-1]//5).eval()
    tests,plan=views(task,ids)
    ac=model.action_encoder(u)
    order=np.random.default_rng(117).permutation(len(z))
    tr,cal=order[:80],order[80:]
    out={"train":ids[tr].tolist(),"cal":ids[cal].tolist(),"ids":{k:v[0] for k,v in tests.items()},
         "plans":plan[3],"arms":{"native":test(model,model.predict,tests,plan)},"selection":{}}
    for mode in ("motion","endpoint","action","state","wrong"):
        best=None
        src=ac[tr].roll(1,0) if mode=="wrong" else ac[tr]
        for width in (.25,1.,4.):
            predictor=TransitionReadout(z[tr,:-1],src,z[tr,1:],mode,width)
            trajectory=rollout(predictor,z[cal,:1],ac[cal])[:,1:]
            mse=float((trajectory-z[cal,1:]).square().mean())
            if best is None or mse<best[0]:
                best=mse,width,predictor
        out["arms"][mode]=test(model,best[2],tests,plan)
        out["selection"][mode]=best[:2]
    (HERE/f"metric-transition-{task}.json").write_text(json.dumps(out,allow_nan=False))
    print(task,flush=True)


if __name__=="__main__":
    torch.set_num_threads(1)
    for task in sys.argv[1:]:
        run(task)
