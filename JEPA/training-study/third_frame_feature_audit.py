"""Which part of the small projected gradient needs the actual prefix and future correspondence?"""
import json
import sys

import numpy as np
import torch

from equal_log_update import factual,regularized
from method_pilot import HERE,ROOT,SEEDS,model_for,panel
from third_frame_constraint import third


def basis(x):
    q,s,_=torch.linalg.svd(x.T,full_matrices=False)
    return q[:,s>s[0]*1e-10]


def fraction(f,r,q):
    g=f.T@r
    return float((g-q@(q.T@g)).square().sum()/g.square().sum().clamp_min(1e-18))


@torch.no_grad()
def run(task):
    parts=[panel(task,ROOT/name/task/"observations.npz") for name in ("timing","prospective","replication")]
    z,u=(torch.cat([p[i] for p in parts]) for i in (0,1))
    m=model_for(task,u.shape[-1]//5).eval().requires_grad_(False)
    head=m.pred_proj.net[-1]
    orig=head.weight.clone()
    f,g,p,y,_=factual(m,z,u)
    report={}
    for seed in SEEDS:
        gen=torch.Generator().manual_seed(seed)
        perm=torch.randperm(len(z),generator=gen)
        fit=perm[:64]
        base=regularized(torch.cat((f[fit],g[fit])),torch.cat((z[fit,2]-p[fit],z[fit,3]-y[fit])).double())
        base*=min(1.,float(.02*orig.norm()/base.norm()))
        head.weight.copy_(orig+base.T.float())
        f1,g1,mid,end,_=factual(m,z,u)
        F=third(m,z,u,mid,end)
        r=(z[:,4]-head(F.float())).double()
        src,foreign=perm[:48],perm[64:]
        assert len(src)==len(foreign)==48
        groups={}
        for tag,ix in (("same",src),("other",foreign)):
            X=torch.cat((f1[ix],g1[ix]))
            Q=basis(X)
            feats,res=F[src],r[src]
            remain=feats-(feats@Q)@Q.T
            wrong=[fraction(feats,res.roll(j,0),Q) for j in range(1,len(src))]
            groups[tag]={"actual":fraction(feats,res,Q),"shuffled_mean":float(np.mean(wrong)),
                         "independent_isotropic_residual_ratio_of_expectations":float(remain.square().sum()/feats.square().sum()),
                         "dimension":Q.shape[1]}
        report[str(seed)]=groups
        head.weight.copy_(orig)
    (HERE/f"third-frame-feature-audit-{task}.json").write_text(json.dumps(report,allow_nan=False))
    print(task,report[str(SEEDS[0])],flush=True)


if __name__=="__main__":
    torch.set_num_threads(2)
    run(sys.argv[1])
