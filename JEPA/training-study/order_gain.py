"""Separate action-response magnitude from direction after replacing the middle latent."""
import json
import sys
import numpy as np
import torch
from useful_residual import panels_for
from method_pilot import HERE,model_for


@torch.no_grad()
def run(task):
    panels=panels_for(task)
    result={"test":{}}
    fitted={}
    for tag,src in panels.items():
        with np.load(HERE/f"order-{tag}-{task}.npz") as f:
            cmds,actual,middle=[torch.from_numpy(f[k]) for k in ("actions","end","middle")]
            ids=f["ids"].tolist()
        m=model_for(task,cmds.shape[-1]//5).eval().requires_grad_(False)
        pre=torch.from_numpy(src["pre"])[:,1:]
        prev=torch.from_numpy(src["prefix"])[:,-1:]
        ends={"observed":[],"imagined":[]}
        for j in (0,1):
            first=torch.cat([prev,cmds[:,j:j+1]],1)
            act=m.action_encoder(torch.cat([first,cmds[:,1-j:2-j]],1))
            p=m.predict(pre,m.action_encoder(first))[:,-1:]
            for key,center in (("observed",middle[:,j:j+1]),("imagined",p)):
                ends[key].append(m.predict(torch.cat([pre,center],1),act)[:,-1].double())
        truth=(actual[:,0]-actual[:,1]).double()
        record={"ids":ids,"energy":truth.square().sum(1).tolist(),"sources":{}}
        for k,(left,right) in ends.items():
            delta=left-right
            norm=delta.square().sum(1)
            dot=(delta*truth).sum(1)
            if tag=="primary":
                fitted[k]=float((dot.sum()/norm.sum().clamp_min(1e-12)).clamp_min(0))
            per=(dot/norm.clamp_min(1e-14)).clamp_min(0)
            def energy(scale):
                return (scale*delta-truth).square().sum(1).tolist()
            record["sources"][k]={"raw":energy(1),"adjusted":energy(fitted[k]),"direction_only":energy(per[:,None]),
                                  "pred_energy":norm.tolist(),"dot":dot.tolist()}
        observed=ends["observed"][0]-ends["observed"][1]
        imagined=ends["imagined"][0]-ends["imagined"][1]
        record["hybrid"]={}
        for key,direction,magnitude in (("true_direction",observed,imagined),("true_magnitude",imagined,observed)):
            d=torch.nn.functional.normalize(direction,dim=1,eps=1e-12)*magnitude.norm(dim=1,keepdim=True)
            record["hybrid"][key]=(d-truth).square().sum(1).tolist()
        result["test"][tag]=record
    result["calibration"]=fitted
    (HERE/f"order-gain-{task}.json").write_text(json.dumps(result,allow_nan=False))


if __name__=="__main__":
    torch.set_num_threads(2)
    for task in sys.argv[1:]:
        run(task)
