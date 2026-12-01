"""Small matched pixel-to-planning experiment with a profiled early-error trajectory."""
import json
import sys
import time
import numpy as np
import torch
from method_pilot import HERE
from choice_pixels import prepare,images,new_model,evaluate,SIGReg
from motion_pixels import branch_scores
from rollout_loss import three_step_loss


def run(task,seed,steps,modes):
    raw,u,plans,groups=prepare(task)
    for mode in modes:
        assert mode in ("inherited","wrong","ordinary")
        path=HERE/f"offset-pixels-{task}-{seed}-{steps}-{mode}.json"
        if path.exists():
            continue
        torch.manual_seed(seed)
        m=new_model(u.shape[-1],"native")
        sig=SIGReg()
        optimizer=torch.optim.AdamW(m.parameters(),lr=5e-5,weight_decay=.001)
        sampler=torch.Generator().manual_seed(seed+315)
        initial=next(m.encoder.parameters()).detach().clone()
        start=time.perf_counter()
        for step in range(steps):
            batch=torch.randperm(64,generator=sampler)[:8]
            times=torch.randint(3,(8,1),generator=sampler)+torch.arange(4)
            m.train()
            torch.manual_seed(seed*1009+step)
            enc=m.encode({"pixels":images(raw[batch[:,None],times]),"action":u[batch[:,None],times[:,:3]]})
            z,a=enc["emb"],enc["act_emb"]
            pred=m.predict(z[:,:3],a)
            loss=(z[:,1:]-pred).square().mean()+.09*sig(z.transpose(0,1))
            loss=loss+three_step_loss(m,z,a,mode)
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(),1.,error_if_nonfinite=True)
            optimizer.step()
        elapsed=time.perf_counter()-start
        changed=float((next(m.encoder.parameters()).detach()-initial).abs().max())
        assert changed>0
        scores=evaluate(m,raw,u,plans)
        branch=branch_scores(m,task,groups[:64],aligned=task=="reacher")
        assert not set(groups[:64])&set(branch["ids"])
        result={"seed":seed,"steps":steps,"train":groups[:64].tolist(),"validation":groups[64:96].tolist(),
                "plans":groups[96:].tolist(),"encoder_delta":changed,"train_seconds":elapsed,"scores":scores,"branch":branch}
        temp=path.with_suffix(".tmp")
        temp.write_text(json.dumps(result,allow_nan=False))
        temp.replace(path)
        print(task,seed,mode,round(elapsed,1),flush=True)


if __name__=="__main__":
    torch.set_num_threads(2)
    run(sys.argv[1],int(sys.argv[2]),int(sys.argv[3]),sys.argv[4:])
