"""Interleave paired CPU timings of the ordinary and constrained pixel training steps."""
import json
import sys
import time
import torch
from episodic_displacement import hidden
from method_pilot import HERE
from protected_pixels import SIGReg
from realized_credit import correct,witnesses
from shared_goal_gradient import route
from spatial_reference import make_spatial


def run(rival=False):
    torch.set_num_threads(1)
    torch.manual_seed(815)
    image=torch.randn(16,4,3,64,64)
    actions=torch.randn(16,3,10)
    with torch.random.fork_rng():
        template=make_spatial(10).state_dict()
    modes=['ordinary','interval','calibrated'] if rival else ['ordinary','cone','post_cone']
    rows={m:[] for m in modes}
    for block in range(6):
        for i in range(3):
            name=modes[(block+i)%3]
            model=make_spatial(10)
            model.load_state_dict(template)
            reg=SIGReg(num_proj=128)
            opt=torch.optim.AdamW(model.parameters(),lr=4e-4,weight_decay=.001)
            torch.manual_seed(1073)
            times=[]
            for j in range(6):
                start=time.process_time()
                model.train()
                z=model.encode({'pixels':image})['emb']
                a=model.action_encoder(actions)
                teacher=model.predict(z[:,:3],a)
                base=(teacher-z[:,1:]).square().mean()+.09*reg(z.transpose(0,1))
                model.pred_proj.eval()
                p=model.predict(z[:,:2],a[:,:2])[:,-1]
                q=model.predict(torch.cat((z[:,:2],p[:,None]),1),a)[:,-1]
                loss=(q-z[:,3]).square().mean()
                if rival and name!='ordinary':
                    from rival_interval import training
                    loss=loss+training(model,z[:,:2],a,p,z[:,2],z[:,3],q,name)
                elif name=='cone':
                    loss=loss+route(model,z[:,:2],a,p,z[:,3],loss,'cone',observed=z[:,2])
                elif name=='post_cone':
                    n,s=witnesses(model,z[:,:2],a,p,z[:,2],z[:,3])
                opt.zero_grad()
                (base+loss).backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
                opt.step()
                if name=='post_cone':
                    with torch.no_grad():
                        updated=model.encode({'pixels':image[:,:2]})['emb']
                        key=hidden(model,updated,model.action_encoder(actions[:,:2]))[:,-1]
                        head=model.pred_proj.net[-1]
                        correct(head,key,updated[:,-1]+head(key)-p,n,s,name)
                times.append(time.process_time()-start)
            rows[name].append(sum(times[1:])/5)
    output='rival-timing.json' if rival else 'shared-goal-timing.json'
    (HERE/output).write_text(json.dumps(rows,allow_nan=False))
    print(rows,flush=True)


if __name__=='__main__':
    run('--rival' in sys.argv[1:])
