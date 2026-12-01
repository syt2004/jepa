"""Fit joint decision supervision using three factual prefixes of ordinary logs."""
import json
import sys
import torch
from joint_goal_cost import joint_loss
from method_pilot import HERE,SEEDS
from protected_pixels import images,SIGReg
from shared_goal_pixels import prepare,score
from spatial_reference import make_spatial


def run(task,full=False):
    frames,actions,ids,test,bank=prepare(task)
    out={'train':ids.tolist(),'test':test.tolist(),'seeds':{}}
    for seed in SEEDS:
        rng=torch.Generator().manual_seed(seed+1301)
        batches=[(torch.randperm(len(frames),generator=rng)[:16],
                  torch.randint(2,(16,1),generator=rng)+torch.arange(5)) for _ in range(256)]
        out['seeds'][str(seed)]={}
        for mode in (('full',) if full else ('point','exact','scale','foreign')):
            torch.manual_seed(seed)
            m=make_spatial(actions.shape[-1])
            opt=torch.optim.AdamW(m.parameters(),lr=4e-4,weight_decay=.001)
            reg=SIGReg(num_proj=128)
            for j,(ix,t) in enumerate(batches):
                m.train()
                z=m.encode({'pixels':images(frames[ix[:,None],t])})['emb']
                a=m.action_encoder(actions[ix[:,None],t[:,:4]])
                teacher=m.predict(z[:,:3],a[:,:3])
                torch.manual_seed(seed*1103+j)
                base=(teacher-z[:,1:4]).square().mean()+.09*reg(z.transpose(0,1))
                m.pred_proj.eval()
                context=z[:,:2]
                for h in (1,2,3):
                    pred=m.predict(context[:,-3:],a[:,max(0,h-2):h+1])[:,-1:]
                    context=torch.cat((context,pred),1)
                loss=base+joint_loss(context[:,2:],z[:,2:],mode)
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(m.parameters(),1.,error_if_nonfinite=True)
                opt.step()
            out['seeds'][str(seed)][mode]=score(m,bank)['rollout']
            print(task,seed,mode,flush=True)
    stem='joint-goal-prefix-full' if full else 'joint-goal-prefix'
    (HERE/f'{stem}-{task}.json').write_text(json.dumps(out,allow_nan=False))


if __name__=='__main__':
    torch.set_num_threads(1)
    run(sys.argv[1],'--full' in sys.argv)
