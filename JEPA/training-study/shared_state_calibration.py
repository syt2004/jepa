"""Can past inputs predict the missing middle, and does sharing the corrected head matter?"""
import torch
from episodic_displacement import hidden
from protected_pixels import images
from shared_goal_pixels import score


@torch.no_grad()
def probe(model,raw,u,bank,seed,matched=False,slots=False):
    model.eval()
    z=torch.cat([model.encode({'pixels':images(v)})['emb'] for v in raw.split(16)])
    A=model.action_encoder(u)
    keys,targets=[],[]
    for t in range(4):
        h=z[:,t:t+2]
        ac=A[:,t:t+2]
        key=hidden(model,h,ac)[:,-1]
        p=model.predict(h,ac)[:,-1]
        keys.append(key)
        targets.append(z[:,t+2]-p)
    keys,targets=torch.stack(keys,1).double(),torch.stack(targets,1).double()
    order=torch.randperm(len(z),generator=torch.Generator().manual_seed(seed+497))
    fit,cal=order[:288],order[288:]
    x,y=keys[fit].flatten(0,1),targets[fit].flatten(0,1)
    cx,cy=keys[cal].flatten(0,1),targets[cal].flatten(0,1)
    xmean=x.mean(0)
    x=x-xmean
    gram=x.T@x
    rows={}
    for mode in ('target','foreign','bias'):
        goal=(targets[fit].roll(1,0) if mode=='foreign' else targets[fit]).flatten(0,1)
        avg=goal.mean(0)
        best=float('inf')
        for ridge in (.003,.03,.3):
            w=torch.linalg.solve(gram+torch.eye(len(gram),dtype=gram.dtype)*ridge*gram.diag().mean(),x.T@(goal-avg))
            if mode=='bias':
                w=torch.zeros_like(w)
            b=avg-xmean@w
            for scale in (0.,.25,.5,1.):
                error=float(((cx@w+b)*scale-cy).square().mean())
                if error<best:
                    best=error
                    delta=(scale*w.T.float(),scale*b.float())
                    settings=(ridge,scale)
        row={}
        for name,write,read in [('writer',True,False),('reader',False,True),('shared',True,True)]:
            row[name]=score(model,bank,delta,write,read)
            if matched:
                row['matched_'+name]=score(model,bank,delta,write,read,reader_history=2)
        row.update(ridge=settings[0],scale=settings[1],calibration_mse=best)
        if slots and mode=='target':
            configs={'01':(0,1),'12':(1,2),'02':(0,2),'012':(0,1,2),'201':(2,0,1),'021':(0,2,1)}
            row['slots']={tag:{name:score(model,bank,delta,writer,reader,reader_history=len(pos),reader_slots=pos)
                               for name,writer,reader in [('native',False,False),('writer',True,False),
                                                         ('reader',False,True),('shared',True,True)]}
                          for tag,pos in configs.items()}
        rows[mode]=row
    return rows
