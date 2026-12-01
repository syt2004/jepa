"""Change only the observed history for the exact same candidate bank, goal and state."""
import numpy as np
import torch,json,sys
from run import ROOT,HERE,load_model,DATA,Embedder,Path
from data import read

@torch.inference_mode()
def main(task):
    torch.set_num_threads(2)
    pixels,a,_,_,_,idx,_=read(task,past=True)
    source=np.load(HERE/task/'observations.npz');ids=source['idx'];raw=source['actions']
    stat=json.loads((HERE/task/'scale.json').read_text())
    mu,sd=np.array(stat['mean']),np.array(stat['sd'])
    m=load_model(DATA/'weights.pt');m.action_encoder=Embedder(input_dim=len(mu)*5,emb_dim=192)
    cache=Path('C:/Users/yangliuxiang/.codex/visualizations/2026/11/21/01a1fd49-a647-7491-b5f6-3962112723df/lewm-study-cache')
    m.load_state_dict(torch.load({'pusht':DATA/'weights.pt','reacher':ROOT/'variance-study/reacher/weights.pt'}.get(task,cache/task/'weights.pt'),weights_only=True),strict=True);m.eval()
    px=torch.from_numpy(pixels).permute(0,1,4,2,3).float()/255
    px=(px-torch.tensor([.485,.456,.406])[None,None,:,None,None])/torch.tensor([.229,.224,.225])[None,None,:,None,None]
    z=torch.cat([m.encode({'pixels':v})['emb'] for v in px.split(2)]); rows=[]
    for i,oid in enumerate(idx):
        q=int(np.where(ids==oid)[0][0])
        donors=np.random.default_rng(751+q).choice(np.delete(np.arange(len(ids)),q),31,replace=False)
        pool=np.concatenate([raw[q:q+1],raw[q]+.25*(raw[donors]-raw[q])])
        acts=np.concatenate([np.broadcast_to(a[i,:10],(len(pool),10,len(mu))),pool],1)
        enc=m.action_encoder(torch.tensor(((acts-mu)/sd).reshape(len(pool),7,-1),dtype=torch.float32))
        obs=z[i,:3].expand(len(pool),-1,-1)
        for t in range(2,7):
            obs=torch.cat([obs,m.predict(obs[:,-3:],enc[:,t-2:t+1])[:,-1:]],1)
        c=(obs[:,-1]-z[i,-1]).square().sum(1)
        old=source['pred'][q,np.r_[0,32:63]];orig=((old-source['goal'][q])**2).sum(1)
        rows.append([q,float(orig[1:].min())<orig[0]-1e-7,bool(c[1:].min()<c[0]-1e-7)])
    res=dict(n=len(rows),one=int(sum(r[1] for r in rows)),three=int(sum(r[2] for r in rows)))
    (HERE/task/'history.json').write_text(json.dumps(res));print(task,res)
if __name__=='__main__':main(sys.argv[1])
