"""Matched partial fine-tuning on recorded controls. The vision encoder stays fixed."""
import sys,json
from pathlib import Path
import torch,numpy as np
from run import ROOT,HERE,DATA,load_model,Embedder
from loss import forecast,witness_loss

def main(task):
    torch.set_num_threads(2)
    folder=HERE/task
    with np.load(folder/'observations.npz') as f:
        h=torch.from_numpy(f['start'][:,None]);g=torch.from_numpy(f['goal'])
        a=torch.tensor((f['actions']-f['mean'])/f['sd'],dtype=torch.float32).reshape(64,5,-1)
    rng=np.random.default_rng(60151);perm=rng.permutation(64);train=perm[:48];test=perm[48:]
    cache=Path('C:/Users/yangliuxiang/.codex/visualizations/2026/11/21/01a1fd49-a647-7491-b5f6-3962112723df/lewm-study-cache')
    weights=torch.load({'pusht':DATA/'weights.pt','reacher':ROOT/'variance-study/reacher/weights.pt'}.get(task,cache/task/'weights.pt'),weights_only=True)
    m=load_model(DATA/'weights.pt');m.action_encoder=Embedder(input_dim=a.size(2),emb_dim=192)
    order=[(rng.choice(train,8,replace=False),rng.choice(train,32,replace=True)) for _ in range(32)]
    results=[]
    for mode in ['unchanged','mse','tangent','witness']:
        m.load_state_dict(weights);m.eval().requires_grad_(False)
        output=m.pred_proj.net[-1];output.requires_grad_(True)
        opt=torch.optim.AdamW(output.parameters(),lr=1e-5)
        if mode!='unchanged':
            for batch,donors in order:
                if mode=='mse':loss=(forecast(m,h[batch],a[batch])-g[batch]).square().mean()
                elif mode=='tangent':loss=witness_loss(m,h[batch],a[batch],g[batch],a[donors].reshape(8,4,5,-1))
                else:
                    observed=a[batch];other=observed[:,None]+.25*(a[donors].reshape(8,4,5,-1)-observed[:,None])
                    z=forecast(m,h[batch],observed)
                    zz=forecast(m,h[batch,None].expand(-1,4,-1,-1).reshape(32,1,-1),other.reshape(32,5,-1)).reshape(8,4,-1)
                    positive=(z-g[batch]).square().mean(-1)
                    challenger=(zz-g[batch,None]).square().mean(-1).min(1).values
                    loss=(positive+torch.relu(positive-challenger)).mean()
                opt.zero_grad();loss.backward()
                torch.nn.utils.clip_grad_norm_(output.parameters(),1.)
                opt.step()
        with torch.inference_mode():
            for q in test:
                donors=np.random.default_rng(751+q).choice(np.delete(np.arange(64),q),31,replace=False)
                acts=torch.cat([a[q:q+1],a[q]+.25*(a[donors]-a[q])])
                p=forecast(m,h[q:q+1].expand(32,-1,-1),acts);c=(p-g[q]).square().sum(-1)
                results.append(dict(q=int(q),mode=mode,wrong=bool(c[1:].min()<c[0]-1e-7),gap=float((c[0]-c[1:].min()).clamp_min(0)),base=float(c[0])))
    (folder/'tune.json').write_text(json.dumps(results))
    print(task,[(k,sum(r['wrong'] for r in results if r['mode']==k),round(np.mean([r['gap'] for r in results if r['mode']==k]),3)) for k in ['unchanged','mse','tangent','witness']],flush=True)

if __name__=='__main__':main(sys.argv[1])
