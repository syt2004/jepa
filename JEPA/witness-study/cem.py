"""Seed the published CEM update with a genuinely goal-reaching action plan."""
import sys,json,hashlib
from pathlib import Path
import torch,numpy as np
from run import HERE,ROOT,load_model,DATA,Embedder

@torch.inference_mode()
def main(task,prospective=False,centered=False,timing=False,placement=None,repeat=False,replicate=False,unshifted=False,task_units=False,factual=False,pair_arm=None,pair_repeat_seed=None,audit_folder=None):
    torch.set_num_threads(1 if audit_folder or ((centered or placement or repeat) and not replicate) else 3)
    files=HERE/("timing" if timing else "prospective")/task if prospective else HERE/task
    if task_units: files=HERE/"task-units"/task
    if factual: files=HERE/"factual-support"/task
    if pair_arm: files=HERE/"factual-support"/task/pair_arm
    if audit_folder is not None: files=audit_folder
    if pair_repeat_seed is not None:
        assert (pair_arm or audit_folder is not None) and prospective
        query_indices=[r["q"] for r in json.loads((files/"scores.json").read_bytes())]
    if replicate: files=HERE/"replication"/task
    if placement:
        files=files/("placement-"+placement)
    x=np.load(files/'observations.npz')
    stats=json.loads((HERE/task/'scale.json').read_text())
    if prospective:
        scores=(files/'scores.json').read_bytes()
        assert len(json.loads(scores))==len(x['eps'])
        digest=hashlib.sha256(scores).hexdigest()
        if task_units or factual or pair_arm or audit_folder is not None: assert digest==(files/"frozen-sha256.txt").read_text()
        fingerprint=files/'prediction-sha256.txt'
        if fingerprint.exists():
            assert digest==fingerprint.read_text()
        else:
            fingerprint.write_text(digest)
    mu,sd=np.array(stats['mean']),np.array(stats['sd'])
    m=load_model(DATA/'weights.pt')
    cache=Path('C:/Users/yangliuxiang/.codex/visualizations/2026/11/21/01a1fd49-a647-7491-b5f6-3962112723df/lewm-study-cache')
    paths={'pusht':DATA/'weights.pt','reacher':ROOT/'variance-study/reacher/weights.pt'}
    dim=len(mu);m.action_encoder=Embedder(input_dim=5*dim,emb_dim=192)
    m.load_state_dict(torch.load(paths.get(task,cache/task/'weights.pt'),weights_only=True),strict=True);m.eval()
    def rollout(h,acts):
        a=m.action_encoder(acts);v=h.expand(len(a),1,-1)
        for t in range(5):v=torch.cat([v,m.predict(v[:,-3:],a[:,max(0,t-2):t+1])[:,-1:]],1)
        return v[:,-1]
    actions=[];rows=[]
    for q in range(16 if centered or repeat else len(x['eps']) if prospective else 12):
        h=torch.from_numpy(x['start'][q]);g=torch.from_numpy(x['goal'][q])
        mean=torch.tensor((x['actions'][q]-mu)/sd,dtype=torch.float32).reshape(5,-1)
        if centered:
            g=rollout(h,mean[None])[0]
        init=(rollout(h,mean[None])[0]-g).square().sum().item()
        seed=910231 if pair_arm else 181964 if factual else 337013 if task_units else 61493 if replicate else 86173 if repeat else 40413 if placement else 29031 if timing else 13331 if prospective else 72
        query_seed=seed+q if pair_repeat_seed is None else pair_repeat_seed+query_indices[q]
        std=torch.ones_like(mean);gen=torch.Generator().manual_seed(query_seed)
        for _ in range(30):
            noise=torch.randn((300,*mean.shape),generator=gen)
            if replicate and placement=="late" and not unshifted: noise=noise.roll(1,dims=1)
            a=noise*std+mean;a[0]=mean
            c=(rollout(h,a)-g).square().sum(-1);el=a[c.topk(30,largest=False).indices]
            mean,std=el.mean(0),el.std(0)
        score=(rollout(h,mean[None])[0]-g).square().sum().item()
        raw=mean.numpy().reshape(25,dim)*sd+mu
        actions.append(raw);rows.append(dict(q=q,start=init,final=score))
        if prospective and len(rows)%8==0:
            print(task,len(rows),flush=True)
    name='repeat' if repeat else 'centered' if centered else 'cem'
    if pair_repeat_seed is not None: name="seed-"+str(pair_repeat_seed)
    if unshifted: name='unshifted'
    np.save(files/(name+'-actions.npy'),actions);(files/(name+'.json')).write_text(json.dumps(rows))
if __name__=='__main__':
    placement=sys.argv[sys.argv.index('--placement')+1] if '--placement' in sys.argv else None
    main(sys.argv[1],'--prospective' in sys.argv,'--centered' in sys.argv,'--timing' in sys.argv,placement,'--repeat' in sys.argv,'--replicate' in sys.argv,'--unshifted' in sys.argv,'--task-units' in sys.argv,'--factual' in sys.argv)
