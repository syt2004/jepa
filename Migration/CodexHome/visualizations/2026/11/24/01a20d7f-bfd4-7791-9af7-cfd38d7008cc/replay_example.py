from pathlib import Path
import sys,json
import numpy as np
import torch
sys.path.insert(0,str(Path.cwd()/'training-study'))
from control_alias import commands,rollout,model_for
from physics import environment
from task_units import error_units,native
torch.set_num_threads(2)
t=sys.argv[1];ep={'cube':240,'pusht':161}[t]
log=json.loads(Path(f'training-study/control-alias-6-{t}.json').read_bytes())
r=log['ids'].index(ep)
d=np.load(f'witness-study/{t}/observations.npz')
i=int(np.flatnonzero((d['eps']//101 if t=='pusht' else d['eps'])==ep).item())
rep=np.load(f'witness-study/replication/{t}/observations.npz')
bank=commands(rep['actions'].reshape(-1,5,len(d['mean']))[log['donors']],None,None)[:,2:]
env,push=environment(t)
model=model_for(t,len(d['mean'])).requires_grad_(False)
def encode(frames):
    v=torch.from_numpy(np.stack(frames)).permute(0,3,1,2).float()/255
    if v.shape[-2:]!=(224,224):v=torch.nn.functional.interpolate(v,(224,224),mode='bilinear',align_corners=False,antialias=True)
    v=(v-torch.tensor([.485,.456,.406])[None,:,None,None])/torch.tensor([.229,.224,.225])[None,:,None,None]
    return model.encode({'pixels':v[:,None]})['emb'][:,0]
def replay(cmd):
    if t=='pusht':
        s=d['state'][2*i].copy();push.configure(env,911+i,s,s[-2:])
    else:
        env.reset(seed=911+i)
        env.set_state(d['qpos'][2*i].copy(),d['qvel'][2*i].copy())
        pos=d['qpos'][2*i+1]
        adr=int(env._model.jnt_qposadr[env._model.joint('object_joint_0').id])
        env.set_target_pos(0,pos[adr:adr+3],pos[adr+3:adr+7])
    frames=[env.render().copy()];states=[]
    for k,a in enumerate(np.concatenate((d['actions'][i,:10],cmd))):
        obs,*_=env.step(a.astype(np.float64))
        if k==4 or k>=9:frames.append(env.render().copy())
        if k>=9:states.append(native(t,obs['state']).copy() if t=='pusht' else env._data.joint('object_joint_0').qpos[:3].copy())
    return np.stack(frames),np.stack(states)
def norm(x):return torch.tensor((x-d['mean'])/d['sd'],dtype=torch.float32)
pre=norm(d['actions'][i,:10]).reshape(1,2,-1);opts=norm(bank).reshape(1,12,-1)
with torch.inference_mode():
    cases=[]
    for j,pair in enumerate(bank):
        data=[replay(x) for x in pair]
        fr=np.stack([x[0] for x in data]);st=np.stack([x[1] for x in data])
        np.testing.assert_array_equal(fr[0,:3],fr[1,:3])
        if j==0:q=rollout(model,encode(fr[0,:2])[None],pre,opts)[0].reshape(6,2,-1).double()
        y=encode(fr[:,-1]).double()
        align=torch.nn.functional.cosine_similarity((q[j,1]-q[j,0])[None],(y[1]-y[0])[None]).item()
        gap=float(error_units(t,st[0,-1],st[1,-1],local=True))
        np.testing.assert_allclose(gap,log['groups']['cancelled']['physical'][r][j],atol=1e-5)
        cases.append((gap,align,j,fr[:,2:],st))
    hits=sum((1+np.sign(b))/2 for a,b,*_ in cases if a>.01)
    np.testing.assert_allclose(hits,log['groups']['cancelled']['hits'][r])
    gap,al,j,frames,states=max((e for e in cases if e[0]>.01 and e[1]<0),key=lambda e:e[0])
    np.savez_compressed(Path(__file__).parent/f'{t}-replay.npz',frames=frames,states=states,actions=bank[j],gap=gap,cosine=al,episode=ep,donor=log['donors'][j])
    print(t,ep,j,gap,al,frames.shape,states[:,-1])
env.close()
