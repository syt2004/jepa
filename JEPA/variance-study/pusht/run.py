"""Run from workspace with le-wm/.venv/Scripts/python variance-study/pusht/run.py."""
import argparse
import hashlib
import json
import sys
import types
from pathlib import Path
from datetime import datetime, timezone

D = Path(__file__).resolve().parent
ROOT = D.parents[1]
sys.path[:0] = [str(D/'deps'),str(ROOT/'le-wm')]
# Load the official environment modules without importing unrelated environments.
for package in ['stable_worldmodel','stable_worldmodel.envs','stable_worldmodel.envs.pusht']:
    module = types.ModuleType(package)
    module.__path__ = [str(D/'source'/Path(*package.split('.')))]
    sys.modules[package] = module
import stable_worldmodel.utils
from stable_worldmodel.envs.pusht.env import PushT
import numpy as np
import torch
from PIL import Image
from local_cpu import load_model, DATA

Q, K, R = 32, 8, 4
BASE_SEED = 420190

def get_queries():
    with np.load(D/'expert.npz') as f:
        state, action, offsets, lengths = [f[k] for k in ['state','action','ep_offset','ep_len']]
    clean = action[np.isfinite(action).all(axis=1)].astype(np.float64)
    mean, std = clean.mean(0), clean.std(0)
    speed = np.linalg.norm(state[:,-2:],axis=1)
    amplitude = np.nanquantile(speed,.75)
    # Repeated expert trajectories share the same initial pose.
    eligible = np.where(lengths >= 26)[0]
    _, first = np.unique(state[offsets[eligible], :5],axis=0,return_index=True)
    episodes = np.random.default_rng(BASE_SEED).choice(eligible[first], Q, replace=False)
    items = []
    for q, episode in enumerate(episodes):
        samplers = [np.random.default_rng(s) for s in np.random.SeedSequence([BASE_SEED,q]).spawn(3)]
        step = samplers[0].integers(0, lengths[episode]-25)
        idx = offsets[episode]+step
        base = action[idx:idx+25]
        def plan(rng):
            noise = rng.normal(0,.07,(5,2)).repeat(5,axis=0)
            return np.clip(base+noise,-1,1).astype(np.float32)
        ref = plan(samplers[1])
        plans = np.stack([plan(samplers[2]) for _ in range(K)])
        assert np.isfinite(plans).all() and np.isfinite(ref).all()
        items.append((episode,step,state[idx].copy(),ref,plans))
    return items,mean,std,amplitude

def configure(env, seed, start, velocity):
    env.reset(seed=int(seed), options={'state':start,'goal_state':start})
    if velocity is not None:
        env.agent.velocity = tuple(velocity)
    return env.render()

def execute(env, plan, frames=False):
    movie = []
    for t,a in enumerate(plan):
        obs,*_ = env.step(a.astype(np.float64))
        if frames and (t+1)%5 == 0:
            movie.append(env.render())
    return obs['state'], env.render(), movie

def px(images):
    x = torch.from_numpy(np.stack(images)).permute(0,3,1,2).float()/255
    return (x-torch.tensor([.485,.456,.406])[None,:,None,None])/torch.tensor([.229,.224,.225])[None,:,None,None]

def save_frame(q,k,r,t,frame):
    path = D/'frames'/f'q{q:02}'
    path.mkdir(parents=True,exist_ok=True)
    Image.fromarray(frame).save(path/f'k{k}_r{r}_t{t:02}.png')

def main(args):
    items,mean,std,amp = get_queries()
    print('action moments',mean,std,'q75 speed',amp,flush=True)
    dirs = np.array([[1,0],[-1,0],[0,1],[0,-1]])*amp
    env = PushT()
    if args.frames is not None:
        q,k,r = args.frames
        ep,step,start,reference,plans=items[q]
        init=configure(env,BASE_SEED+q,start,None)
        _,goal,_=execute(env,reference)
        init=configure(env,BASE_SEED+q,start,None if r<0 else dirs[r])
        _,_,movie=execute(env,plans[k],True)
        save_frame(q,k,r,0,init)
        for t,im in enumerate(movie,1): save_frame(q,k,r,5*t,im)
        save_frame(q,-1,-1,25,goal)
        return
    torch.set_num_threads(4)
    model = load_model(DATA/'weights.pt').eval()
    (D/'parts').mkdir(exist_ok=True)
    for q,(ep,step,start,reference,plans) in enumerate(items):
        part = D/'parts'/f'{q:02}.npz'
        if part.exists(): continue
        init=configure(env,BASE_SEED+q,start,None)
        goal_s,goal_img,_=execute(env,reference)
        obs_imgs=[goal_img]
        states=[]
        for k,plan in enumerate(plans):
            branch_states=[]
            for r,velocity in enumerate([None,None,*dirs]):
                raw=configure(env,BASE_SEED+q,start,velocity)
                assert np.array_equal(init,raw)
                s,img,_=execute(env,plan)
                if r==1:
                    assert np.array_equal(s,branch_states[0]) and np.array_equal(img,obs_imgs[-1])
                    continue
                obs_imgs.append(img)
                branch_states.append(s)
            states.append(branch_states)
        embeddings=[]
        with torch.inference_mode():
            for j in range(0,len(obs_imgs),8):
                embeddings.extend(model.encode({'pixels':px(obs_imgs[j:j+8])[:,None]})['emb'][:,0].numpy())
            pixels=px([init]).reshape(1,1,1,3,224,224).expand(1,K,1,3,224,224)
            actions=torch.tensor(((plans-mean)/std).reshape(1,K,5,10),dtype=torch.float32)
            pred=model.rollout({'pixels':pixels},actions)['predicted_emb'][0,:,-1].numpy()
        ends=np.array(embeddings[1:]).reshape(K,R+1,-1)
        success,dist=zip(*(env.eval_state(goal_s,s) for group in states for s in group))
        np.savez(part,z=ends[:,1:],native=ends[:,0],pred=pred,goal=embeddings[0],physical=np.reshape(dist,(K,R+1))[:,1:],success=np.reshape(success,(K,R+1))[:,1:],states=states,goal_state=goal_s,episode=ep,step=step,start=start,actions=plans,reference=reference,seed=BASE_SEED+q)
        print('completed',q, datetime.now(timezone.utc).isoformat(),flush=True)
    rows=[np.load(D/'parts'/f'{q:02}.npz') for q in range(Q)]
    merged={k:np.stack([x[k] for x in rows]) for k in rows[0].files}
    np.savez_compressed(D/'endpoints.npz',**merged,branch_velocity=dirs,action_mean=mean,action_std=std)
    print('saved endpoints',flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--frames',nargs=3,type=int,metavar=('QUERY','CANDIDATE','BRANCH'))
    main(p.parse_args())
