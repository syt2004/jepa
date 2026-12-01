"""Stream original low-dimensional transitions, fit dynamics, then label historical CEM edits."""
import json
import sys
from pathlib import Path

import h5py
import numpy as np
import pyarrow as pa
import torch
from torch import nn

from data import Prefix
from log_path_risk import predict
from path_order import WAITS,subsets,summarize
from physical_risk import BATCHES,OUT,ROOT,TASKS,features,load,model_for,trajectory
from task_units import FIELD,error_units,native

COHORTS = ("prospective","timing","task-units","factual-support")


def fetch(path,header,offset,file,requested):
    """Read only requested, unfiltered HDF5 chunks from the compressed stream."""
    result,requests = {},[]
    for key,idx in requested.items():
        ds=file[key]
        assert ds.id.get_create_plist().get_nfilters()==0 and ds.chunks[1:]==ds.shape[1:]
        result[key]=np.empty((len(idx),*ds.shape[1:]),ds.dtype)
        chunk=idx//ds.chunks[0]
        # Indices need not be sorted, and each compressed chunk is read once.
        order=np.argsort(chunk,kind="stable")
        for where in np.split(order,np.flatnonzero(np.diff(chunk[order]))+1):
            lo=int(chunk[where[0]]*ds.chunks[0])
            info=ds.id.get_chunk_info_by_coord((lo,)+(0,)*(ds.ndim-1))
            requests.append((offset+info.byte_offset,info.size,key,where,idx[where]-lo))
    with pa.CompressedInputStream(pa.OSFile(str(path),"rb"),"zstd") as stream:
        pos=0
        for at,size,key,where,index in sorted(requests,key=lambda r:r[0]):
            if at+size<=len(header):
                blob=header[at:at+size]
            else:
                while pos<at:
                    b=stream.read(min(at-pos,16<<20))
                    if not b:
                        raise EOFError(at)
                    pos+=len(b)
                assert pos==at
                blob=stream.read(size)
                assert len(blob)==size
                pos+=len(blob)
            ds=file[key]
            result[key][where]=np.frombuffer(blob,ds.dtype).reshape(ds.chunks)[index]
    return result


def raw_training(task,excluded):
    rng=np.random.default_rng(851047)
    path=next((ROOT.parent/"LeWM-Datasets"/task).glob("*.zst*"))
    fields=[FIELD[task]]+(["qvel"] if task in ("reacher","cube") else [])
    with pa.CompressedInputStream(pa.OSFile(str(path),"rb"),"zstd") as stream:
        header=stream.read(32<<20)
    offset=header.index(bytes.fromhex("894844460d0a1a0a"))
    with h5py.File(Prefix(header[offset:])) as f:
        n=8192 if task=="pusht" else 640
        sample=np.arange(n)
        tabs=fetch(path,header,offset,f,{key:sample for key in ("ep_offset","ep_len")})
        groups=sample//101 if task=="pusht" else sample
        good=(tabs["ep_len"]>=26)&~np.isin(groups,list(excluded))
        choices=np.array([g for g in np.unique(groups[good]) if np.sum((groups==g)&good)>=(8 if task=="pusht" else 1)])
        selected=rng.choice(choices,20 if task=="pusht" else 160,replace=False)
        episodes=np.concatenate([rng.choice(sample[(groups==g)&good],8 if task=="pusht" else 1,replace=False) for g in selected])
        starts,lengths=tabs["ep_offset"][episodes],tabs["ep_len"][episodes]
        idx=np.concatenate([np.arange(s,s+n) for s,n in zip(starts,lengths)])
        arrays=fetch(path,header,offset,f,{key:idx for key in (*fields,"action")})
    state=np.concatenate([arrays[k] for k in fields],axis=1)
    cuts=np.cumsum(lengths)[:-1]
    return list(zip(np.split(state,cuts),np.split(arrays["action"],cuts))),episodes,groups[episodes]


class Dynamics:
    def __init__(self, trajectories,task):
        xs,us,ds=[],[],[]
        for x,u in trajectories:
            delta=x[1:].astype(float)-x[:-1]
            if task=="pusht":
                delta[:,4]=np.arctan2(np.sin(delta[:,4]),np.cos(delta[:,4]))
            finite=np.isfinite(delta).all(1)&np.isfinite(x[:-1]).all(1)&np.isfinite(u[:-1]).all(1)
            xs.extend(x[:-1][finite])
            us.extend(u[:-1][finite])
            ds.extend(delta[finite])
        x,u,delta=[torch.tensor(np.array(v),dtype=torch.float32) for v in (xs,us,ds)]
        self.xm,self.um=x.mean(0),u.mean(0)
        self.xs,self.us=x.std(0).clamp_min(1e-4),u.std(0).clamp_min(1e-4)
        self.dm,self.ds=delta.mean(0),delta.std(0).clamp_min(1e-5)
        train=torch.cat([(x-self.xm)/self.xs,(u-self.um)/self.us],dim=1)
        target=(delta-self.dm)/self.ds
        torch.manual_seed(315307)
        self.net=nn.Sequential(nn.Linear(train.shape[1],128),nn.SiLU(),nn.Linear(128,128),nn.SiLU(),nn.Linear(128,x.shape[1]))
        optimizer=torch.optim.AdamW(self.net.parameters(),lr=.001)
        for _ in range(1600):
            idx=torch.randint(len(x),(256,))
            loss=(self.net(train[idx])-target[idx]).square().mean()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        self.net.eval()
        self.n=len(train)

    @torch.inference_mode()
    def simulate(self,start,actions):
        x=torch.as_tensor(np.array(start),dtype=torch.float32)
        u=(torch.as_tensor(actions,dtype=torch.float32)-self.um)/self.us
        for a in u.unbind(1):
            delta=self.net(torch.cat([(x-self.xm)/self.xs,a],dim=1))*self.ds+self.dm
            x=x+delta
        result=x.numpy()
        assert np.isfinite(result).all()
        return result


def position(task,state):
    width={"cube":21,"reacher":2,"pusht":7,"tworooms":2}[task]
    return native(task,state[:,:width])


def auc(y,s):
    d=s[y==1,None]-s[None,y==0]
    return float(np.mean((d>0)+.5*(d==0))) if d.size else None


def teach(task, audit=False):
    torch.set_num_threads(1)
    pairs,views=features(task,(*BATCHES,*WAITS))
    forbidden={r["group"] for r in pairs}
    traj,ep,g=raw_training(task,forbidden)
    assert len(ep)==160 and set(g[:128]).isdisjoint(g[128:]) and set(g).isdisjoint(forbidden)
    dynamics=Dynamics(traj[:128],task)
    if audit:
        audit_search(task,pairs,dynamics,ep)
        return
    rng=np.random.default_rng(354911)
    starts,controls,ends=[],[],[]
    for x,a in traj[128:]:
        j=rng.integers(len(x)-25)
        starts.append(x[j]); controls.append(a[j:j+25]); ends.append(x[j+25])
    starts,controls,ends=map(np.array,(starts,controls,ends))
    goal=position(task,ends)
    hold_error=error_units(task,position(task,dynamics.simulate(starts,controls)),goal,local=True)
    stationary=error_units(task,position(task,starts),goal,local=True)
    model=None
    xparts,targets,natural=[],[],[]
    exclude=forbidden|set(g)
    for c in COHORTS:
        path=ROOT/c/task
        with np.load(path/"observations.npz") as d:
            ids=d["eps"]
            ix=np.flatnonzero(~np.isin(ids//101 if task=="pusht" else ids,list(exclude)))
            if not len(ix):
                continue
            initial=d[FIELD[task]][2*ix]
            goal=native(task,d[FIELD[task]][2*ix+1])
            if task in ("cube","reacher"):
                initial=np.concatenate([initial,d["qvel"][2*ix]],axis=1)
            original=d["actions"][ix]
            optimized=np.load(path/"cem-actions.npy",mmap_mode="r")[ix]
            h=torch.from_numpy(d["start"][ix]).reshape(len(ix),1,-1)
            gl=torch.from_numpy(d["goal"][ix]).reshape(len(ix),1,-1)
            with np.load(ROOT/"prospective"/task/"observations.npz") as ref:
                u=torch.tensor((original-ref["mean"])/ref["sd"],dtype=torch.float32).reshape(len(ix),5,-1)
            if model is None:
                model=model_for(task,original.shape[-1])
            latent=trajectory(model,h,u)-gl
            xparts.append([a.reshape(len(ix),-1).numpy() for a in (h,gl,latent)])
            s0=position(task,dynamics.simulate(initial,original))
            s1=position(task,dynamics.simulate(initial,optimized))
            shift=np.log1p(error_units(task,s1,s0,local=True))
            absolute=np.log1p(error_units(task,s1,goal,local=True))
            labels=(load(path/"factual-support-progress.json") if c=="factual-support" else load(path/"cem-physics.json"))
            y=np.array([labels[i]["failed"] if c=="factual-support" else not labels[i]["chosen_success"] for i in ix],int)
            targets.append(np.column_stack([shift,absolute,y]))
            natural.extend(dict(episode=int(ids[i]),batch=c,shift=float(a),absolute=float(b),failed=int(v))
                           for i,a,b,v in zip(ix,shift,absolute,y,strict=True))
    bank=[np.concatenate(v) for v in zip(*xparts)]
    y=np.concatenate(targets)
    assert len(set(r["episode"] for r in natural))==len(natural)
    test=[v.reshape(len(pairs)*2,-1) for v in views[:3]]
    # Independent regression columns. Real physical y only affects its own comparator.
    pred=predict(bank,y,test).reshape(len(pairs),2,3)
    np.testing.assert_allclose(predict(bank,y[:,:2],test),pred.reshape(-1,3)[:,:2],rtol=1e-7,atol=1e-7)
    for r,s in zip(pairs,pred):
        r.update({key:float(b-a) for key,(a,b) in zip(("shift","absolute","physical"),s.T)})
    validation=dict(train_steps=dynamics.n,train_episodes=ep[:128].tolist(),test_episodes=ep[128:].tolist(),
                    held_error=hold_error.tolist(),stationary=stationary.tolist(),
                    shift_auc=auc(y[:,2],y[:,0]),absolute_auc=auc(y[:,2],y[:,1]))
    (OUT/f"teacher-{task}.json").write_text(json.dumps(dict(validation=validation,natural=natural,rows=pairs),allow_nan=False))
    print(task,len(y),dynamics.n,np.median(hold_error),np.median(stationary),validation["shift_auc"],flush=True)


def audit_search(task,pairs,dynamics,episodes):
    """Given the archived search actions, can the log-trained dynamics rank the two outcomes?"""
    from cem_direction import actual_edits,names_for
    from paired_fragility import task_inputs
    previous=load(OUT/f"teacher-{task}.json")
    assert previous["validation"]["train_episodes"]==episodes[:128].tolist()
    ref={(r["batch"],r["q"]):r for r in previous["rows"]}
    rows=[]
    for batch in (*BATCHES,*WAITS):
        source=ROOT/batch/task
        if batch in ("probability","support-holdout"):
            with np.load(source/"test.npz") as z:
                pack=dict(z)
        else:
            pack=task_inputs(source,batch)
        chosen=[r for r in pairs if r["batch"]==batch]
        ix=np.array([r["q"] for r in chosen])
        native_state=pack[FIELD[task]][2*ix]
        initial=(np.concatenate([native_state,pack["qvel"][2*ix]],axis=1)
                 if task in ("cube","reacher") else native_state)
        goal=native(task,pack[FIELD[task]][2*ix+1])
        names=("original","alternative") if batch=="support-holdout" else names_for(batch)
        arm_scores=[]
        for arm in names:
            folder=source/arm
            mapping={r["q"]:i for i,r in enumerate(load(folder/"scores.json"))}
            plans=[]
            with np.load(folder/"observations.npz") as z:
                indices=np.array([mapping[r["q"]] for r in chosen])
                np.testing.assert_equal(z["eps"][indices],[r["episode"] for r in chosen])
                nominal=z["actions"][indices]
                for q,j,a in zip(ix,indices,nominal):
                    if batch=="support-holdout":
                        v=np.stack([np.load(folder/f"seed-{seed}-actions.npy",mmap_mode="r")[j] for seed in (651701,976481)])
                    else:
                        v=a+actual_edits(source,batch,arm,q,j,a,np.ones(a.shape[-1]))
                    plans.append(v)
            plans=np.array(plans)
            n,s=plans.shape[:2]
            endpoint=position(task,dynamics.simulate(initial,nominal))
            edited=position(task,dynamics.simulate(np.repeat(initial,s,axis=0),plans.reshape(n*s,*plans.shape[2:])))
            movement=error_units(task,edited,np.repeat(endpoint,s,axis=0),local=True).reshape(n,s)
            absolute=error_units(task,edited,np.repeat(goal,s,axis=0),local=True).reshape(n,s)
            arm_scores.append(np.stack([movement,absolute],axis=-1))
        difference=arm_scores[1]-arm_scores[0]
        for i,r in enumerate(chosen):
            y=np.asarray(r["fail"])
            assert y.shape==(difference.shape[1],2)
            delta=(y[:,1]-y[:,0])/2
            row=ref[batch,r["q"]]
            before=np.sign(row["shift"])*delta
            rows.append(dict(task=task,batch=batch,q=r["q"],episode=r["episode"],group=r["group"],
                        post_gain=(np.sign(difference[i])*delta[:,None]).mean(0).tolist(),
                        before_gain=float(before.mean()),score_diff=difference[i].tolist()))
    (OUT/f"teacher-audit-{task}.json").write_text(json.dumps(rows,allow_nan=False))
    print(task,len(rows),"post-search audit",flush=True)


if __name__=="__main__":
    if sys.argv[1]=="report":
        master=[r for t in TASKS for r in load(OUT/f"teacher-{t}.json")["rows"]]
        result={k:summarize(v,("shift","absolute","physical"),[("shift","fixed_A"),("shift","physical")])
                for k,v in subsets(master)}
        (OUT/"teacher-results.json").write_text(json.dumps(result,indent=2,allow_nan=False))
        print(json.dumps(result["all"]))
    else:
        teach(sys.argv[1],audit="audit" in sys.argv[2:])
