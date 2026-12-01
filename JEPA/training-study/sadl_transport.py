"""Apply the fixed rank-eight test to the authors' shared LeWM+SADL checkpoints.

Required temporary downloads: DavidSunok/SADL three four_task weights, official
hash list and four action_stats files; zju3dv/SADL src/model/shared_model.py.
"""
import hashlib
import importlib.machinery
import importlib.util
import json
import sys
import numpy as np
import torch
from innovation_audit import HERE
from fresh_panel import read
from transport_audit import measure
from innovation_horizon import FIELD,transform
from prospective import model_for
from module import Embedder


def source():
    path=HERE/"sadl_shared_source.tmp"
    assert hashlib.sha256(path.read_bytes()).hexdigest()=="ad77c7ffff0a6c0181cd2c6b29c2bbc60d7a814643a0e76026c60c323045f179"
    loader=importlib.machinery.SourceFileLoader("sadl_shared",str(path))
    spec=importlib.util.spec_from_loader(loader.name,loader)
    module=importlib.util.module_from_spec(spec)
    loader.exec_module(module)
    return module


def load(seed,official):
    path=HERE/f"sadl-{seed}.tmp"
    alternate=HERE/f"sadl-{seed}.verified"
    if alternate.exists():
        path=alternate
    hashes=(HERE/"sadl-hashes.txt").read_text().splitlines()
    expected=next(row.split()[0] for row in hashes if row.endswith(f"./lewm/four_task/seed{seed}/reacher/weights_epoch_1.pt"))
    assert hashlib.sha256(path.read_bytes()).hexdigest()==expected
    state=torch.load(path,weights_only=True,map_location="cpu")
    # The producer uses Transformers 5 names, the installed ViT uses the
    # corresponding Transformers 4 modules. Every prediction tensor must load.
    renames=(("encoder.layers.","encoder.encoder.layer."),(".attention.q_proj.",".attention.attention.query."),
             (".attention.k_proj.",".attention.attention.key."),(".attention.v_proj.",".attention.attention.value."),
             (".attention.o_proj.",".attention.output.dense."),(".mlp.fc1.",".intermediate.dense."),
             (".mlp.fc2.",".output.dense."))
    mapped={}
    for key,val in state.items():
        if key.startswith("intent_actor."):
            continue
        if key.startswith("encoder."):
            for old,new in renames:
                key=key.replace(old,new)
        mapped[key]=val
    m=model_for("reacher",2)
    m.shared_core=official.SharedCore(192,2,4,False)
    m.predictor=official.SharedPredictor(192,m.shared_core)
    m.action_encoder=official.PaddedActionEncoder(Embedder(input_dim=25,smoothed_dim=25,emb_dim=192),25)
    m.load_state_dict(mapped,strict=True)
    return m.eval().requires_grad_(False)


def images(task,stage=False):
    with np.load(HERE/f"fresh-{task}.npz") as hold:
        eps,idx,u=[hold[k] for k in ("eps","idx","actions")]
    cache=HERE/f"sadl-pixels-{task}.npy"
    if cache.exists():
        return np.load(cache,mmap_mode="c"),u,eps
    x,actions,_,_,ep,idx2,_=read(task,episode_selector=lambda lengths:eps,
                                  episode_limit=384,anchor_frames=True)
    np.testing.assert_array_equal(ep,eps)
    np.testing.assert_array_equal(idx2,idx)
    np.testing.assert_array_equal(actions,u)
    if stage:
        np.save(cache,x)
    return x,u,eps


def crossfit_readout(z,y):
    x=z.double().numpy()
    n,t,d=x.shape
    k=y.shape[-1]
    ws,bs,scales=np.empty((n,d,k)),np.empty((n,k)),np.empty((n,k))
    residuals,baseline=[],[]
    for test in np.array_split(np.random.default_rng(11879).permutation(n),4):
        train=np.setdiff1d(np.arange(n),test)
        xx,yy=x[train].reshape(-1,d),y[train].reshape(-1,k)
        scale=np.maximum(yy.std(0),1e-6)
        yy=yy/scale
        xm,ym=xx.mean(0),yy.mean(0)
        gram=(xx-xm).T@(xx-xm)
        w=np.linalg.solve(gram+.05*np.trace(gram)*np.eye(d)/d,(xx-xm).T@(yy-ym))
        b=ym-xm@w
        ws[test],bs[test],scales[test]=w,b,scale
        residuals.extend(((x[test]@w+b-y[test]/scale)**2).mean((1,2)))
        baseline.extend(((ym-y[test]/scale)**2).mean((1,2)))
    return *map(torch.from_numpy,(ws,bs,scales)),float(1-np.sum(residuals)/np.sum(baseline))


def run(task,models):
    x,u,eps=images(task)
    stats=json.loads((HERE/f"sadl-scale-{'tworoom' if task=='tworooms' else task}.json").read_bytes())
    u=torch.tensor((u-stats["mean"])/stats["std"],dtype=torch.float32).reshape(len(u),5,-1)
    probes=torch.randn(24,192,generator=torch.Generator().manual_seed(711903))
    weights=np.vstack([np.ones(len(eps)),np.random.default_rng(991731).multinomial(len(eps),np.full(len(eps),1/len(eps)),8000)])
    with np.load(HERE/f"fresh-{task}.npz") as p:
        n=len(eps)
        physical=transform(task,p[FIELD[task]][2*n:8*n].reshape(n,6,-1)).astype(float)
    destination=HERE/f"sadl-transport-{task}.json"
    out={}
    if destination.exists():
        previous=json.loads(destination.read_bytes())
        assert previous["episodes"]==eps.tolist()
        out=previous["seeds"]
    for seed,m in models.items():
        codes=[]
        with torch.no_grad():
            for batch in np.array_split(x,12):
                frames=torch.from_numpy(batch).permute(0,1,4,2,3).float()/255
                frames=(frames-torch.tensor([.485,.456,.406])[None,None,:,None,None])/torch.tensor([.229,.224,.225])[None,None,:,None,None]
                codes.append(m.encode({"pixels":frames})["emb"])
        z=torch.cat(codes)
        w,b,scale,r2=crossfit_readout(z,physical)
        rows=measure(m,z,u,physical,probes,w,b,scale)
        def total(k):return weights@np.array(rows[k])
        def ci(x):return [float(x[0]),*np.quantile(x[1:],[.025,.975]).tolist()]
        sv=torch.linalg.svdvals(z.flatten(0,1).double()-z.flatten(0,1).double().mean(0))
        prob=sv/sv.sum()
        out[str(seed)]=dict(rows=rows,equal_mse=ci(1-total("eq_read")/total("eq_other")),
                       equal_length=ci(1-total("read_removed")/total("other_removed")),
                       physical_equal_mse=ci(1-total("phys_eq_read")/total("phys_eq_other")),readout_r2=r2,
                       projected_effective_rank=float(torch.exp(-(prob*prob.log()).sum())))
        print(task,seed,out[str(seed)]["equal_mse"],flush=True)
    destination.write_text(json.dumps(dict(episodes=eps.tolist(),seeds=out)))


if __name__=="__main__":
    torch.set_num_threads(3)
    official=source()
    seeds=(3072,3073,3074)
    if sys.argv[1:2]==["prepare"]:
        for task in sys.argv[2:]:
            images(task,stage=True)
            print(task,"raw source verified",flush=True)
    elif sys.argv[1:]==["check"]:
        load(3072,official)
        print("strict prediction-path load verified")
    else:
        import argparse
        parser=argparse.ArgumentParser()
        parser.add_argument("tasks",nargs="+")
        parser.add_argument("--seeds",type=int,nargs="+",default=seeds)
        args=parser.parse_args()
        seeds=args.seeds
        models={s:load(s,official) for s in seeds}
        for task in args.tasks:
            run(task,models)
