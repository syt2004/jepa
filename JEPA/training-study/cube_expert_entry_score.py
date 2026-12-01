"""Measure time of actual goal entry using factual action prefixes, with true-image controls."""
import numpy as np
import torch
from cube_expert_train import HERE,window,prefix


def event_data():
    parts={k:[] for k in ("z","controls","xyz","goal","success","ids","rows")}
    for b in range(512,640,32):
        with np.load(HERE/f"cube-expert-entry-clips-{b}-{b+32}.npz") as f:
            for k in parts:
                parts[k].append(f[k])
    d={k:np.concatenate(v) for k,v in parts.items()}
    archives=[]
    for b in (512,576):
        with np.load(HERE/f"cube-expert-entry-history-{b}-{b+64}.npz") as f:
            archives.append(dict(f))
    ids=np.concatenate([f["ids"] for f in archives])
    hh=np.concatenate([f["z"] for f in archives])
    aa=np.concatenate([f["u"] for f in archives])
    np.testing.assert_array_equal(d["ids"],ids)
    np.testing.assert_array_equal(d["rows"],5+np.concatenate([f["rows"] for f in archives]))
    np.testing.assert_allclose(d["z"][:,0],hh[:,-1],rtol=5e-4,atol=3e-4)
    np.testing.assert_array_equal(d["controls"][:,0],aa[:,-1])
    d["history"]=torch.from_numpy(np.concatenate((hh[:,:5],d["z"]),1))
    d["plan"]=torch.from_numpy(np.concatenate((aa[:,:5],d["controls"]),1))
    return d


@torch.inference_mode()
def evaluate_event(m,clock,d,decode):
    z=d["history"];u=d["plan"];n=len(z);ii=torch.arange(n);t=torch.full((n,),15)
    truepos=d["xyz"][:,10:16];goal=d["goal"][:,10:16]
    actual=d["success"][:,10:16]
    assert not actual[:,0].any() and actual[:,-1].all()
    np.testing.assert_array_equal(np.linalg.norm(truepos-goal,axis=2)<=.04,actual)
    true_tick=actual.argmax(1)
    h,raw,_=window(z,u,ii,t)
    same=[z[:,15]]+[prefix(m,h,raw,k,clock) for k in range(1,6)]
    rolling=[]
    for k in range(6):
        h,raw,_=window(z,u,ii,t+k-5)
        rolling.append(m.predict(h,m.action_encoder(raw))[:,-1])
    torch.testing.assert_close(same[-1],rolling[-1],atol=1e-5,rtol=1e-5)
    methods={"same_start":torch.stack(same,1),"staggered_native":torch.stack(rolling,1),"true_images":z[:,15:21]}
    report={"ids":d["ids"].tolist(),"tick":true_tick.tolist(),"methods":{}}
    for name,latent in methods.items():
        decoded=decode(latent.numpy())
        pos=decoded+truepos[:,:1]-decoded[:,:1]
        # Supplying true endpoints only for this third diagnostic removes linear endpoint errors.
        chord=np.arange(6)[None,:,None]/5
        anchored=pos+chord*(truepos[:,-1:]-pos[:,-1:])
        results={}
        for setting,x in (("absolute",decoded),("known_start",pos),("known_ends",anchored)):
            decisions=np.linalg.norm(x[:,1:]-goal[:,1:],axis=-1)<=.04
            guess=np.where(decisions.any(1),1+decisions.argmax(1),6)
            results[setting]=dict(guess=guess.tolist(),wrong=int((guess!=true_tick).sum()),
                missed=int((guess==6).sum()),errors_ge2_or_missed=int(((np.abs(guess-true_tick)>=2)|(guess==6)).sum()),
                tick5_claims_success=int(decisions[:,-1].sum()))
        report["methods"][name]=results
    return report
