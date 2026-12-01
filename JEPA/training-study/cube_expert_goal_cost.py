"""Offline 25-command goal-image scoring. Both actions and outcomes are factual."""
import numpy as np
import torch


@torch.inference_mode()
def measured_goal_cost(model,d):
    test=slice(320,512)
    z=torch.from_numpy(d["z"][test])
    controls=torch.from_numpy(d["controls"][test]).reshape(len(z),5,-1)
    options=model.action_encoder(controls)
    h=z[:,:1]
    future=[]
    for t in range(5):
        pred=model.predict(h[:,-3:],options[:,max(0,t-2):t+1])[:,-1:]
        h=torch.cat([h,pred],dim=1)
        future.append(pred[:,0])
    forecast=torch.stack(future,1)
    obs=z[:,5::5]
    xyz=d["xyz"][test,5::5]
    goal=obs[:,-1]
    target=xyz[:,-1]
    physical_distance=np.linalg.norm(xyz-target[:,None],axis=-1)
    eligible=physical_distance>.04
    rows=np.arange(len(z))
    distances=np.linalg.norm(target[:,None]-target[None],axis=-1)
    wrong_goal=np.where(distances>.04,distances,np.inf).argmin(1)
    assert np.all(distances[rows,wrong_goal]>.04)
    random=np.random.default_rng(704136)
    random_goal=np.array([random.choice(np.flatnonzero(r>.04)) for r in distances])
    out=dict(ids=d["ids"][test].tolist(),goal_rows=(25+d["rows"][test]).tolist(),
             wrong_goal_ids=d["ids"][test][wrong_goal].tolist(),physical_mm=(1000*physical_distance).tolist(),
             nearest_wrong_mm=(1000*distances[rows,wrong_goal]).tolist())
    for key,p in (("model",forecast),("observed",obs)):
        # Compare native criterion against its exact expression for the five actual cutoffs.
        cost=model.criterion(dict(predicted_emb=p[:,:,None,:],goal_emb=goal[:,None,None,:]))
        torch.testing.assert_close(cost,(p-goal[:,None]).square().sum(-1))
        cost=cost.numpy()
        chosen=cost.argmin(1)
        def prefer_own(indices):
            rival=(p[:,-1]-goal[indices]).square().sum(-1).numpy()
            return np.where(cost[:,-1]==rival,.5,(cost[:,-1]<rival).astype(float))
        win=np.zeros(len(z))
        for i in rows:
            if eligible[i].any():
                yes=cost[i,~eligible[i]][:,None]
                no=cost[i,eligible[i]][None,:]
                win[i]=np.mean((yes<no)+.5*(yes==no))
        out[key]=dict(chosen_tick=(5+5*chosen).tolist(),outside=eligible[rows,chosen].tolist(),
            stop_miss_mm=(1000*physical_distance[rows,chosen]).tolist(),eligible=eligible.any(1).tolist(),
            successful_over_unsuccessful=win.tolist(),near_goal_correct=prefer_own(wrong_goal).tolist(),
            random_goal_correct=prefer_own(random_goal).tolist(),cost=cost.tolist())
    return out
