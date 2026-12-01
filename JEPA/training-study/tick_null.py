"""Can two bounded five-tick controls that the deployed action encoder equates move the cube differently?"""
import json
import numpy as np
import torch
from action_frame_coordinates import run as simulate
from method_pilot import HERE,model_for


@torch.no_grad()
def run():
    torch.set_num_threads(1)
    meta={}
    def options(base,info,model):
        w=model.action_encoder.patch_embed.weight.double().squeeze(-1).numpy()
        nt,d=base.shape[1:]
        mean_operator=np.tile(np.eye(d),(1,nt))/np.sqrt(nt)
        center=np.eye(nt*d)-mean_operator.T@mean_operator
        _,s,v=np.linalg.svd(w@center,full_matrices=False)
        active=v[s>1e-10]
        row=active.T@active
        null=center-row
        mean,sd=info['mean'],info['sd']
        # A convex interior base allows both signs in every actuator channel.
        origin=.8*base.mean(1)+.2*np.clip(mean,-.9,.9)
        raw=((base-base.mean(1,keepdims=True))/sd).reshape(len(base),-1)
        ans=[]
        for x,offset in zip(raw,origin):
            dirs=[]
            for mat in (null,row):
                direction=(mat@x).reshape(nt,d)
                dirs.append(direction/max(1e-12,np.linalg.norm(direction)))
            physical=np.stack(dirs)*sd
            room=1-np.abs(offset)
            step=min(np.linalg.norm(x)*.5,float(np.min(room[None,None]/np.maximum(abs(physical),1e-12)))*.95)
            assert step>0
            ans.append(np.stack([offset+t*step*dr for dr in physical for t in (-1,1)]))
        ans=np.array(ans,dtype=base.dtype)
        np.testing.assert_allclose(ans.mean(2),np.broadcast_to(origin[:,None],ans.shape[:2]+(d,)),atol=1e-6)
        assert abs(ans).max()<=1+1e-6
        meta.update(rank=int(np.linalg.matrix_rank(w)),zero_mean_null_rank=int(np.linalg.matrix_rank(null,tol=1e-8)))
        return ans
    ids,donors,h,pre,u,y,_,dist=simulate('cube',repeat=True,plane_experiment=True,order_experiment=True,donor_offset=18,action_transform=options)
    m=model_for('cube',5).eval().requires_grad_(False)
    n,k=y.shape[:2]
    mid=m.predict(h,m.action_encoder(pre))[:,-1:]
    ctx=torch.cat((h,mid),1).repeat_interleave(k,0)
    raw=torch.cat((pre.repeat_interleave(k,0),u.repeat(n,1)[:,None]),1)
    ac=m.action_encoder(raw)
    p=m.predict(ctx,ac)[:,-1].reshape(n,6,4,-1).double()
    y=y.reshape_as(p).double()
    a=ac[:,-1].reshape(n,6,4,-1)
    out=dict(meta,ids=ids,donors=[int(x) for x in donors])
    for name,i in [('null',0),('row',2)]:
        ii=np.arange(6)*4+i
        out[name]={'movement':dist[:,ii,ii+1].tolist(),
                   'max_encoded_difference':float((a[:,:,i]-a[:,:,i+1]).abs().max()),
                   'max_forecast_difference':float((p[:,:,i]-p[:,:,i+1]).abs().max()),
                   'latent_energy':(y[:,:,i]-y[:,:,i+1]).square().sum(-1).tolist(),
                   'forecast_energy':(p[:,:,i]-p[:,:,i+1]).square().sum(-1).tolist()}
    np.savez_compressed(HERE/'tick-null-cube-bank.npz',ids=np.asarray(ids),h=h.numpy(),pre=pre.numpy(),
                        u=u.numpy(),y=y.float().numpy(),dist=dist)
    (HERE/'tick-null-cube.json').write_text(json.dumps(out,allow_nan=False))


if __name__=='__main__':
    run()
