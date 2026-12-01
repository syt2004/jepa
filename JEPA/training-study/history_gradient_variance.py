"""Exact prefix-conditional noise in the deployed visual projector's last affine layer."""
import json
import sys

import torch
from torch.nn.functional import interpolate,pad

from channel_reference import prepare
from method_pilot import HERE,model_for
from protected_pixels import images


@torch.no_grad()
def inputs(model,px):
    parts=[]
    for batch in px.flatten(0,1).split(24):
        v=images(batch[:,None])[:,0]
        if v.shape[-2:]!=(224,224):
            v=interpolate(v,(224,224),mode='bilinear',align_corners=False,antialias=True)
        token=model.encoder(v,interpolate_pos_encoding=True).last_hidden_state[:,0]
        parts.append(model.projector.net[:-1](token))
    return torch.cat(parts).reshape(*px.shape[:2],-1)


def moments(h,ds):
    # ds[n,j,l,t,d] contains the adjoint on each visual token. The affine weight
    # and bias gradients together are h.T @ ds; no per-example weight matrix is stored.
    gram=h@h.transpose(1,2)
    def energy(v):
        return (torch.einsum('nts,n...sd->n...td',gram,v)*v).sum((-1,-2))
    def avg_norm(d):
        return (h.transpose(1,2)@d).mean(0).square().sum()
    dbar=ds.mean(2)
    noise=energy(ds-dbar[:,:,None]).mean()
    mean_norm=avg_norm(dbar.mean(1))
    variance=energy(ds).mean()-mean_norm
    torch.testing.assert_close(variance,noise+energy(dbar).mean()-mean_norm)
    ix=torch.arange(3)
    native=ds[:,ix,ix].mean(1)
    mean_window=dbar.mean(1)
    old=energy(native).mean()-avg_norm(native)
    new=energy(mean_window).mean()-avg_norm(mean_window)
    return {'prefix_share_pct':100*float(noise/variance),'window_variance_change_pct':100*float(1-new/old),
            'window_mean_shift_over_variance_pct':100*float(avg_norm(native-mean_window)/old)}


def run(task):
    px,u,ids,_,_=prepare(task)
    m=model_for(task,u.shape[-1]//5).eval().requires_grad_(False)
    h=inputs(m,px)
    del px
    head=m.projector.net[-1]
    z=head(h).detach().requires_grad_()
    act=m.action_encoder(u)
    target_rows=[]
    total_rows=[]
    for end in (3,4,5):
        target_options=[]
        total_options=[]
        for length in (1,2,3):
            start=end-length
            p=m.predict(z[:,start:end],act[:,start:end])[:,-1]
            residual=(p-z[:,end])
            grad=torch.autograd.grad(residual.square().mean(-1).sum(),z)[0]
            d=torch.zeros_like(grad)
            d[:,end]=-2*residual.detach()/p.shape[-1]
            target_options.append(d)
            total_options.append(grad)
            if end==3 and length==3:
                # Independent direct backward through the actual projector.
                head.requires_grad_(True)
                zz=head(h[:1])
                val=m.predict(zz[:,:end],act[:1,:end])[:,-1]
                w,b=torch.autograd.grad((val-zz[:,end]).square().mean(), tuple(head.parameters()))
                expected=pad(h[0],(0,1),value=1.).T@grad[0]
                torch.testing.assert_close(torch.cat((w,b[:,None]),1).T,expected,atol=3e-6,rtol=1e-4)
                head.requires_grad_(False)
        target_rows.append(torch.stack(target_options,1))
        total_rows.append(torch.stack(total_options,1))
    hp=pad(h.double(),(0,1),value=1.)
    out={'ids':ids.tolist(),'target':moments(hp,torch.stack(target_rows,1).double()),
         'total':moments(hp,torch.stack(total_rows,1).double()),'input_width':h.shape[-1]}
    (HERE/f'history-gradient-variance-{task}.json').write_text(json.dumps(out,allow_nan=False))
    print(task,out['target'],out['total'],flush=True)


if __name__=='__main__':
    torch.set_num_threads(2)
    for name in sys.argv[1:]:
        run(name)
