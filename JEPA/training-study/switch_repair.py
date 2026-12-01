"""Smallest relative endpoint change allowing a reversal, then smallest shared change realizing it."""
import torch


def repair_loss(a,b,g,h,true,mode="repair",audit=False):
    # Each item is an actual two-action comparison at two distinct goals. A
    # positive true gap means A is closer. Zero gaps cannot witness a reversal.
    with torch.no_grad():
        valid=(true[...,0]*true[...,1]<-1e-12)
        first=true[...,0:1]>0
        left=torch.where(first,g,h).detach()
        right=torch.where(first,h,g).detach()
        margin=.5*true.abs().amin(-1,keepdim=True)
        d=(b-a).detach()
        m=((b+a)/2).detach()
        q=right-left
        origin=(right+left)/2
        dot=lambda x,y:(x*y).mean(-1,keepdim=True)
        s=dot(d,q)
        increment=(margin-s).clamp_min(0)*q/dot(q,q).clamp_min(1e-15)
        d1=d+increment
        span=(dot(d1,q)-margin).clamp_min(0)
        offset=2*dot(d1,m-origin)
        target=offset.clamp(min=-span,max=span)
        common=(target-offset)*d1/(2*dot(d1,d1).clamp_min(1e-15))
        if audit and valid.any():
            final_offset=2*dot(d1,m+common-origin)
            final=dot(d1,q)-final_offset.abs()
            assert (final-margin)[valid].min()>-1e-5
            active=valid & ((dot(d,q)-2*dot(d,m-origin).abs())[:,:,0]>=margin[:,:,0]+1e-6)
            assert not active.any() or (increment.abs()+common.abs())[active].max()<1e-5
        da,db=common-increment/2,common+increment/2
        if mode=="mirror":
            da,db=db,da
        if mode=="direction":
            da,db=-increment/2,increment/2
        if mode=="shift":
            b0=2*dot(d,m-origin)
            span0=(s-margin).clamp_min(0)
            da=db=(b0.clamp(min=-span0,max=span0)-b0)*d/(2*dot(d,d).clamp_min(1e-15))
        if mode=="matched_hinge":
            # Ascend the weaker signed margin, at exactly the proposed pair's
            # per-example displacement budget before the shared parameter update.
            bias=2*dot(d,m-origin)
            weak_left=bias<=0
            query=torch.where(weak_left,left,right)
            sign=torch.where(weak_left,1.,-1.)
            va,vb=sign*(query-a.detach()),sign*(b.detach()-query)
            scale=((dot(da,da)+dot(db,db))/(dot(va,va)+dot(vb,vb)).clamp_min(1e-15)).sqrt()
            da,db=scale*va,scale*vb
    # Fixed targets for this SGD step. Work only on the factual, witnessed triplets.
    err=(a-(a.detach()+da)).square().mean(-1)+(b-(b.detach()+db)).square().mean(-1)
    return (err*valid).sum()/(2*valid.sum().clamp_min(1))
