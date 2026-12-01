"""Route the remaining factual error to the difference between executing AB and BA."""
import torch


def order_objective(predict, x, encoded, raw, mode):
    ab=encoded
    ba=encoded[:,[0,2,1]]
    cmds=torch.cat([ab,ba])
    h=x[:,:2].repeat(2,1,1)
    mid=predict(h,cmds[:,:2])[:,-1:]
    native=predict(torch.cat([h,mid],1),cmds)[:,-1]
    first,second=native.chunk(2,0)
    return routed_targets(first,second,x,raw,mode)


def routed_targets(first,second,x,raw,mode):
    factual=(first-x[:,3]).square().mean()
    if mode=="two":
        return factual
    with torch.no_grad():
        # Duplicated four-frame examples would leak their label through the leave-one-out estimate.
        history=x[:,1].detach().double()
        a,b=raw[:,1].detach().double(),raw[:,2].detach().double()
        hs=torch.pdist(history).square().median().clamp_min(1e-12)
        us=torch.pdist(torch.cat([a,b])).square().median().clamp_min(1e-12)
        def k(p,q,scale):
            return (-torch.cdist(p,q).square()/scale).exp()
        same=k(a,a,us)*k(b,b,us)
        swap=k(a,b,us)*k(b,a,us)
        weights=k(history,history,hs)*(same+swap)
        duplicate=(history[:,None]==history[None]).all(-1)
        weights.masked_fill_(duplicate,0)
        weights=weights/weights.sum(1,keepdim=True).clamp_min(1e-16)
        residual=x[:,3].detach()-first.detach()
        signal=residual if mode=="raw" else residual-weights.float()@residual
        if mode=="wrong":
            signal=signal.roll(1,0)
    if mode=="factual":
        value=first
    else:
        value=(first-second)/2
    # Match the auxiliary endpoint-gradient norm for factual versus paired routing.
    scale=1 if mode=="factual" else 2**.5
    return factual+scale*(value-(value.detach()+signal)).square().mean()
