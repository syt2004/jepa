"""Verify a common normal radius, goal-ranking equivalence and the diagnostic controls."""
import torch
from action_plane_predictor import make


@torch.no_grad()
def check():
    torch.manual_seed(1992)
    torch.set_num_threads(1)
    n,d,k=3,48,12
    h=torch.randn(n,3,d)
    ctx=h.repeat_interleave(k,0)
    for arm in ('shell','free_radius','flat'):
        m=make(10,arm).double().eval()
        # Exercise a nonzero magnitude and nonconstant angular field.
        torch.nn.init.normal_(m.pred_proj.net[-1].weight,std=.1)
        torch.nn.init.normal_(m.radius.weight,std=.1)
        for block in m.predictor.transformer.layers:
            torch.nn.init.normal_(block.adaLN_modulation[-1].weight,std=.1)
        # The upstream action module casts to float, so supply encoded actions
        # directly here and test public rollout separately in its native dtype.
        action=torch.cat((ctx[:,:2,:],torch.randn(n*k,1,d)),1).double()
        c,b,t,r,v=m.geometry(ctx.double(),action)
        c,b,t,r,v=(x[:,-1].unflatten(0,(n,k)) for x in (c,b,t,r,v))
        torch.testing.assert_close(c,c[:,:1].expand_as(c))
        torch.testing.assert_close(b,b[:,:1].expand_as(b))
        torch.testing.assert_close((b.transpose(-1,-2)@v[...,None]),torch.zeros_like(t[:,:,:4,None]),atol=1e-9,rtol=0)
        torch.testing.assert_close(v.norm(dim=-1),torch.ones_like(r[...,0]))
        projected=c+t
        p=m.predict(ctx.double(),action)[:,-1].unflatten(0,(n,k))
        torch.testing.assert_close(p,projected+r*v)
        goals=c[:,:1]+(b[:,:1]@torch.randn(n,k,4,1,dtype=b.dtype)).squeeze(-1)
        cost=lambda q:(q[:,:,None]-goals[:,None]).square().sum(-1)
        shift=cost(p)-cost(projected)
        torch.testing.assert_close(shift,r.square().expand_as(shift))
        if arm in ('shell','flat'):
            torch.testing.assert_close(shift,shift[:,:1].expand_as(shift))
        else:
            assert (shift-shift[:,:1]).abs().max()>.01
        m.float()
        frames=torch.randn(1,1,2,3,64,64).expand(1,k,-1,-1,-1,-1)
        sequence=torch.randn(1,k,5,10)
        info={'pixels':frames,'goal':frames[:,:,:1],'action':sequence[:,:,:2]}
        out=m.get_cost(info,sequence)
        assert out.shape==(1,k) and out.isfinite().all()
    print('Nonzero shell geometry, command-dependent counterexample, and public five-step get_cost passed.')


if __name__=='__main__':
    check()
