import torch
from tick_composition import ActionBlock,compose,make
from tick_supervision import commands,combine


def run():
    torch.manual_seed(15)
    torch.set_num_threads(1)
    for dim in (2,5):
        u=torch.randn(4,3,5*dim)
        z=torch.randn(4,3,48)
        pos,rev,half,other=commands(u,'odd')
        torch.testing.assert_close((half-other)*2,pos-rev)
        for mode in ('ordinary','ordered','scramble','symmetric','direct'):
            m=make(5*dim,mode).eval()
            q=m.predict(z,m.action_encoder(u))
            assert q.shape==z.shape and torch.isfinite(q).all()
            if mode=='symmetric':
                torch.testing.assert_close(m.action_encoder(rev),m.action_encoder(u))
            q.square().mean().backward()
            assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in m.action_encoder.parameters())
        maps=[(torch.randn(4,2,2),torch.randn(4,2)) for _ in range(3)]
        aa=compose(compose(*maps[:2]),maps[2])
        bb=compose(maps[0],compose(*maps[1:]))
        for x,y in zip(aa,bb):
            torch.testing.assert_close(x,y)
        x=torch.randn(4,2)
        after=x
        for a,b in maps:
            after=(a@after.unsqueeze(-1)).squeeze(-1)+b
        torch.testing.assert_close((aa[0]@x.unsqueeze(-1)).squeeze(-1)+aa[1],after)
        model=make(5*dim,'ordered').eval()
        with torch.no_grad():
            torch.nn.init.normal_(model.pred_proj.net[-1].weight,std=.08)
            for block in model.predictor.transformer.layers:
                torch.nn.init.normal_(block.adaLN_modulation[-1].weight,std=.1)
            px=torch.randn(2,1,1,3,64,64).expand(-1,4,-1,-1,-1,-1)
            goal=torch.randn_like(px[:,:1]).expand_as(px)
            seq=torch.randn(2,4,5,5*dim)
            # Official CEM and Adam configurations pass one environment per cost call.
            plan_cost=torch.cat([model.get_cost({'pixels':frame,'goal':g,'action':u[:,:,:1]},u)
                                 for frame,g,u in zip(px.split(1),goal.split(1),seq.split(1))])
            state=model.encode({'pixels':px[:,0]})['emb'].repeat_interleave(4,0)
            for step in range(5):
                start=max(0,step-2)
                acts=model.action_encoder(seq.flatten(0,1)[:,start:step+1])
                state=torch.cat((state,model.predict(state[:,-3:],acts)[:,-1:]),1)
            goal_z=model.encode({'pixels':goal[:,0]})['emb'][:,0]
            manual=(state[:,-1].reshape(2,4,-1)-goal_z[:,None]).square().sum(-1)
            torch.testing.assert_close(plan_cost,manual)
    basis=torch.randn(6,14)
    def f(t):
        return sum(t**i*v for i,v in enumerate(basis))
    virtual=combine(f(1),f(-1),f(.5),f(-.5),'odd')
    torch.testing.assert_close(f(1)-virtual,.75*basis[3]+.9375*basis[5],atol=1e-6,rtol=1e-5)
    print('Polynomial identity, affine associativity, reversal, gradients and public five-step planning costs passed.')


if __name__=='__main__':
    run()
