"""Test line cost equivalence, boundary solutions and nearest-repair gradients."""
import numpy as np
import torch
from goal_line_quotient import nearest_equivalent,goal_loss


def check():
    torch.manual_seed(1911)
    torch.set_num_threads(1)
    dt=torch.double
    y=torch.randn(14,2,5,dtype=dt)
    p=torch.randn_like(y)*2
    y[-4:]=0
    y[-4:,0,0]=-1
    y[-4:,1,0]=1
    p[-4:]=0
    p[-4,:,0]=torch.tensor([8.,9.])
    p[-3,:,0]=torch.tensor([-9.,-8.])
    p[-2]=y[-2]
    y[-1]=0
    fitted=nearest_equivalent(p,y)
    o=y.mean(1)
    v=torch.nn.functional.normalize(y[:,1]-y[:,0],dim=-1)
    g=o[:,None]+torch.linspace(-5,5,37,dtype=dt)[None,:,None]*v[:,None]
    def gaps(x):
        c=(x[:,:,None]-g[:,None]).square().sum(-1)
        return c[:,1]-c[:,0]
    torch.testing.assert_close(gaps(fitted),gaps(y),atol=2e-8,rtol=1e-8)
    torch.testing.assert_close(nearest_equivalent(fitted,y),fitted,atol=1e-8,rtol=1e-8)
    for i in range(len(p)-1):
        axis=v[i]
        l=float((y[i,1]-y[i,0]).norm())
        longitudinal=((p[i]-o[i])*axis).sum(-1)
        normal=(p[i]-o[i]-longitudinal[:,None]*axis).norm(dim=-1).numpy()
        t=longitudinal.numpy()
        # Independent two-variable minimization enforces equal midpoint
        # radii by eliminating the common longitudinal shift analytically.
        lo=np.zeros(2)
        hi=normal+float((p[i]-y[i]).norm())+1e-9
        for _ in range(6):
            grid=np.linspace(lo,hi,201)
            one,two=grid[:,0,None],grid[None,:,1]
            s=(one**2-two**2)/(2*l)
            objective=(one-normal[0])**2+(two-normal[1])**2+(s-l/2-t[0])**2+(s+l/2-t[1])**2
            ix,j=np.unravel_index(np.argmin(objective),objective.shape)
            numerical=objective[ix,j]
            arg=np.array([grid[ix,0],grid[j,1]])
            width=(hi-lo)/100
            lo,hi=np.maximum(0.,arg-width),arg+width
        np.testing.assert_allclose((p[i]-fitted[i]).square().sum(),numerical,rtol=1e-7,atol=1e-7)
    torch.testing.assert_close(fitted[-1],y[-1])
    probe=torch.randn_like(p[:8])
    x=p[:8].clone().requires_grad_()
    def loss(x):
        return goal_loss(x[:,0],x[:,1],y[:8,0],y[:8,1],'exact')
    grad,=torch.autograd.grad(loss(x),x)
    step=1e-5
    numeric=(loss(x+step*probe)-loss(x-step*probe))/(2*step)
    torch.testing.assert_close((grad*probe).sum(),numeric,rtol=1e-5,atol=1e-6)
    print('37-goal equivalence, idempotence, two singular cases, zero chord, independent grid minima and gradient passed.')


if __name__=='__main__':
    check()
