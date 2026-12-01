import torch
from joint_goal_cost import shared_projection,joint_loss
from goal_line_quotient import nearest_equivalent


def check():
    torch.manual_seed(227)
    torch.set_num_threads(1)
    for k in (2,4,8):
        p=torch.randn(17,k,14,dtype=torch.double)
        y=torch.randn_like(p)
        y[-1]=y[-1,:1].clone()
        y[-2,:,3:]=0
        p[-3]=y[-3]
        q=shared_projection(p,y)
        w=torch.randn(17,20,k,dtype=torch.double)
        w=w-w.mean(2,keepdim=True)+1/k
        g=w@y
        def costs(x):
            c=(x[:,:,None]-g[:,None]).square().sum(-1)
            return c-c.mean(1,keepdim=True)
        torch.testing.assert_close(costs(q),costs(y),rtol=1e-7,atol=1e-8)
        assert ((q-p).square().sum((1,2)) <= (y-p).square().sum((1,2))+1e-6).all()
        torch.testing.assert_close(shared_projection(q,y),q,atol=2e-6,rtol=1e-6)
        if k==2:
            torch.testing.assert_close(nearest_equivalent(p[:-3],y[:-3]),q[:-3],rtol=1e-6,atol=2e-7)
        x=p[:8].clone().requires_grad_()
        d=torch.randn_like(x)
        h=1e-5
        grad,=torch.autograd.grad(joint_loss(x,y[:8],'exact'),x)
        num=(joint_loss(x+h*d,y[:8],'exact')-joint_loss(x-h*d,y[:8],'exact'))/(2*h)
        torch.testing.assert_close(num,(grad*d).sum(),atol=2e-7,rtol=1e-5)
        yt=y[:8].clone().requires_grad_()
        d=torch.randn_like(yt)
        gy,=torch.autograd.grad(joint_loss(x,yt,'full'),yt)
        num=(joint_loss(x,yt+h*d,'exact')-joint_loss(x,yt-h*d,'exact'))/(2*h)
        torch.testing.assert_close(num,(gy*d).sum(),atol=2e-7,rtol=1e-5)
    print('Menu sizes 2/4/8, affine queries, closest-pair reference, gradient and idempotence passed.')


if __name__=='__main__':
    check()
