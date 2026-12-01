"""Exact counterexample and gradient/positivity checks on the implemented training rule."""
import itertools

import torch

from interaction_residual import between_groups, contrast


def check():
    torch.set_num_threads(1)
    h,a,noise=torch.tensor(list(itertools.product((-1.,1.),repeat=3)),dtype=torch.double).T
    z=h+noise
    truth=a*z
    residual=a*h-truth
    realized=h-z
    torch.testing.assert_close((realized*a*residual).mean(),h.new_tensor(1.))
    torch.testing.assert_close((h*a*residual).mean(),h.new_tensor(0.))
    biased=.7*a*h-truth
    torch.testing.assert_close((h*a*biased).mean(),h.new_tensor(-.3))
    u=contrast(h[:,None],a[:,None])
    assert u.shape==(len(h),1)
    main=torch.stack((torch.ones_like(h),h,a),1)
    torch.testing.assert_close(main.T@u,h.new_zeros(3,1),rtol=0,atol=1e-12)
    signal=h*a
    for groups in (torch.arange(len(h)),torch.arange(len(h))//2):
        op=between_groups(u,groups)
        assert torch.equal(op,op.T) and (op[groups[:,None]==groups[None]]==0).all()
        assert torch.linalg.eigvalsh(torch.eye(len(h))+op).min()>-1e-12
        if len(groups.unique())==len(h):
            torch.testing.assert_close(signal+op@signal,(2-1/len(h))*signal)
        signs=torch.tensor(list(itertools.product((-1.,1.),repeat=len(h))),dtype=torch.double)
        torch.testing.assert_close(((signs@op)*signs).mean(),h.new_tensor(0.),atol=1e-12,rtol=0)
    print('Bayes-correct oracle mixed moment=1, past moment=0, biased past moment=-0.3; checked PSD, group exclusion and exact noise cancellation.')


if __name__=='__main__':
    check()
