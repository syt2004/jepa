"""Check causal predictions, public rollout/cost interface, and the single-call open loop."""
import torch

from innovation_coordinates import make
from spatial_reference import make_spatial


@torch.no_grad()
def check():
    torch.set_num_threads(1)
    torch.manual_seed(531)
    base = make_spatial(10).eval()
    torch.nn.init.normal_(base.pred_proj.net[-1].weight, std=.1)
    rgb = torch.randn(2, 1, 3, 3, 64, 64).expand(-1, 3, -1, -1, -1, -1)
    actions = torch.randn(2, 3, 6, 10)
    for mode in ('raw','difference','innovation','history_difference','history_innovation'):
        m = make(10, mode).eval()
        m.load_state_dict(base.state_dict())
        for n in (1,2,3):
            for horizon in (n,6):
                action = actions[:, :, :horizon]
                frames = rgb[:, :, :n]
                plan = m.rollout({'pixels':frames}, action)['predicted_emb']
                if mode == 'raw':
                    ref = base.rollout({'pixels':frames}, action)['predicted_emb']
                    torch.testing.assert_close(plan, ref, atol=1e-5, rtol=1e-5)
                ac = m.action_encoder(action.flatten(0,1))
                start = m.encode({'pixels':frames[:,0]})['emb']
                path = start.repeat_interleave(action.size(1), 0)
                for j in range(n-1,horizon):
                    lo = max(0,j-2)
                    flags = [i<n for i in range(lo,j+1)]
                    expected = m.predict(path[:,lo:], ac[:,lo:j+1], flags)[:,-1:]
                    path = torch.cat((path,expected),1)
                torch.testing.assert_close(plan.flatten(0,1),path)
                goal = rgb[:, :, -1:]
                info = {'pixels':frames, 'goal':goal, 'action':action[:, :, :n]}
                costs = m.get_cost(info,action)
                goal_emb = m.encode({'pixels':goal[:,0]})['emb'][:,0]
                torch.testing.assert_close(costs,(plan[:,:,-1]-goal_emb[:,None]).square().sum(-1))
        if mode in ('innovation','history_innovation'):
            z = torch.randn(4,3,48)
            ac = m.action_encoder(torch.randn(4,3,10))
            mid = m.predict(z[:,:2], ac[:,:2])[:, -1:]
            history = torch.cat((z[:,:2],mid),1)
            normal = m.predict(history,ac, [True,True,True])
            forced = m.predict(history,ac, [True,True,False])
            torch.testing.assert_close(normal,forced, rtol=0, atol=0)
            changed = history.clone()
            changed[:, -1].add_(3.)
            torch.testing.assert_close(m.predict(changed,ac)[:,:2],normal[:,:2],rtol=0,atol=0)
    print('Passed raw parity, horizons up to 6, public cost, zero innovations, and prefix causality.')


if __name__ == '__main__':
    check()
