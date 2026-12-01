"""Learn residual dynamics on causal observation innovations. Pixel pilot only."""
import argparse
import json
import time

import torch

from shared_goal_pixels import prepare, score
from spatial_reference import SpatialReference, make_spatial
from protected_pixels import images, SIGReg
from method_pilot import HERE


class InnovationPredictor(SpatialReference):
    def predict(self, emb, act_emb, observed=None):
        if observed is None:
            observed = [True] * emb.size(1)
        if self.coordinate.startswith('history_'):
            history = []
            outputs = []
            for j in range(emb.size(1)):
                if j:
                    if not observed[j]:
                        update = torch.zeros_like(emb[:, j])
                    elif self.coordinate == 'history_difference':
                        update = emb[:, j] - emb[:, j-1]
                    else:
                        prior = outputs[-1]
                        if self.coordinate == 'history_stop':
                            prior = prior.detach()
                        update = emb[:, j] - prior
                    history.append(update)
                # Slot i pairs the outcome unexplained by command i with that
                # command. Keep the state on which the new command acts in full.
                tokens = torch.stack([*history, emb[:, j]], 1)
                hidden = self.predictor(tokens, act_emb[:, :j+1])[:, -1]
                outputs.append(emb[:, j] + self.pred_proj(hidden))
            return torch.stack(outputs, 1)
        tokens = [emb[:, 0]]
        outputs = []
        for j in range(emb.size(1)):
            if j:
                if self.coordinate == 'raw':
                    token = emb[:, j]
                elif not observed[j]:
                    token = torch.zeros_like(emb[:, j])
                elif self.coordinate == 'difference':
                    token = emb[:, j] - emb[:, j-1]
                else:
                    token = emb[:, j] - outputs[-1]
                tokens.append(token)
            hidden = self.predictor(torch.stack(tokens, 1), act_emb[:, :j+1])[:, -1]
            outputs.append(emb[:, j] + self.pred_proj(hidden))
        return torch.stack(outputs, 1)

    def next_state(self, emb, act_emb, observed):
        if self.coordinate.startswith('history_') and not any(observed[1:]):
            # All completed transitions in the window lack an observed outcome.
            # Their zero tokens require no evaluation of a shorter prefix.
            tokens = torch.cat((torch.zeros_like(emb[:, :-1]), emb[:, -1:]), 1)
            hidden = self.predictor(tokens, act_emb)[:, -1]
            return emb[:, -1:] + self.pred_proj(hidden)[:, None]
        return self.predict(emb, act_emb, observed)[:, -1:]

    def rollout(self, info, action_sequence, history_size=3):
        b, s, horizon = action_sequence.shape[:3]
        n = info['pixels'].size(2)
        info['action'] = action_sequence[:, :, :n]
        start = self.encode({'pixels': info['pixels'][:, 0]})['emb']
        info['emb'] = start[:, None].expand(-1, s, -1, -1)
        path = info['emb'].reshape(b*s, n, -1)
        actions = self.action_encoder(action_sequence.flatten(0, 1))
        for j in range(n-1, horizon):
            first = max(0, j+1-history_size)
            flags = [t < n for t in range(first, j+1)]
            step = self.next_state(path[:, first:], actions[:, first:j+1], flags)
            path = torch.cat((path, step), 1)
        info['predicted_emb'] = path.unflatten(0, (b, s))
        # get_cost encodes one goal sequence per start. Broadcast it across
        # candidates explicitly, including the multi-start planning case.
        if 'goal_emb' in info and info['goal_emb'].ndim == 3:
            info['goal_emb'] = info['goal_emb'][:, None]
        return info


def make(adim, coordinate):
    base = make_spatial(adim)
    model = InnovationPredictor(base.encoder, base.predictor, base.action_encoder,
                                base.projector, base.pred_proj)
    model.coordinate = coordinate
    return model


def run(task, seeds, modes, steps):
    z, u, ids, test, bank = prepare(task)
    for seed in seeds:
        gen = torch.Generator().manual_seed(seed+1301)
        batches = [(torch.randperm(len(z), generator=gen)[:16],
                    torch.randint(3, (16, 1), generator=gen)+torch.arange(4))
                   for _ in range(steps)]
        for mode in modes:
            start = time.perf_counter()
            torch.manual_seed(seed)
            model = make(u.shape[-1], mode)
            reg = SIGReg(num_proj=128)
            opt = torch.optim.AdamW(model.parameters(), lr=4e-4, weight_decay=.001)
            for j, (ix, t) in enumerate(batches):
                model.train()
                emb = model.encode({'pixels': images(z[ix[:, None], t])})['emb']
                ac = model.action_encoder(u[ix[:, None], t[:, :3]])
                teacher = model.predict(emb[:, :3], ac)
                torch.manual_seed(seed*1103+j)
                base = (teacher-emb[:, 1:]).square().mean()+.09*reg(emb.transpose(0, 1))
                model.pred_proj.eval()
                mid = model.predict(emb[:, :2], ac[:, :2])[:, -1]
                q = model.predict(torch.cat((emb[:, :2], mid[:, None]), 1), ac,
                                  [True, True, False])[:, -1]
                loss = base+(q-emb[:, 3]).square().mean()
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
                opt.step()
            elapsed = time.perf_counter()-start
            out = dict(task=task, seed=seed, steps=steps, mode=mode, seconds=elapsed,
                       train=ids.tolist(), test=test.tolist(), scores=score(model, bank, provenance=True))
            dest = HERE/f'innovation-coordinate-{task}-{steps}-{seed}-{mode}.json'
            dest.write_text(json.dumps(out, allow_nan=False), encoding='utf8')
            print(task, seed, mode, round(elapsed, 1), flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('task')
    p.add_argument('--modes', nargs='+', choices=['innovation', 'raw', 'difference',
                   'history_innovation', 'history_difference', 'history_stop'],
                   default=['innovation', 'raw', 'difference'])
    p.add_argument('--seeds', nargs='+', type=int, default=[117, 941, 2027])
    p.add_argument('--steps', type=int, default=256)
    args = p.parse_args()
    torch.set_num_threads(1)
    run(args.task, args.seeds, args.modes, args.steps)
