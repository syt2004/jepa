"""Measure transfer of single-step action gradients to other real branch menus."""
import json
import sys

import torch

from method_pilot import HERE, model_for
from protected_response import physical


def run(task):
    ids, hist, pre, options, mid, follow, target, _ = physical(task, set())
    n, k = options.shape[:2]
    model = model_for(task, options.shape[-1] // 5).eval().requires_grad_(False)
    old = model.action_encoder(pre[:, -1:]).repeat_interleave(k, 0)
    following = model.action_encoder(follow).repeat_interleave(k, 0)
    model.action_encoder.requires_grad_(True)
    params = tuple(model.action_encoder.parameters())
    groups = torch.randperm(n, generator=torch.Generator().manual_seed(1217)).chunk(6)
    gradients = []
    for group in groups:
        rows = (group[:, None] * k + torch.arange(k)).flatten()
        h = hist[group, 1:].repeat_interleave(k, 0)
        a = model.action_encoder(options[group].flatten(0, 1)[:, None])
        u = torch.cat((old[rows], a), 1)
        p = model.predict(h, u)[:, -1:]
        end = model.predict(torch.cat((h, p), 1), torch.cat((u, following[rows]), 1))[:, -1]
        err = p.reshape_as(mid[group]) - mid[group]
        avg = err.mean(1, keepdim=True)
        e2 = end.reshape_as(target[group]) - target[group]
        losses = dict(ordinary=err.square().mean(), common=avg.square().mean(),
                      center=(err - avg).square().mean(), end=e2.square().mean())
        all_grad = {key: torch.cat([v.flatten() for v in torch.autograd.grad(loss, params, retain_graph=True)])
                    for key, loss in losses.items()}
        torch.testing.assert_close(all_grad['ordinary'], all_grad['common'] + all_grad['center'],
                                   atol=2e-6, rtol=1e-4)
        gradients.append(all_grad)
    rows = []
    for index, test in enumerate(gradients):
        train = {key: torch.stack([g[key] for j, g in enumerate(gradients) if j != index]).mean(0)
                 for key in test}
        cosine = torch.nn.functional.cosine_similarity
        rows.append({measure: {arm: float(cosine(g, test[measure], dim=0)) for arm, g in train.items()
                              if arm != 'end'} for measure in ('ordinary', 'center', 'end')})
    out = dict(ids=ids, folds=[g.tolist() for g in groups], cosines=rows)
    (HERE / f'action-tangent-oracle-{task}.json').write_text(json.dumps(out, allow_nan=False))
    print(task, {m: [round(sum(row[m][a] for row in rows)/len(rows),3)
                      for a in ('ordinary','center')] for m in rows[0]}, flush=True)


if __name__ == '__main__':
    torch.set_num_threads(1)
    for name in sys.argv[1:]:
        run(name)
