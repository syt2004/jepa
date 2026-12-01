"""Train the native early-state writer using a fixed, local continuation-action basis."""
import copy
import json
import sys

import torch

from log_displacement import views, test
from lost_partial_goal import terminal
from method_pilot import HERE
from trace_offset import assemble


@torch.no_grad()
def control_basis(model, z, raw):
    d = raw.shape[-1] // 5
    axes = torch.eye(d).repeat(1, 5) * .1
    directions = []
    for delta in axes:
        outputs = []
        for sign in (1, -1):
            actions = raw.clone()
            actions[:, -1] += sign * delta
            outputs.append(terminal(model, z[:, :3], model.action_encoder(actions)))
        directions.append((outputs[0]-outputs[1])/.2)
    u, s, _ = torch.linalg.svd(torch.stack(directions, -1), full_matrices=False)
    return u * (s > 1e-5)[:, None]


def run(task):
    m, x, raw, ids, *_ = assemble(task)
    panels, plans = views(task, ids)
    layer = m.pred_proj.net[-1]
    initial = copy.deepcopy(layer.state_dict())
    # Frozen sensitivity probes define the training intervention before any updates.
    basis = torch.cat([control_basis(m, z, a) for z, a in zip(x.split(32), raw.split(32))])
    out = {"test":{k:v[0] for k,v in panels.items()}, "seeds":{}}
    for seed in (117, 941):
        gen = torch.Generator().manual_seed(seed)
        indices = torch.randperm(len(ids), generator=gen)[:80]
        fit = torch.arange(len(x)).reshape(-1, 3)[indices].flatten()
        batches = [fit[torch.randperm(len(fit),generator=gen)[:16]] for _ in range(32)]
        row = {"train":ids[indices].tolist(), "arms":{}}
        for mode in ("two", "irreducible", "removable", "permuted", "total"):
            layer.load_state_dict(initial)
            layer.requires_grad_(True)
            opt = torch.optim.AdamW(layer.parameters(), lr=3e-5, weight_decay=.001)
            energies = []
            for b in batches:
                h = x[b]
                ac = m.action_encoder(raw[b]).detach()
                direct = m.predict(h[:,:3], ac)
                mid = m.predict(h[:,:2], ac[:,:2])[:,-1:]
                ctx = torch.cat((h[:,:2], mid), 1)
                last = terminal(m, ctx, ac)
                loss = (direct-h[:,1:]).square().mean() + (last-h[:,3]).square().mean()
                # The probe has no trainable parameters. Hold the reader fixed for its target.
                v = terminal(m, ctx, ac, True)-direct[:,-1].detach()
                u = basis[b]
                if mode == "permuted":
                    u = u.roll(1, 0)
                parallel = (u @ (u.transpose(1,2) @ v.unsqueeze(-1))).squeeze(-1)
                residual = v-parallel
                energies.append([v.detach().square().sum().item(), residual.detach().square().sum().item()])
                if mode != "two":
                    selected = {"total":v,"removable":parallel,"permuted":residual,"irreducible":residual}[mode]
                    adj = torch.autograd.grad(selected.square().mean(), mid, retain_graph=True)[0].detach()
                    ordinary = (mid.detach()-h[:,2:3])*(2/mid.numel())
                    loss = loss+(mid*adj).sum()*(ordinary.norm()/adj.norm().clamp_min(1e-12))
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(layer.parameters(),1.,error_if_nonfinite=True)
                opt.step()
            layer.requires_grad_(False)
            stats = test(m,m.predict,panels,plans)
            stats["energy"] = torch.tensor(energies,dtype=torch.float64).sum(0).tolist()
            row["arms"][mode] = stats
        layer.load_state_dict(initial)
        out["seeds"][str(seed)] = row
        (HERE/f"control-recourse-{task}.json").write_text(json.dumps(out,allow_nan=False))
        print(task,seed,flush=True)


if __name__ == "__main__":
    torch.set_num_threads(1)
    for task in sys.argv[1:]:
        run(task)
