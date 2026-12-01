"""Compare the gate-weight gradients directly and test paired training dropout."""
import json

import torch

from choice_pixels import new_model
from elapsed_action import ElapsedJEPA, packed_hidden
from elapsed_action_pilot import build
from forecast_rotation import training_data
from method_pilot import HERE


def examine(task):
    step = json.loads((HERE / f"elapsed-action-step-{task}.json").read_bytes())
    _, z, u = training_data(task, set(step["held"]))
    state, raw = z[:24, :4], u[:24, :3]
    grads = {}
    for mode in ("live", "clock"):
        torch.manual_seed(547)
        m = new_model(u.shape[-1]).eval()
        m.__class__ = ElapsedJEPA
        m.configure(mode)
        q = m.predict(state[:, :3], m.action_encoder(raw))
        loss = (q - state[:, 1:]).square().mean()
        params = [layer.adaLN_modulation[-1].weight for layer in m.predictor.transformer.layers]
        grads[mode] = torch.cat([g.flatten() for g in torch.autograd.grad(loss, params)]).double()
    diff = (grads["clock"] - grads["live"]).norm() / grads["live"].norm()
    assert diff < 1e-4
    m = build(u.shape[-1], "clock", dropout=True).train()
    with torch.no_grad():
        a = m.action_encoder(raw)
        for layer in m.predictor.transformer.layers:
            layer.adaLN_modulation[-1].bias.normal_(0, .12)
        small = torch.randn(*raw.shape[:2], m.predictor.pos_embedding.shape[-1])
        real, null = packed_hidden(m.predictor, small, torch.zeros_like(a)).chunk(2, dim=1)
        err = (real-null).abs().max().item()
        assert err < 5e-6
    return dict(relative_gate_weight_difference=diff.item(), equal_branch_dropout_error=err,
                explicit_prefix_max_error=step["packed_check"])


if __name__ == "__main__":
    torch.set_num_threads(2)
    out = {t: examine(t) for t in ("reacher", "pusht", "cube", "tworooms")}
    (HERE / "elapsed-action-audit.json").write_text(json.dumps(out, indent=2))
