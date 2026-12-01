"""One revealed endpoint and one unlabeled command. Score only the other commands."""
import json
import sys

import torch
import torch.nn.functional as F

from forecast_rotation import branch
from method_pilot import HERE, model_for
from prefix_news_probe import ratios
from trace_offset import test_sets


def measure(task):
    panels = test_sets(task, set())
    model = model_for(task, panels["shared"][3].shape[-1] // 5).eval().requires_grad_(False)
    result = {}
    for tag, (ids, h, pre, menu, y, _) in panels.items():
        if h.shape[1] < 3:
            continue
        mid = model.predict(h[:, :2], model.action_encoder(pre))[:, -1].detach()
        radius = 0.1 * (mid - h[:, 2]).norm(dim=1, keepdim=True)
        k = menu.shape[1]
        true_read = branch(model, h, pre, menu, h[:, 2]).detach()
        factual, propagated = [], []
        for a in range(k):
            state = mid.detach().requires_grad_()
            pred = branch(model, h, pre, menu[:, a:a+1], state)[:, 0]
            for target, dest in ((y[:, a], factual), (true_read[:, a], propagated)):
                grad, = torch.autograd.grad(pred, state, 2 * (pred - target) / pred.shape[-1],
                                            retain_graph=dest is factual)
                dest.append(grad.detach())
        g, t = torch.stack(factual, 1), torch.stack(propagated, 1)
        scores = {}
        before = branch(model, h, pre, menu, mid)
        for a in range(k):
            b = (a + k // 2) % k
            keep = [i for i in range(k) if i not in (a, b)]
            truth = y[:, keep].double()
            correction = 0.5 * (t[:, b] - t[:, a])
            directions = {"ordinary": g[:, a], "exchange": g[:, a] + correction,
                          "reverse": g[:, a] - correction, "additional": g[:, a] + 0.5 * t[:, b],
                          "same_command": g[:, a] + 0.5 * t[:, a],
                          "wrong_state": g[:, a] + 0.5 * t[:, b].roll(1, 0),
                          "observed_middle": mid - h[:, 2]}
            scores.setdefault("before", []).append((before[:, keep].double() - truth).square().mean((1, 2)))
            for name, direction in directions.items():
                state = mid - radius * F.normalize(direction, dim=1)
                end = branch(model, h, pre, menu[:, keep], state)
                scores.setdefault(name, []).append((end.double() - truth).square().mean((1, 2)))
        loss = {n: torch.stack(v).mean(0).numpy() for n, v in scores.items()}
        result[tag] = {"ids": ids, "n_commands": k, "gain_vs": {
            ref: ratios(100 * (v-loss["exchange"]), loss["before"]) for ref, v in loss.items() if ref != "exchange"},
            "additional_gain_vs": {ref: ratios(100*(v-loss["additional"]),loss["before"])
                                   for ref,v in loss.items() if ref != "additional"}}
        print(task, tag, result[tag]["gain_vs"]["ordinary"], flush=True)
    (HERE / f"middle-transport-exchange-{task}.json").write_text(json.dumps(result, allow_nan=False))


if __name__ == "__main__":
    torch.set_num_threads(2)
    for task in sys.argv[1:]:
        measure(task)
