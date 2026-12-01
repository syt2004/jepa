"""Optional three-step prediction loss measured with one observed middle frame."""
import torch


def early_correction(predict, z, actions, free_rollout):
    history = z[:, :2]
    corrected = [z[:, 1]]
    for step in (1, 2):
        next_z = predict(history, actions[:, :step + 1])[:, -1:]
        corrected.append(next_z[:, 0])
        history = torch.cat((history, next_z), dim=1)
    return torch.stack(corrected, dim=1) - free_rollout


def three_step_loss(model, z, actions, mode):
    if mode not in ("ordinary", "inherited", "wrong"):
        raise ValueError(f"Unknown rollout loss {mode!r}")
    if z.shape[1] != 4 or actions.shape[1] != 3:
        raise ValueError("The three-step loss requires four encoded frames and three actions")
    # Use the deployed predictor for both rollouts. The native one-step pass
    # retains its dropout and BatchNorm updates.
    predictor_mode = model.predictor.training
    projection_mode = model.pred_proj.training
    model.predictor.eval()
    model.pred_proj.eval()
    try:
        history = z[:, :1]
        for step in range(3):
            next_z = model.predict(history, actions[:, :step + 1])[:, -1:]
            history = torch.cat((history, next_z), dim=1)
        rollout = history[:, 1:]
        residual = (z[:, 1:] - rollout).float()
        # Match forward compute in both controls.
        with torch.no_grad():
            template = early_correction(model.predict, z, actions, rollout).float()
            if mode == "wrong":
                template = template.roll(1, dims=0)
            norm = template.square().sum((1, 2), keepdim=True)
            coefficient = (residual * template).sum((1, 2), keepdim=True) / norm.clamp_min(1e-16)
        if mode == "ordinary":
            return residual.square().mean()
        return (residual - coefficient * template).square().mean()
    finally:
        model.predictor.train(predictor_mode)
        model.pred_proj.train(projection_mode)
