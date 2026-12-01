"""Train or run the official PushT model on a LeRobot v2.1 episode."""

import argparse
import json
from pathlib import Path

import av
import numpy as np
import pyarrow.parquet as pq
import torch
from torch.nn import functional as F
from transformers import ViTConfig, ViTModel

from jepa import JEPA
from module import ARPredictor, Embedder, MLP, SIGReg
from rollout_loss import three_step_loss


DATA = Path(__file__).resolve().parent / "local-pusht"


def load_model(weights):
    cfg = json.loads((DATA / "config.json").read_text())
    encoder = ViTModel(ViTConfig(hidden_size=192, intermediate_size=768,
                                 num_attention_heads=3, num_hidden_layers=12,
                                 image_size=224, patch_size=14), add_pooling_layer=False)

    def params(section):
        return {k: v for k, v in cfg[section].items() if k not in ("_target_", "norm_fn")}

    model = JEPA(encoder, ARPredictor(**params("predictor")), Embedder(**params("action_encoder")),
                 MLP(**params("projector"), norm_fn=torch.nn.BatchNorm1d),
                 MLP(**params("pred_proj"), norm_fn=torch.nn.BatchNorm1d))
    model.load_state_dict(torch.load(weights, weights_only=True, map_location="cpu"), strict=True)
    return model


def load_episode(video, table):
    with av.open(str(video)) as source:
        pixels = np.stack([f.to_ndarray(format="rgb24") for f in source.decode(video=0)])
    actions = pq.read_table(table, columns=["action"])["action"].to_pylist()
    actions = torch.tensor(actions, dtype=torch.float32)
    if actions.shape != (len(pixels), 2) or len(pixels) < 20:
        raise ValueError("Expected a synchronized PushT episode with at least 20 RGB frames and XY actions.")
    actions = (actions - actions.mean(0)) / actions.std(0).clamp_min(1e-6)
    return torch.from_numpy(pixels).permute(0, 3, 1, 2), actions


def window(pixels, actions, starts):
    # Five 2-D controls per sampled frame, as in the PushT configuration.
    frames = pixels[starts[:, None] + torch.arange(0, 20, 5)].float() / 255
    frames = F.interpolate(frames.flatten(0, 1), (224, 224), mode="bilinear",
                           align_corners=False, antialias=True)
    mean = torch.tensor([.485, .456, .406]).view(1, 3, 1, 1)
    std = torch.tensor([.229, .224, .225]).view(1, 3, 1, 1)
    controls = actions[starts[:, None] + torch.arange(20)].reshape(-1, 4, 10)
    return {"pixels": ((frames - mean) / std).reshape(-1, 4, 3, 224, 224), "action": controls}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=["train", "infer"])
    p.add_argument("--weights", type=Path, default=DATA / "weights.pt")
    p.add_argument("--video", type=Path, default=DATA / "demo.mp4")
    p.add_argument("--table", type=Path, default=DATA / "demo.parquet")
    p.add_argument("--steps", type=int, default=1)
    p.add_argument("--rollout", choices=("ordinary", "inherited", "wrong"),
                   help="Add a three-step auxiliary loss during training")
    p.add_argument("--output", type=Path)
    args = p.parse_args()
    if args.steps < 1:
        p.error("--steps must be positive")
    torch.manual_seed(3072)
    torch.set_num_threads(min(torch.get_num_threads(), 4))
    pixels, actions = load_episode(args.video, args.table)
    model = load_model(args.weights)
    if args.mode == "infer":
        model.eval()
        with torch.inference_mode():
            batch = window(pixels, actions, torch.tensor([0]))
            info = model.encode({"pixels": batch["pixels"][:, :3], "action": batch["action"][:, :3]})
            prediction = model.predict(info["emb"], info["act_emb"])[:, -1]
            if not torch.isfinite(prediction).all():
                raise RuntimeError("Non-finite prediction")
            output = args.output or DATA / "prediction.npy"
            np.save(output, prediction.numpy())
            print(f"prediction={tuple(prediction.shape)} norm={prediction.norm():.6f} output={output}")
        return

    output = args.output or DATA / "finetuned.pt"
    if output.resolve() in {args.weights.resolve(), (DATA / "weights.pt").resolve()}:
        p.error("Choose a separate output for fine-tuned weights")
    model.train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=5e-5, weight_decay=1e-3)
    sigreg = SIGReg()
    probe = model.encoder.embeddings.cls_token
    initial = probe.detach().clone()
    for step in range(args.steps):
        batch = window(pixels, actions, torch.randint(len(pixels) - 19, (2,)))
        encoded = model.encode(batch)
        emb = encoded["emb"]
        pred = model.predict(emb[:, :3], encoded["act_emb"][:, :3])
        loss = F.mse_loss(pred, emb[:, 1:]) + .09 * sigreg(emb.transpose(0, 1))
        if args.rollout:
            loss = loss + three_step_loss(model, emb, encoded["act_emb"][:, :3], args.rollout)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
        optimizer.step()
        print(f"step={step+1} loss={loss.item():.6f}", flush=True)
    change = (probe.detach() - initial).abs().max().item()
    if not change > 0:
        raise RuntimeError("Encoder parameter did not update")
    import tempfile
    with tempfile.NamedTemporaryFile(dir=output.parent, delete=False) as temp:
        tmp_path = Path(temp.name)
    try:
        torch.save(model.state_dict(), tmp_path)
        tmp_path.replace(output)
    finally:
        tmp_path.unlink(missing_ok=True)
    print(f"encoder_max_delta={change:.8f} output={output}")


if __name__ == "__main__":
    main()
