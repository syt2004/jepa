"""Encode real Reacher images and forecast with the Reacher weights and official planner rollout."""
from pathlib import Path
import json
import sys
import numpy as np
import torch
from PIL import Image

HERE = Path(__file__).resolve().parent
LEWM = HERE.parents[1] / "le-wm"
sys.path.insert(0,str(LEWM))
from local_cpu import load_model

@torch.inference_mode()
def run():
    torch.set_num_threads(4)
    # This architecture constructor reads the local PushT architecture JSON.
    # The two released configs must match exactly; only Reacher weights are loaded.
    assert json.loads((HERE/"config.json").read_text()) == json.loads((LEWM/"local-pusht/config.json").read_text())
    model = load_model(HERE/"weights.pt").eval()
    frames = HERE / "frames"
    scaler = json.loads((HERE.parent/"native/reacher_scaler.json").read_text())
    mu, sd = np.array(scaler["mean"]), np.array(scaler["std"])
    def pixels(paths):
        a = torch.from_numpy(np.stack([np.asarray(Image.open(p)) for p in paths]))
        x = a.permute(0,3,1,2).float()/255
        return (x-torch.tensor([.485,.456,.406])[None,:,None,None])/torch.tensor([.229,.224,.225])[None,:,None,None]
    starts, goals, ends = [], [], []
    for qi in range(32):
        path = frames / f"q{qi:02d}"
        obs = pixels([path/"start.png", path/"goal.png"])
        goals.append(model.encode({"pixels":obs[1:,None]})["emb"][0,0].numpy())
        starts.append(obs[0])
        all_paths = [path/f"k{k}_v{b}.png" for k in range(8) for b in range(5)]
        emb = []
        for j in range(0,len(all_paths),8):
            emb.extend(model.encode({"pixels": pixels(all_paths[j:j+8])[:,None]})["emb"][:,0].numpy())
        ends.append(np.stack(emb).reshape(8,5,-1))
        print("encoded",qi,flush=True)
    states = np.load(HERE/"states.npz")
    forecasts = []
    for qi, obs in enumerate(starts):
        blocks = torch.tensor(((states["actions"][qi]-mu)/sd).reshape(1,8,5,10), dtype=torch.float32)
        # Default official WorldModelPolicy history_len=1 on initial reset.
        px = obs[None,None,None].expand(1,8,1,-1,-1,-1)
        forecasts.append(model.rollout({"pixels":px},blocks)["predicted_emb"][0,:,-1].numpy())
    e = np.stack(ends)
    physical = np.square(states["state"][...,:2]-states["goal_state"][:,None,None,:2]).sum(axis=-1)
    np.savez_compressed(HERE/"endpoints.npz",z=e[:,:,1:],native=e[:,:,0],goal=np.stack(goals),
                        pred=np.stack(forecasts),physical=physical[:,:,1:],native_physical=physical[:,:,0],
                        action_mean=mu,action_sd=sd)

if __name__ == "__main__":
    run()
