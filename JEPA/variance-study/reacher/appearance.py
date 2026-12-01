"""Compare the camera to released RGB images at exactly the same archived poses."""
from simulate import HERE, wrapper
from PIL import Image
import numpy as np
import json

env = wrapper()
env.reset(seed=911)
data = np.load(HERE.parent / "native/reacher_prefix.npz")
samples = {}
pairs = []
for idx in [0,1,25]:
    env.set_state(data["qpos"][idx],data["qvel"][idx])
    frame = env.render()
    archive = np.array(Image.open(HERE.parent/"native"/f"reacher_frame{idx}.png"))
    diff = np.abs(frame.astype(float)-archive)
    samples[idx] = dict(mae=diff.mean(),max=float(diff.max()),rgb_equal=np.all(frame==archive,axis=-1).mean())
    pairs.append(np.concatenate([frame,archive],axis=1))
env.close()
print(json.dumps(samples,indent=2))
Image.fromarray(np.concatenate(pairs)).save(HERE/"appearance.png")
