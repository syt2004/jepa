"""Run the published Reacher wrapper. Render all candidate endpoints and keep query seeds."""
from pathlib import Path
import sys
import types
import zipfile
import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
if (HERE / "legacy").exists():
    sys.path.insert(0,str(HERE / "legacy"))
for deps in ("simdeps", "wrapperdeps"):
    sys.path.append(str(HERE / deps))
sys.path.append(str(Path(sys.base_prefix)/"Lib"/"site-packages"))

# Load only the released environment modules. The top-level initializer also imports
# unrelated training, distributed-planning and environment packages.
def wrapper():
    import mujoco
    if mujoco.__version__ != "3.3.7":
        raise RuntimeError("The archive camera comparison selected MuJoCo 3.3.7.")
    base = HERE / "swm"
    if not base.exists():
        with zipfile.ZipFile(next(HERE.glob("stable_worldmodel-*.whl"))) as wheel:
            wheel.extractall(base)
    for name in ("stable_worldmodel", "stable_worldmodel.envs", "stable_worldmodel.envs.dmcontrol"):
        pkg = types.ModuleType(name)
        pkg.__path__ = [str(base.joinpath(*name.split(".")))]
        sys.modules[name] = pkg
    from stable_worldmodel.envs.dmcontrol.reacher import ReacherDMControlWrapper
    return ReacherDMControlWrapper(task="qpos_match", seed=911)


def simulate():
    env = wrapper()
    data = np.load(HERE.parent / "native" / "reacher_prefix.npz")
    root = np.random.default_rng(263010)
    episodes = root.permutation(256)[:32]
    disjoint = ~np.isin(data["ep_idx"], episodes) & (data["step_idx"] > 0)
    ids = np.flatnonzero(disjoint)
    records = []
    for qi, ep in enumerate(episodes):
        rng = np.random.default_rng(381052 + qi)
        step = int(rng.integers(176))
        offset = int(data["ep_offset"][ep]) + step
        pose = data["qpos"][offset]
        nominal = data["qvel"][offset]
        delta = data["qpos"][ids] - pose
        delta = np.arctan2(np.sin(delta), np.cos(delta))
        distance = np.linalg.norm(delta, axis=1)
        neighbors = np.argsort(distance, kind="stable")
        _, first = np.unique(data["ep_idx"][ids[neighbors]], return_index=True)
        nearest = neighbors[np.sort(first)[:4]]
        source = ids[nearest]
        velocities = np.vstack([nominal, data["qvel"][source]])
        plans = rng.uniform(-1, 1, size=(8, 25, 2))
        reference = data["action"][offset:offset+25]
        frame_dir = HERE / "frames" / f"q{qi:02d}"
        frame_dir.mkdir(parents=True, exist_ok=True)
        def reset(velocity):
            env.reset(seed=911 + qi)
            env.set_state(pose.copy(), velocity.copy())
        def image(name):
            frame = env.render().copy()
            Image.fromarray(frame).save(frame_dir / (name + ".png"))
            return frame
        def play(plan):
            for action in plan:
                env.step(action)
            return np.r_[env.info["qpos"], env.info["qvel"]]
        reset(nominal)
        start = image("start")
        ref_state = play(reference)
        image("goal")
        state = np.zeros((8, 5, 4))
        repeat = np.zeros((8, 4))
        for k, plan in enumerate(plans):
            for b, velocity in enumerate(velocities):
                reset(velocity)
                if k == 0:
                    assert np.array_equal(start, env.render())
                state[k,b] = play(plan)
                end = image(f"k{k}_v{b}")
                if b == 0:
                    reset(nominal)
                    repeat[k] = play(plan)
                    assert np.array_equal(state[k,0], repeat[k])
                    assert np.array_equal(end, env.render())
        archive_goal = data["qpos"][offset+25]
        records.append(dict(ep=ep, step=step, source=source, donor_distance=distance[nearest], pose=pose, velocities=velocities,
                            actions=plans, reference=reference, goal_state=ref_state,
                            archive_goal=archive_goal, state=state, repeat=repeat))
        print(f"query {qi} archived goal max rad error {abs(ref_state[:2]-archive_goal).max():.8g}", flush=True)
    np.savez_compressed(HERE/"states.npz", **{k:np.stack([r[k] for r in records]) for k in records[0]})
    env.close()

if __name__ == "__main__":
    simulate()
