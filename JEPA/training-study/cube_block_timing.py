"""Diagnose five-control forecasts using frozen Cube weights and logged object positions."""
import argparse

import h5py
import numpy as np
import pyarrow as pa
import torch

from method_pilot import HERE, ROOT, model_for
from choice_pixels import images
from data import Prefix, read


def select_windows(begin, end):
    """Choose one moving five-action window uniformly per eligible episode using only qpos."""
    archive = next((ROOT.parent / "LeWM-Datasets/cube").glob("*.zst*"))
    with pa.CompressedInputStream(pa.OSFile(str(archive), "rb"), "zstd") as stream:
        head = stream.read(32 << 20)
        offset = head.index(b"\x89HDF\r\n\x1a\n")
        with h5py.File(Prefix(head[offset:])) as f:
            starts = f["ep_offset"][begin:end].astype(int)
            lengths = f["ep_len"][begin:end].astype(int)
            ds = f["qpos"]
            assert not ds.id.get_create_plist().get_nfilters()
            lo, hi = int(starts[0]), int(max(starts + lengths))
            xyz = np.empty((hi - lo, 3), float)
            cursor = len(head)
            requests = []
            for row in range(lo // ds.chunks[0] * ds.chunks[0], hi, ds.chunks[0]):
                meta = ds.id.get_chunk_info_by_coord((row, 0))
                requests.append((offset + meta.byte_offset, meta.size, row))
            for at, size, row in sorted(requests):
                while cursor < at:
                    chunk = stream.read(min(at - cursor, 16 << 20))
                    if not chunk:
                        raise EOFError(at)
                    cursor += len(chunk)
                part = head[at:at + size]
                tail = stream.read(size - len(part)) if len(part) < size else b""
                cursor += len(tail)
                values = np.frombuffer(part + tail, ds.dtype).reshape(ds.chunks)
                l, r = max(row, lo), min(row + len(values), hi)
                xyz[l-lo:r-lo] = values[l-row:r-row, -7:-4]
    ids, clips, paths, counts = [], [], [], []
    for episode, start, length in zip(range(begin, end), starts, lengths):
        # read() takes a 26-frame clip, although our diagnostic uses only the first 21.
        bases = np.arange(15, length - 10)
        p = xyz[start-lo:start-lo+length]
        net = np.linalg.norm(p[bases + 5] - p[bases], axis=1)
        active = bases[net >= .01]
        counts.append([episode, len(bases), len(active)])
        if len(active):
            b = int(np.random.default_rng(20261124 + episode).choice(active))
            ids.append(episode)
            clips.append(int(start + b - 15))
            paths.append(p[b-5:b+6].copy())
    return np.array(ids), np.array(clips), np.array(paths), np.array(counts)


@torch.inference_mode()
def collect(begin, end):
    ids, clips, paths, counts = select_windows(begin, end)
    print("eligible", len(ids), "/", end-begin, flush=True)
    raw, actions, _, _, episodes, idx, _ = read("cube", episode_selector=lambda _: ids,
        episode_limit=max(256, end), recorded_indices=dict(zip(ids.tolist(), clips.tolist())),
        pixel_offsets=np.arange(1, 21))
    np.testing.assert_array_equal(episodes, ids)
    np.testing.assert_array_equal(idx, clips)
    with np.load(ROOT / "prospective/cube/observations.npz") as f:
        u = torch.tensor((actions-f["mean"])/f["sd"], dtype=torch.float32)
    m = model_for("cube", u.shape[-1]).eval()
    vec = []
    for batch in torch.from_numpy(raw.reshape(-1,224,224,3)).split(16):
        vec.append(m.encode({"pixels":images(batch[:, None])})["emb"][:, 0])
    z = torch.cat(vec).reshape(len(ids), 20, -1)
    pred = []
    for t in range(16,21):
        history = z[:, [t-16, t-11, t-6]]
        controls = u[:, t-15:t].reshape(len(ids), 3, -1)
        pred.append(m.predict(history, m.action_encoder(controls))[:, -1])
    np.savez_compressed(HERE / f"cube-block-timing-{begin}-{end}.npz", ids=ids, clips=clips,
        paths=paths, counts=counts, z=z[:,9:20].numpy(), pred=torch.stack(pred,1).numpy())
    print("encoded", begin, end, flush=True)


@torch.inference_mode()
def collect_origin(begin, end):
    # Forecast the start as well, so comparing predicted displacements never
    # splices an observed latent to a sequence of predicted latents.
    with np.load(HERE / f"cube-block-timing-{begin}-{end}.npz") as f:
        ids, clips, observed = f["ids"], f["clips"], f["z"][:, 0]
    raw, a, _, _, _, _, _ = read("cube", episode_selector=lambda _: ids,
        episode_limit=max(256, end), recorded_indices=dict(zip(ids.tolist(), clips.tolist())),
        pixel_offsets=np.array([0, 5, 10]))
    with np.load(ROOT / "prospective/cube/observations.npz") as f:
        u = torch.tensor((a[:, :15]-f["mean"])/f["sd"], dtype=torch.float32).reshape(len(a),3,-1)
    m = model_for("cube", a.shape[-1]).eval()
    zs = [m.encode({"pixels":images(batch[:,None])})["emb"][:,0]
          for batch in torch.from_numpy(raw.reshape(-1,224,224,3)).split(16)]
    z = torch.cat(zs).reshape(len(ids),3,-1)
    np.testing.assert_allclose(z[:,2].numpy(), observed, atol=3e-4, rtol=5e-4)
    pred = m.predict(z,m.action_encoder(u))[:,-1]
    np.savez_compressed(HERE / f"cube-block-origin-{begin}-{end}.npz", ids=ids, pred=pred.numpy())


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("begin", type=int)
    p.add_argument("end", type=int)
    p.add_argument("--origin", action="store_true")
    args = p.parse_args()
    torch.set_num_threads(4)
    (collect_origin if args.origin else collect)(args.begin, args.end)
