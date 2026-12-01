"""Read native archives sequentially; retain only selected HDF5 chunks."""
import argparse
import io
import sys
from pathlib import Path

import h5py
import numpy as np
import pyarrow as pa

from probe import Prefix

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / '.deps'))
import hdf5plugin


def main(task, episodes):
    src = next(Path('LeWM-Datasets', task).glob('*.zst'))
    with src.open('rb') as compressed, pa.CompressedInputStream(compressed, 'zstd') as s:
        head = s.read(16 * 1024**2)
        off = head.index(b'\x89HDF\r\n\x1a\n')
        buf = Prefix(head[off:])
        with h5py.File(buf) as f:
            offsets = f['ep_offset'][:episodes]
            lengths = f['ep_len'][:episodes]
            n = int(offsets[-1] + lengths[-1])
            fields = ('qpos qvel finger_pos target_pos action ep_idx step_idx' if task == 'reacher'
                      else 'action state proprio episode_idx step_idx').split()
            arrays = {k: np.empty((n, *f[k].shape[1:]), f[k].dtype) for k in fields}
            arrays.update(ep_offset=offsets, ep_len=lengths)
            requests = []
            if task == 'pusht':
                valid = lengths >= 36
                starts = offsets[valid] + (lengths[valid] - 36) // 2
                selected = (starts[:, None] + np.arange(0, 36, 5)).ravel()
                arrays['selected'] = selected
                arrays['pixels'] = np.empty((len(selected), 224, 224, 3), np.uint8)
            else:
                selected = np.array([0, 1, 25])
                arrays['selected'] = selected
                arrays['pixels'] = np.empty((len(selected), 224, 224, 3), np.uint8)
            fields.append('pixels')
            for key in fields:
                d = f[key]
                length = d.chunks[0]
                if key == 'pixels':
                    starts = np.unique(selected // length) * length
                    imagefile = h5py.File(io.BytesIO(), 'w')
                    fid, _, opts, _ = d.id.get_create_plist().get_filter(0)
                    images = imagefile.create_dataset('pixels', d.chunks, d.dtype, chunks=d.chunks,
                                                      compression=fid, compression_opts=opts)
                else:
                    assert not d.id.get_create_plist().get_nfilters()
                    starts = range(0, n, length)
                for lo in starts:
                    info = d.id.get_chunk_info_by_coord((int(lo),) + (0,) * (d.ndim-1))
                    requests.append((off + info.byte_offset, info.size, key, int(lo)))
            position = len(head)
            for at, size, key, lo in sorted(requests):
                if at + size <= len(head):
                    raw = head[at:at+size]
                else:
                    while position < at:
                        block = s.read(min(8*1024**2, at-position))
                        if not block:
                            raise EOFError
                        position += len(block)
                    early = head[at:] if at < len(head) else b''
                    tail = s.read(size-len(early))
                    position += len(tail)
                    raw = early + tail
                d = f[key]
                if key == 'pixels':
                    images.id.write_direct_chunk((0, 0, 0, 0), raw)
                    mask = (selected >= lo) & (selected < lo + d.chunks[0])
                    arrays[key][mask] = images[selected[mask]-lo]
                else:
                    available = min(d.chunks[0], n-lo)
                    arrays[key][lo:lo+available] = np.frombuffer(raw,d.dtype).reshape(d.chunks)[:available]
            imagefile.close()
            if task == 'reacher':
                from PIL import Image
                for idx, frame in zip(selected, arrays['pixels']):
                    Image.fromarray(frame).save(HERE / f'reacher_frame{idx}.png')
            assert np.array_equal(arrays['step_idx'][offsets], np.zeros(len(offsets)))
            idkey = 'ep_idx' if task == 'reacher' else 'episode_idx'
            assert len(np.unique(arrays[idkey][offsets])) == episodes
            np.savez_compressed(HERE / f'{task}_prefix.npz', **arrays)
            print(task, episodes, n, 'decoded stream bytes', position, flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('task', choices=['pusht', 'reacher'])
    p.add_argument('episodes', type=int)
    args = p.parse_args()
    main(args.task, args.episodes)
