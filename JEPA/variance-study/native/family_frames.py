"""Select five reset rollouts and one mid-episode context from each initial pose."""
import io
import sys
from pathlib import Path

import h5py
import numpy as np
import pyarrow as pa

from probe import Prefix
from extract import HERE


def main():
    table = np.load(HERE.parent / 'pusht/expert.npz')
    offsets, lengths = table['ep_offset'], table['ep_len']
    _, family = np.unique(table['state'][offsets, :5], axis=0, return_inverse=True)
    episodes = []
    for fid in np.unique(family):
        group = np.flatnonzero(family == fid)
        if len(group) != 101:
            raise ValueError('Expected 101 rollouts per initial physical pose')
        episodes.append(group[[0, 25, 50, 75, 100]])
    episodes = np.array(episodes)
    reset = offsets[episodes]
    mid = offsets[episodes[:,0]] + (lengths[episodes[:,0]] - 36)//2
    selected = np.unique(np.concatenate((reset.ravel(),(reset+25).ravel(),
                                        (mid[:,None] + np.array([0,5,10,15,35])).ravel())))
    src = next(Path('LeWM-Datasets/pusht').glob('*.zst'))
    with src.open('rb') as raw, pa.CompressedInputStream(raw,'zstd') as stream:
        head = stream.read(16*1024**2)
        with h5py.File(Prefix(head)) as f, h5py.File(io.BytesIO(),'w') as scratch:
            d = f['pixels']
            length = d.chunks[0]
            fid, _, opts, _ = d.id.get_create_plist().get_filter(0)
            images = scratch.create_dataset('p', d.chunks, d.dtype, chunks=d.chunks,
                                            compression=fid, compression_opts=opts)
            pixels = np.empty((len(selected),*d.shape[1:]), d.dtype)
            req = []
            for lo in np.unique(selected//length)*length:
                c = d.id.get_chunk_info_by_coord((int(lo),0,0,0))
                req.append((c.byte_offset,c.size,lo))
            pos = len(head)
            for at,size,lo in sorted(req):
                if at+size <= len(head):
                    b = head[at:at+size]
                else:
                    while pos < at:
                        block = stream.read(min(8*1024**2,at-pos))
                        if not block:
                            raise EOFError
                        pos += len(block)
                    early = head[at:] if at < len(head) else b''
                    tail = stream.read(size-len(early))
                    pos += len(tail)
                    b = early+tail
                images.id.write_direct_chunk((0,0,0,0),b)
                mask = (selected>=lo)&(selected<lo+length)
                pixels[mask] = images[selected[mask]-lo]
            np.savez_compressed(HERE/'pusht_family_frames.npz', episodes=episodes, reset=reset,
                                mid=mid, selected=selected, pixels=pixels)
            print('families, episodes, pixels, decoded stream bytes', len(reset), reset.size, len(selected), pos)


if __name__ == '__main__':
    main()
