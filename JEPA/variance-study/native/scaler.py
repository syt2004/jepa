"""Match official evaluation StandardScaler on the archive's finite action rows."""
import argparse
import json
from pathlib import Path

import h5py
import numpy as np
import pyarrow as pa

from probe import Prefix


def main(task):
    src = next(Path('LeWM-Datasets', task).glob('*.zst'))
    with src.open('rb') as raw, pa.CompressedInputStream(raw, 'zstd') as s:
        head = s.read(16 * 1024**2)
        off = head.index(b'\x89HDF\r\n\x1a\n')
        buf = Prefix(head[off:])
        with h5py.File(buf) as f:
            d = f['action']
            n, dim = d.shape
            data = np.empty((n,dim), d.dtype)
            req = []
            for i in range(0,n,d.chunks[0]):
                ck = d.id.get_chunk_info_by_coord((i,0))
                req.append((ck.byte_offset + off, ck.size, i))
            pos = len(head)
            for at, size, i in sorted(req):
                if at + size <= len(head):
                    b = head[at:at+size]
                else:
                    while pos < at:
                        block = s.read(min(8*1024**2, at-pos))
                        if not block:
                            raise EOFError
                        pos += len(block)
                    early = head[at:] if at < len(head) else b''
                    tail = s.read(size-len(early))
                    pos += len(tail)
                    b = early + tail
                length = min(d.chunks[0],n-i)
                data[i:i+length] = np.frombuffer(b,d.dtype).reshape(-1,dim)[:length]
        data = data[np.isfinite(data).all(1)].astype('float64')
        out = dict(total=n, finite=len(data), mean=data.mean(0).tolist(), std=data.std(0).tolist())
        Path(__file__).with_name(task+'_scaler.json').write_text(json.dumps(out, indent=2))
        print(out)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('task', choices=['reacher','pusht'])
    main(p.parse_args().task)
