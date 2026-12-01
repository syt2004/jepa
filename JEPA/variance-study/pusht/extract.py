"""Stream the official archive twice, retaining only uncompressed numeric columns."""
import io
from pathlib import Path
import h5py
import numpy as np
import pyarrow as pa

D = Path(__file__).resolve().parent
src = next((D.parents[1] / 'LeWM-Datasets/pusht').glob('*.zst'))

def stream():
    return pa.CompressedInputStream(pa.OSFile(str(src), 'rb'), 'zstd')

with stream() as reader:
    prefix = reader.read(32 << 20)
size = int.from_bytes(prefix[28:36], 'little')

class Header(io.BytesIO):
    def seek(self, n, whence=0):
        return super().seek(size + n, 0) if whence == 2 else super().seek(n, whence)

ranges = []
data = {}
with Header(prefix) as header, h5py.File(header) as f:
    for name in ('action','state','ep_offset','ep_len'):
        ds = f[name]
        data[name] = np.zeros(ds.shape, ds.dtype)
        assert ds.compression is None and not ds.shuffle and not ds.fletcher32
        for i in range(0, len(ds), ds.chunks[0]):
            chunk = ds.id.get_chunk_info_by_coord((i,) + (0,) * (ds.ndim-1))
            assert chunk.byte_offset and chunk.size == np.prod(ds.chunks) * ds.dtype.itemsize
            ranges.append((chunk.byte_offset,chunk.size,name,i,ds.chunks))
with stream() as reader:
    pos = 0
    for start,n,name,i,shape in sorted(ranges):
        while pos < start:
            pos += len(reader.read(min(16 << 20, start-pos)))
        buf = reader.read(n)
        target = data[name][i:i+shape[0]]
        target[:] = np.frombuffer(buf,data[name].dtype).reshape(shape)[:len(target)]
        pos += n
np.savez(D/'expert.npz', **data)
print('extracted', [(k,v.shape) for k,v in data.items()])
