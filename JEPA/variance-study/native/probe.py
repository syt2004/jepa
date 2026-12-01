import io
import sys
import struct
from pathlib import Path

import h5py
import pyarrow as pa


class Prefix(io.BytesIO):
    """Read-only prefix with full logical file length for HDF5 metadata."""
    def __init__(self, prefix):
        super().__init__(prefix)
        self.size = struct.unpack_from('<Q', prefix, 28)[0]
        self.limit = len(prefix)

    def seek(self, pos, whence=0):
        if whence == 2:
            pos, whence = self.size + pos, 0
        return super().seek(pos, whence)

    def readinto(self, target):
        if self.tell() + len(target) > self.limit:
            raise OSError(f'missing bytes at {self.tell()} for {len(target)}')
        return super().readinto(target)


def get_prefix(mb=96):
    source = next(Path('LeWM-Datasets/pusht').glob('*.zst'))
    with source.open('rb') as compressed, pa.CompressedInputStream(compressed, 'zstd') as stream:
        return Prefix(stream.read(mb * 1024**2))


if __name__ == '__main__':
    with get_prefix() as buf, h5py.File(buf) as f:
        for name in f.keys():
            try:
                d = f[name]
                print(name, d.shape, d.dtype, d.chunks, d.id.get_offset(), d.id.get_create_plist().get_nfilters())
                if d.chunks:
                    print(d.id.get_chunk_info_by_coord(tuple(0 for _ in d.shape)))
            except Exception as e:
                print(e)
