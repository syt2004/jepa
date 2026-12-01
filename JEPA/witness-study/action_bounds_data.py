"""Stream action chunks only into memory, tallying the exact support available on disk."""
import json
import sys

import h5py
import numpy as np
import pyarrow as pa

from data import Prefix
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def run(task):
    path = next((ROOT.parent/"LeWM-Datasets"/task).glob("*.zst*"))
    stream = pa.CompressedInputStream(pa.OSFile(str(path),"rb"),"zstd")
    head = stream.read(32<<20)
    off = head.index(bytes.fromhex("894844460d0a1a0a"))
    with h5py.File(Prefix(head[off:])) as f:
        d = f["action"]
        n,dim = d.shape
        assert d.chunks[1]==dim and d.id.get_create_plist().get_nfilters()==0
        dt = d.dtype
        chunks = []
        for start in range(0,n,d.chunks[0]):
            info = d.id.get_chunk_info_by_coord((start,0))
            chunks.append((off+info.byte_offset,info.size,min(n-start,d.chunks[0])))
    pos = len(head)
    mins,maxs = np.full(dim,np.inf),np.full(dim,-np.inf)
    sampled,nonfinite,outside,boundary = np.zeros(4,dtype=np.int64)
    reason = None
    try:
        for address,size,nrows in sorted(chunks):
            if address+size<=len(head):
                buf = head[address:address+size]
            else:
                begin = head[address:] if address<len(head) else b""
                while pos<address:
                    block = stream.read(min(16<<20,address-pos))
                    if not block:
                        raise EOFError("compressed input exhausted")
                    pos += len(block)
                tail = stream.read(size-len(begin))
                pos += len(tail)
                buf = begin+tail
                if len(buf)!=size:
                    raise EOFError("incomplete action chunk")
            x = np.frombuffer(buf,dt).reshape(-1,dim)[:nrows]
            sampled += nrows
            good = np.isfinite(x).all(1)
            nonfinite += np.count_nonzero(~good)
            x = x[good]
            if len(x):
                mins = np.minimum(mins,x.min(0))
                maxs = np.maximum(maxs,x.max(0))
                outside += np.any(abs(x)>1,axis=1).sum()
                boundary += np.any(abs(x)==1,axis=1).sum()
    except (EOFError,OSError) as exc:
        if ".part" not in path.name:
            raise
        reason = str(exc)
    finally:
        stream.close()
    out = dict(expected=n,scanned=int(sampled),dimensions=dim,invalid_rows=int(nonfinite),
               outside=int(outside),on_boundary=int(boundary),minimum=mins.tolist(),maximum=maxs.tolist(),
               stop_reason=reason)
    (ROOT/"action-bounds"/f"{task}-data.json").write_text(json.dumps(out,allow_nan=False))
    print(task,out,flush=True)


if __name__=="__main__":
    run(sys.argv[1])
