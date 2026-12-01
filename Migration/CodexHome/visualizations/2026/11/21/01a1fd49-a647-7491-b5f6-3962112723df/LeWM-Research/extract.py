"""Read only paired RGB chunks from the original compressed HDF5 archives."""
import io
import sys
from pathlib import Path

import h5py
import numpy as np
import pyarrow as pa

HERE = Path(__file__).resolve().parent
from storage import ROOT
NATIVE = ROOT / 'variance-study/native'
sys.path[:0] = [str(NATIVE), str(NATIVE/'.deps')]
import hdf5plugin
from probe import Prefix


def read(task,confirm=False):
    archive = next((ROOT/'LeWM-Datasets'/task).glob('*.zst*'))
    with archive.open('rb') as compressed, pa.CompressedInputStream(compressed, 'zstd') as stream:
        head = stream.read(32 << 20)
        base = head.index(b'\x89HDF\r\n\x1a\n')
        with h5py.File(Prefix(head[base:])) as f:
            lengths, offsets = f['ep_len'][:256], f['ep_offset'][:256]
            if task == 'pusht':
                state = np.load(ROOT/'variance-study/pusht/expert.npz')
                lengths, offsets = state['ep_len'],state['ep_offset']
                _, eligible = np.unique(state['state'][offsets,:5],axis=0,return_index=True)
                eligible = eligible[lengths[eligible]>25]
                # Use decoded original frames from 185 different initial pose groups.
                cache=np.load(NATIVE/'pusht_family_frames.npz')
                reset=cache['reset'][:,0]
                first=np.random.default_rng(61319).choice(len(reset),32,replace=False)
                ids=(np.random.default_rng(41399).choice(np.setdiff1d(np.arange(len(reset)),first),12,replace=False)
                     if confirm else first)
                indices=reset[ids,None]+np.array([0,25])
                pixels=cache['pixels'][np.searchsorted(cache['selected'],indices)]
                np.savez_compressed(HERE/task/('confirm.npz' if confirm else 'pairs.npz'),pixels=pixels,indices=indices)
                return
            rng=np.random.default_rng(61319)
            ids=rng.choice(np.flatnonzero(lengths>25),32,replace=False)
            if confirm:
                rng=np.random.default_rng(41399)
                ids=rng.choice(np.setdiff1d(np.flatnonzero(lengths>25),ids),12,replace=False)
            starts=offsets[ids]+np.array([rng.integers(lengths[e]-25) for e in ids])
            indices=starts[:,None]+np.array([0,25])
            d=f['pixels']
            by_chunk={}
            for i,idx in enumerate(indices.ravel()):
                lo=int(idx)//d.chunks[0]*d.chunks[0]
                by_chunk.setdefault(lo,[]).append((i,int(idx)-lo))
            pending=[]
            for lo,items in by_chunk.items():
                meta=d.id.get_chunk_info_by_coord((lo,0,0,0))
                pending.append((base+meta.byte_offset,meta.size,items))
            fid,_,opts,_=d.id.get_create_plist().get_filter(0)
            result=np.empty((indices.size,*d.shape[1:]),dtype=d.dtype)
            pos=len(head)
            with h5py.File(io.BytesIO(),'w') as tmp:
                images=tmp.create_dataset('pixels',d.chunks,d.dtype,chunks=d.chunks,compression=fid,compression_opts=opts)
                for at,size,items in sorted(pending):
                    while pos<at:
                        block=stream.read(min(at-pos,16<<20))
                        if not block: raise EOFError(at)
                        pos+=len(block)
                    early=head[at:min(at+size,len(head))]
                    tail=stream.read(size-len(early)) if size>len(early) else b''
                    pos+=len(tail)
                    assert len(early)+len(tail)==size
                    images.id.write_direct_chunk((0,0,0,0),early+tail)
                    for i,j in items: result[i]=images[j]
            np.savez_compressed(HERE/task/('confirm.npz' if confirm else 'pairs.npz'),pixels=result.reshape(*indices.shape,*d.shape[1:]),indices=indices,episodes=ids)
            print(task,indices.shape,pos,flush=True)

if __name__=='__main__':
    read(sys.argv[1], '--confirm' in sys.argv)
