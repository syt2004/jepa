"""Check the recorded motion law on consecutive frames of the original TwoRoom archive."""
import json
import sys
from pathlib import Path

import numpy as np

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'witness-study'))
from data import Prefix,h5py,pa


def run():
    path=next((HERE.parent/'LeWM-Datasets'/'tworooms').glob('*.zst*'))
    fields=('action','pos_agent')
    with pa.CompressedInputStream(pa.OSFile(str(path),'rb'),'zstd') as stream:
        buf=stream.read(32<<20)
        offset=buf.index(bytes.fromhex('894844460d0a1a0a'))
        with h5py.File(Prefix(buf[offset:])) as f:
            starts=f['ep_offset'][:256]
            lengths=f['ep_len'][:256]
            count=int(max(starts+lengths))
            arrays={}
            jobs=[]
            for key in fields:
                d=f[key]
                assert d.id.get_create_plist().get_nfilters()==0
                arrays[key]=np.empty((count,2),d.dtype)
                for ix in range(0,count,d.chunks[0]):
                    info=d.id.get_chunk_info_by_coord((ix,0))
                    jobs.append((offset+info.byte_offset,info.size,key,ix))
            pos=len(buf)
            for at,size,key,ix in sorted(jobs):
                while pos<at:
                    part=stream.read(min(16<<20,at-pos))
                    if not part:
                        raise EOFError(at)
                    pos+=len(part)
                early=buf[at:at+size]
                rest=stream.read(size-len(early)) if len(early)<size else b''
                pos+=len(rest)
                dst=arrays[key][ix:ix+f[key].chunks[0]]
                dst[:]=np.frombuffer(early+rest,dtype=dst.dtype).reshape(-1,2)[:len(dst)]
    speed=[]
    all_err=[]
    off=[]
    for start,length in zip(starts,lengths):
        xyz=arrays['pos_agent'][start:start+length].astype(float)
        act=arrays['action'][start:start+length-1].astype(float).clip(-1,1)
        dx=np.diff(xyz,axis=0)
        elig=np.abs(act)>.1
        speed.append(float(np.median(dx[elig]/act[elig])))
        err=np.linalg.norm(dx-5*act,axis=1)
        all_err.extend(err)
        # Conservative geometric subset: both coordinates far from the center wall and borders.
        far=np.all((xyz[:-1]>25)&(xyz[:-1]<198)&(np.abs(xyz[:-1]-112)>28),axis=1)
        off.extend(err[far])
    def stats(v):
        return {'transitions':len(v),'fraction_exact_at_1e-3px':float(np.mean(np.asarray(v)<.001)),
                'median_euclidean_err_px':float(np.median(v)),'p95_euclidean_err_px':float(np.quantile(v,.95))}
    out={'episodes':len(speed),'episode_speed_q0_q50_q100':np.quantile(speed,[0,.5,1]).tolist(),
         'episode_speed_within_1e-3_of_5':int(sum(abs(v-5)<.001 for v in speed)),
         'full':stats(all_err),'interior':stats(off)}
    (HERE/'history-two-room-motion.json').write_text(json.dumps(out,allow_nan=False))
    print(out)


if __name__=='__main__':
    run()
