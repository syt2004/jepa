"""Stream selected original transitions; never expand an archive to disk."""
import io
import sys
from pathlib import Path
import h5py
import numpy as np
import pyarrow as pa

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
NATIVE=ROOT/'variance-study/native'
sys.path[:0]=[str(NATIVE),str(NATIVE/'.deps')]
from probe import Prefix
import hdf5plugin

def read(task,past=False,prospective=False,episode_selector=None,episode_limit=None,anchor_frames=False,recorded_indices=None,from_reset=False,pixel_offsets=None):
    path=next((ROOT/'LeWM-Datasets'/task).glob('*.zst*'))
    with path.open('rb') as file, pa.CompressedInputStream(file,'zstd') as stream:
        head=stream.read(32<<20)
        offset=head.index(b'\x89HDF\r\n\x1a\n')
        with h5py.File(Prefix(head[offset:])) as f:
            lower={"timing":512,"placement_holdout":768,"factual":0}.get(prospective,256)
            count=len(f['ep_len']) if task=='pusht' else lower+256 if prospective else 256
            if task!='pusht' and episode_limit is not None:
                assert episode_selector is not None and not prospective
                count=min(episode_limit,len(f['ep_len']))
            try:
                starts=f['ep_offset'][:count];lengths=f['ep_len'][:count]
            except OSError:
                tables={}
                req=[]
                for key in ('ep_offset','ep_len'):
                    ds=f[key]; tables[key]=np.empty(count,ds.dtype)
                    if ds.id.get_create_plist().get_nfilters():
                        raise
                    for left in range(0,count,ds.chunks[0]):
                        meta=ds.id.get_chunk_info_by_coord((left,));req.append((offset+meta.byte_offset,meta.size,key,left))
                with pa.CompressedInputStream(pa.OSFile(str(path),'rb'),'zstd') as aux:
                    pos=0
                    for at,size,key,left in sorted(req):
                        while pos<at:
                            seg=aux.read(min(at-pos,32<<20))
                            if not seg: raise EOFError(at)
                            pos+=len(seg)
                        seg=aux.read(size);pos+=len(seg); dst=tables[key][left:left+f[key].chunks[0]]
                        dst[:]=np.frombuffer(seg,dst.dtype)[:len(dst)]
                starts=tables['ep_offset'];lengths=tables['ep_len']
            rng=np.random.default_rng(43117)
            ids=np.arange(0,len(starts),101) if task=='pusht' else np.arange(256)
            if prospective:
                with np.load(HERE/task/'observations.npz') as previous:
                    ids=np.setdiff1d(ids,previous['eps']) if task=='pusht' else np.arange(lower,len(starts))
                if prospective in ("timing","placement_holdout"):
                    with np.load(HERE/'prospective'/task/'observations.npz') as discovery:
                        ids=np.setdiff1d(ids,discovery['eps'])
                if prospective=="placement_holdout":
                    with np.load(HERE/'timing'/task/'observations.npz') as timing:
                        ids=np.setdiff1d(ids,timing['eps'])
                if prospective=="factual":
                    for old in (HERE/task, *(HERE/name/task for name in ("prospective","timing","replication"))):
                        with np.load(old/"observations.npz") as other:
                            ids=np.setdiff1d(ids,other["eps"])
                rng=np.random.default_rng({"timing":723044,"placement_holdout":880713,"factual":512709}.get(prospective,170341))
            n_query=16 if prospective=="placement_holdout" else 48 if prospective else 64
            if episode_selector is not None:
                ids=episode_selector(lengths)
            elif prospective=="factual" and task=="pusht":
                groups=rng.permutation(ids)
                assert len(groups)==9
                selected=[]
                for j,base in enumerate(groups):
                    members=np.arange(base,min(base+101,len(starts)))
                    selected.extend(rng.choice(members[lengths[members]>=26],5+(j<3),replace=False))
                ids=rng.permutation(selected)
            else:
                ids=rng.choice(ids[lengths[ids]>=26],n_query,replace=False)
            indices=starts[ids]+np.array([rng.integers(lengths[i]-25) for i in ids])
            if from_reset:
                if past or recorded_indices is not None:
                    raise ValueError("A reset clip requires a forward window without frame overrides")
                indices=starts[ids].copy()
            if recorded_indices is not None:
                if not set(recorded_indices).issubset(set(ids.tolist())):
                    raise ValueError("A requested frame is outside the selected episodes")
                indices=np.array([recorded_indices.get(int(i),int(t)) for i,t in zip(ids,indices)],dtype=np.int64)
                if np.any(indices<starts[ids]) or np.any(indices+25>=starts[ids]+lengths[ids]):
                    raise ValueError("A requested 26-frame clip crosses its episode boundary")
            if past:
                valid=indices-starts[ids]>=10
                ids=ids[valid]; indices=indices[valid]
            points=indices[:,None]+np.array([-10,-5,0,25] if past else [0,25])
            extra={'pusht':['state'],'reacher':['qpos','qvel'],'tworooms':['proprio'],'cube':['qpos','qvel']}[task]
            times=np.arange(-10 if past else 0,25)
            fields={'pixels':points.ravel(),'action':(indices[:,None]+times).ravel(),**{k:points.ravel() for k in extra}}
            if anchor_frames or (prospective and prospective!="factual"):
                fields['pixels']=(indices[:,None]+np.arange(0,26,5)).ravel()
                if anchor_frames or prospective in ("timing","placement_holdout"):
                    for key in extra:
                        fields[key]=np.r_[fields[key],fields['pixels']]
            if task=='pusht': fields['state']=np.r_[fields['state'],starts[ids]]
            if pixel_offsets is not None:
                offsets=np.asarray(pixel_offsets)
                if offsets.ndim!=1 or not len(offsets) or offsets.dtype.kind not in "iu" or offsets.min()<0 or offsets.max()>25:
                    raise ValueError("Pixel offsets must be integer positions in the 26-frame clip")
                fields["pixels"]=(indices[:,None]+offsets).ravel()
            # Disjoint calibration frames for action units, restricted to readable archive prefix.
            donors=[e for e in range(256) if e not in ids]
            scaleids=np.concatenate([np.arange(starts[e], starts[e]+lengths[e]-1) for e in donors])
            fields['action']=np.concatenate([fields['action'],scaleids])
            arrays={};requests=[]
            for k,idx in fields.items():
                d=f[k]; arrays[k]=np.empty((len(idx),*d.shape[1:]),d.dtype)
                chunks=idx//d.chunks[0]
                for chunk in np.unique(chunks):
                    lo=int(chunk*d.chunks[0]); info=d.id.get_chunk_info_by_coord((lo,)+(0,)*(d.ndim-1))
                    requests.append((offset+info.byte_offset,info.size,k,lo,np.flatnonzero(chunks==chunk)))
            pos=len(head)
            with h5py.File(io.BytesIO(),'w') as tmp:
                d=f['pixels']; fid,_,opts,_=d.id.get_create_plist().get_filter(0)
                im=tmp.create_dataset('pixels',d.chunks,d.dtype,chunks=d.chunks,compression=fid,compression_opts=opts)
                for at,size,k,lo,where in sorted(requests,key=lambda r:r[0]):
                    while pos<at:
                        b=stream.read(min(16<<20,at-pos))
                        if not b:raise EOFError(at)
                        pos+=len(b)
                    early=head[at:min(at+size,len(head))]
                    tail=stream.read(size-len(early)) if size>len(early) else b''
                    pos+=len(tail);raw=early+tail
                    assert len(raw)==size
                    ix=fields[k][where]-lo
                    if k=='pixels':
                        im.id.write_direct_chunk((0,0,0,0),raw)
                        for j,i in zip(where,ix): arrays[k][j]=im[int(i)]
                    else:
                        d=f[k];arrays[k][where]=np.frombuffer(raw,d.dtype).reshape(d.chunks)[ix]
            n=len(indices)*len(times)
            pool=arrays['action'][n:].astype(float);pool=pool[np.isfinite(pool).all(1)]
            a=arrays['action'][:n].reshape(len(indices),len(times),-1)
            assert np.isfinite(a).all()
            return arrays['pixels'].reshape(len(indices),-1,224,224,3),a,pool.mean(0),pool.std(0),ids,indices,{k:arrays[k] for k in extra}
