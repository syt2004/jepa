"""Read original Cube logs without resimulation. Count missed successes and within-block excursions."""
import argparse
import json
from pathlib import Path
import sys
import h5py
import numpy as np
import pyarrow as pa

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"witness-study"))
from data import Prefix


def load_fields(begin,end,fields):
    path = next((HERE.parent/"LeWM-Datasets/cube").glob("*.zst*"))
    with pa.CompressedInputStream(pa.OSFile(str(path),"rb"),"zstd") as stream:
        head=stream.read(32<<20)
        offset=head.index(b"\x89HDF\r\n\x1a\n")
        with h5py.File(Prefix(head[offset:])) as f:
            starts=f["ep_offset"][begin:end]
            lengths=f["ep_len"][begin:end]
            lo,hi=int(starts[0]),int(starts[-1]+lengths[-1])
            req=[]; out={}
            for key in fields:
                ds=f[key]
                assert not ds.id.get_create_plist().get_nfilters(), key
                out[key]=np.empty((hi-lo,*ds.shape[1:]),ds.dtype)
                for row in range(lo//ds.chunks[0]*ds.chunks[0],hi,ds.chunks[0]):
                    meta=ds.id.get_chunk_info_by_coord((row,)+(0,)*(ds.ndim-1))
                    req.append((offset+meta.byte_offset,meta.size,row,key))
            pos=len(head)
            for at,size,row,key in sorted(req):
                while pos<at:
                    chunk=stream.read(min(at-pos,32<<20))
                    if not chunk: raise EOFError(at)
                    pos+=len(chunk)
                raw=head[at:at+size]
                tail=stream.read(size-len(raw)) if len(raw)<size else b""
                pos+=len(tail)
                ds=f[key]
                a=np.frombuffer(raw+tail,ds.dtype).reshape(ds.chunks)
                l,r=max(row,lo),min(hi,row+len(a))
                out[key][l-lo:r-lo]=a[l-row:r-row]
    return starts,lengths,out


def run(begin,end):
    starts,lens,d=load_fields(begin,end,["success","privileged_block_0_pos","privileged_target_block_pos","qpos","action"])
    details=[]; shape=[]; target_types=[]
    for e,(start,length) in enumerate(zip(starts,lens),begin):
        s=int(start-starts[0]); sl=slice(s,s+length)
        p=d["privileged_block_0_pos"][sl]; goal=d["privileged_target_block_pos"][sl]
        np.testing.assert_allclose(p,d["qpos"][sl,-7:-4],atol=1e-6)
        hit=d["success"][sl]; physical=np.linalg.norm(p-goal,axis=1)<=.04
        b=np.arange(length-5)[:,None]; ticks=b+np.arange(6)
        xyz=p[ticks]
        linear=xyz[:,:1]+np.arange(6)[None,:,None]/5*(xyz[:,-1:]-xyz[:,:1])
        dev=np.linalg.norm(xyz[:,1:5]-linear[:,1:5],axis=2).max(1)
        net=np.linalg.norm(xyz[:,-1]-xyz[:,0],axis=1)
        interior=np.linalg.norm(xyz[:,1:5]-xyz[:,:1],axis=2).max(1)
        stable=(np.linalg.norm(goal[ticks]-goal[ticks[:,:1]],axis=-1).max(1)<1e-6)
        fields=dict(windows=len(b),moving=int((net>=.01).sum()),deviation_10mm=int((dev>.01).sum()),
            deviation_40mm=int((dev>.04).sum()),out_back=int(((net<=.01)&(interior>.04)).sum()),
            official_success_ticks=int(hit.sum()),physical_success_ticks=int(physical.sum()),
            disagreements=int((hit!=physical).sum()),stable_target=int(stable.sum()),
            max_deviation_mm=float(1000*dev.max()),max_at=int(dev.argmax()),episode=e)
        for name,y in (("success",hit),("geometric",physical)):
            ywin=y[ticks]
            crossed=(~ywin[:,0])&ywin[:,1:].any(1)&stable
            hidden=crossed & ~ywin[:,-1]
            fields[name]=dict(crossed=int(crossed.sum()),hidden=int(hidden.sum()),
                first_hidden_window=int(np.flatnonzero(hidden)[0]) if hidden.any() else None)
        # Count whole success runs, including runs at the start or end of an episode.
        edges=np.flatnonzero(np.diff(np.r_[False,hit,False]))
        spans=edges.reshape(-1,2)
        fields["success_runs"]=len(spans)
        fields["unseen_by_phase"]=[sum(not np.any(np.arange(l,r)%5==phase) for l,r in spans) for phase in range(5)]
        details.append(fields)
        shape.append(dev)
        target_types.append(float(np.std(goal,axis=0).max()))
    total=lambda key:sum(row[key] for row in details)
    report=dict(episodes=len(details),range=[begin,end],episode_lengths=np.unique(lens).tolist(),
        window_counts={k:total(k) for k in ("windows","moving","deviation_10mm","deviation_40mm","out_back","stable_target")},
        episode_counts={k:sum(bool(row[k]) for row in details) for k in ("deviation_10mm","deviation_40mm","out_back","official_success_ticks","physical_success_ticks")},
        success={k:total(k) for k in ("official_success_ticks","physical_success_ticks","disagreements","success_runs")},
        unseen_runs_by_phase=np.sum([r["unseen_by_phase"] for r in details],axis=0).tolist(),
        events={name:{k:sum(r[name][k] for r in details) for k in ("crossed","hidden")} for name in ("success","geometric")},
        episodes_with_moving_target=int(np.sum(np.array(target_types)>1e-6)),
        deviation_quantiles_mm=(1000*np.quantile(np.concatenate(shape),[.5,.9,.95,.99])).tolist())
    dest=HERE/f"cube-expert-audit-{begin}-{end}.json"
    dest.write_text(json.dumps(dict(summary=report,episodes=details),allow_nan=False,default=lambda x:int(x)))
    print(json.dumps(report),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("begin",type=int); p.add_argument("end",type=int)
    a=p.parse_args(); run(a.begin,a.end)
