"""Measure natural overlap before scoring recorded, divergent Cube trajectories."""
import json
import sys
import numpy as np
from cube_expert_audit import HERE,load_fields


def run():
    begin,end=512,1024
    starts,lengths,d=load_fields(begin,end,["qpos","privileged_block_0_pos","proprio_effector_pos",
        "proprio_effector_yaw","proprio_gripper_opening","privileged_target_block_pos","action"])
    assert np.all(lengths==201)
    start=starts-starts[0]
    l,r=np.triu_indices(len(starts),k=1)
    reports={}; chosen=[]
    for radius in (.005,.01,.02):
        counts=dict(close=0,distinct_controls=0,separated40=0,separated80=0)
        candidates=[]
        all_pairs=set();far_pairs=set()
        for t in range(5,176,5):
            i=start[l]+t;j=start[r]+t
            def gap(field):
                values=d[field]
                return np.linalg.norm(values[i]-values[j],axis=1)
            def motion(field):
                values=d[field]
                return np.linalg.norm((values[i]-values[i-5])-(values[j]-values[j-5]),axis=1)
            cube=gap("privileged_block_0_pos")
            hand=gap("proprio_effector_pos")
            d0=np.maximum.reduce([cube,hand,motion("privileged_block_0_pos"),motion("proprio_effector_pos")])
            yaw=(d["proprio_effector_yaw"][i,0]-d["proprio_effector_yaw"][j,0]+np.pi)%(2*np.pi)-np.pi
            jaw=gap("proprio_gripper_opening")
            q=d["qpos"]
            orientation=2*np.arccos(np.clip(abs((q[i,-4:]*q[j,-4:]).sum(1)),0,1))
            angles=np.max(abs((q[i,:6]-q[j,:6]+np.pi)%(2*np.pi)-np.pi),axis=1)
            close=(d0<=radius)&(abs(yaw)<=np.pi/12)&(orientation<=np.pi/12)&(jaw<=.10)&(angles<=.15)
            # Within each scene the task marker stays fixed; it may vary across scenes.
            hit=np.flatnonzero(close)
            counts["close"]+=len(hit)
            all_pairs.update(hit.tolist())
            for k in hit:
                a,b=i[k],j[k]
                if np.array_equal(d["action"][a:a+25],d["action"][b:b+25]):continue
                counts["distinct_controls"]+=1
                p=d["privileged_block_0_pos"]
                outcome=np.linalg.norm(p[a+25]-p[b+25])
                counts["separated40"]+=int(outcome>.04)
                if outcome<=.08: continue
                counts["separated80"]+=1
                far_pairs.add(int(k))
                if radius==.01:
                    candidates.append(dict(episodes=[int(l[k]+begin),int(r[k]+begin)],t=t,
                        rows=[int(starts[l[k]]+t),int(starts[r[k]]+t)],mismatch_mm=1000*d0[k],
                        cube_mm=1000*cube[k],hand_mm=1000*hand[k],outcome_mm=1000*outcome,
                        marker_mm=1000*np.linalg.norm(d["privileged_target_block_pos"][a]-d["privileged_target_block_pos"][b])))
        counts.update(distinct_episode_pairs=len(all_pairs),pairs_separated80=len(far_pairs))
        reports[str(radius)]=counts
        if candidates:
            used=set()
            for row in sorted(candidates,key=lambda c:(c["mismatch_mm"],c["episodes"],c["t"])):
                if not used.intersection(row["episodes"]):
                    chosen.append(row);used.update(row["episodes"])
    out=dict(episodes=[begin,end],ticks=list(range(5,176,5)),reports=reports,independent_pairs=chosen)
    (HERE/"cube-expert-nearby.json").write_text(json.dumps(out,indent=2,allow_nan=False))
    print(reports,"disjoint",len(chosen),flush=True)


if __name__=="__main__":
    if "--all" not in sys.argv:
        run()
    else:
        # The project virtualenv and the host's scientific Python share the 3.11 ABI.
        from pathlib import Path
        sys.path.append(str(Path(sys.base_prefix)/"Lib"/"site-packages"))
        if "--scipy-path" in sys.argv:
            sys.path.append(sys.argv[sys.argv.index("--scipy-path")+1])
        from scipy.spatial import cKDTree
        begin,end=512,1024
        starts,lens,d=load_fields(begin,end,["qpos","privileged_block_0_pos","proprio_effector_pos",
            "proprio_effector_yaw","proprio_gripper_opening","privileged_target_block_pos","action"])
        ids=np.repeat(np.arange(begin,end),171)
        tick=np.tile(np.arange(5,176),end-begin)
        ix=starts[ids-begin]-starts[0]+tick
        pos=d["privileged_block_0_pos"];hand=d["proprio_effector_pos"];q=d["qpos"]
        vectors=[pos[ix],hand[ix],pos[ix]-pos[ix-5],hand[ix]-hand[ix-5]]
        key=np.column_stack(vectors)
        tree=cKDTree(key)
        thresh=[.005,.01,.02]
        stats={v:dict(matches=0,over40=0,over80=0) for v in thresh}
        distinct={v:set() for v in thresh};separated={v:set() for v in thresh}
        best={}
        for off in range(0,len(ix),256):
            hits=tree.query_ball_point(key[off:off+256],.02,p=np.inf)
            sizes=np.array([len(j) for j in hits])
            a=np.repeat(np.arange(off,off+len(hits)),sizes);b=np.concatenate(hits).astype(int)
            valid=ids[a]<ids[b]
            a,b=a[valid],b[valid];i,j=ix[a],ix[b]
            if not len(i):continue
            yaw=(d["proprio_effector_yaw"][i,0]-d["proprio_effector_yaw"][j,0]+np.pi)%(2*np.pi)-np.pi
            jaw=abs(d["proprio_gripper_opening"][i,0]-d["proprio_gripper_opening"][j,0])
            orientation=2*np.arccos(np.clip(abs((q[i,-4:]*q[j,-4:]).sum(1)),0,1))
            angle=np.max(abs((q[i,:6]-q[j,:6]+np.pi)%(2*np.pi)-np.pi),axis=1)
            ok=(abs(yaw)<=np.pi/12)&(orientation<=np.pi/12)&(jaw<=.10)&(angle<=.15)
            a,b,i,j=a[ok],b[ok],i[ok],j[ok]
            if not len(i):continue
            different=(d["action"][i[:,None]+np.arange(25)]!=d["action"][j[:,None]+np.arange(25)]).any((1,2))
            a,b,i,j=a[different],b[different],i[different],j[different]
            gaps=np.stack([np.linalg.norm(v[a]-v[b],axis=1) for v in vectors],1)
            maxgap=gaps.max(1); outcome=np.linalg.norm(pos[i+25]-pos[j+25],axis=1)
            group=ids[a]*(end+1)+ids[b]
            for v in thresh:
                within=maxgap<=v
                stats[v]["matches"]+=int(within.sum())
                stats[v]["over40"]+=int((within&(outcome>.04)).sum())
                far=within&(outcome>.08)
                stats[v]["over80"]+=int(far.sum())
                distinct[v].update(group[within].tolist());separated[v].update(group[far].tolist())
            for n in np.flatnonzero((maxgap<=.01)&(outcome>.08)):
                g=int(group[n])
                if g in best and best[g]["mismatch_mm"]<=1000*maxgap[n]:continue
                best[g]=dict(episodes=[int(ids[a[n]]),int(ids[b[n]])],t=[int(tick[a[n]]),int(tick[b[n]])],
                    rows=[int(i[n]+starts[0]),int(j[n]+starts[0])],mismatch_mm=1000*maxgap[n],
                    cube_mm=1000*gaps[n,0],hand_mm=1000*gaps[n,1],outcome_mm=1000*outcome[n],
                    marker_mm=1000*np.linalg.norm(d["privileged_target_block_pos"][i[n]]-d["privileged_target_block_pos"][j[n]]))
        chosen=[];used=set()
        for row in sorted(best.values(),key=lambda r:(r["mismatch_mm"],r["episodes"])):
            if not used.intersection(row["episodes"]):
                chosen.append(row);used.update(row["episodes"])
        for v in thresh:
            stats[v].update(distinct_episode_pairs=len(distinct[v]),pairs_separated80=len(separated[v]))
        out=dict(episode_range=[begin,end],n_start_states=len(ix),reports=stats,independent_pairs=chosen)
        (HERE/"cube-expert-nearby-all.json").write_text(json.dumps(out,indent=2,allow_nan=False))
        print(stats,"disjoint",len(chosen))
