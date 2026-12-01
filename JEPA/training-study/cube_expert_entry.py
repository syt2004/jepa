"""Natural first goal entries: quantify timing resolution, and what exact endpoints recover."""
import json
import sys
import numpy as np
from cube_expert_audit import HERE,load_fields


def run(begin,end):
    starts,lengths,d=load_fields(begin,end,["privileged_block_0_pos","privileged_target_block_pos","success"])
    rows=[]
    for e,(start,length) in enumerate(zip(starts,lengths),begin):
        ix=slice(start-starts[0],start-starts[0]+length)
        xyz=d["privileged_block_0_pos"][ix]
        g=d["privileged_target_block_pos"][ix]
        y=d["success"][ix]
        # Fixed phase from episode reset. Take the first observable entry after a
        # full ten-tick history. Require the same goal throughout the block.
        for b in range(10,len(y)-5,5):
            labels=y[b:b+6]
            if labels[0] or not labels[-1] or np.any(np.diff(labels.astype(int))<0):
                continue
            if np.ptp(g[b:b+6],axis=0).max()>1e-8:
                continue
            points=xyz[b:b+6]
            geom=np.linalg.norm(points-g[b],axis=1)<=.04
            if not np.array_equal(geom,labels):
                continue
            true=int(np.flatnonzero(labels)[0])
            chord=points[:1]+np.arange(6)[:,None]/5*(points[-1]-points[0])
            straight=np.linalg.norm(chord-g[b],axis=1)<=.04
            straight[-1]=True
            guess=int(np.flatnonzero(straight)[0])
            rows.append(dict(episode=e,block_start=b,true=true,chord=guess,
                gap_mm=float(1000*np.linalg.norm(chord[true]-points[true])),
                distance_from_goal_mm=(1000*np.linalg.norm(points-g[b],axis=1)).tolist()))
            break
    y=np.array([r["true"] for r in rows])
    diff=np.array([r["chord"] for r in rows])-y
    stats=dict(n=len(rows),candidate_episodes=end-begin,true_tick_hist=np.bincount(y,minlength=6).tolist(),
        late_if_report_at_fifth=int((y<5).sum()),mean_delay_if_report_at_fifth=float((5-y).mean()),
        wrong_if_interpolated=int((diff!=0).sum()),wrong_by_two_or_more=int((np.abs(diff)>=2).sum()),
        mean_absolute_tick_error=float(np.abs(diff).mean()))
    (HERE/f"cube-expert-entry-{begin}-{end}.json").write_text(json.dumps(dict(summary=stats,rows=rows),allow_nan=False))
    print(stats,flush=True)


if __name__=="__main__":
    run(int(sys.argv[1]),int(sys.argv[2]))
