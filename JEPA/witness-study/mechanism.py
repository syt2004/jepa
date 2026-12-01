import json
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent

def measure(task):
    d=HERE/task
    data=np.load(d/'observations.npz')
    p=data['pred']; g=data['goal'].astype(float)
    n=len(g); results=[]
    for q,plans in enumerate(p):
        # Direction establishment and decision tests use disjoint donor plan identities.
        dirs=plans[1:16]-plans[0]
        residual=plans[0]-g[q]
        u=np.linalg.svd(dirs,full_matrices=False)[2][:8]
        other=p[(q+1)%n]
        swapped=np.linalg.svd(other[1:16]-other[0],full_matrices=False)[2][:8]
        projected=u.T@(u@residual)
        perpendicular=residual-projected
        # Match the reduction in squared endpoint error, so better ranking cannot be
        # attributed to the tangent intervention simply correcting more total error.
        drop=.9*min(projected@projected,perpendicular@perpendicular)
        decisions=plans[np.r_[0,47:63]]-g[q]
        def gain(correction):
            dist=((decisions-correction)**2).sum(1)
            return max(0.,float(dist[0]-dist[1:].min()))
        base=residual@residual
        scales=[v*(1-np.sqrt(max(0.,1-drop/max(1e-18,v@v)))) for v in [projected,perpendicular]]
        np.testing.assert_allclose(np.linalg.norm(residual-scales[0])**2,np.linalg.norm(residual-scales[1])**2,rtol=1e-8,atol=1e-8)
        original=gain(0)
        results.append([np.sum((u@residual)**2)/max(base,1e-12),np.sum((swapped@residual)**2)/max(base,1e-12),original/max(base,1e-12),gain(scales[0])/max(base,1e-12),gain(scales[1])/max(base,1e-12)])
    arr=np.array(results)
    summary=dict(n=n,means=arr.mean(0).tolist(),medians=np.median(arr,axis=0).tolist())
    boot=np.random.default_rng(203).integers(n,size=(10000,n))
    for name,x in [('local_minus_swapped',arr[:,0]-arr[:,1]),('perp_minus_tangent',arr[:,4]-arr[:,3])]:
        summary[name]=[float(x.mean()),*np.quantile(x[boot].mean(1),[.025,.975]).tolist()]
    (d/'mechanism.json').write_text(json.dumps(summary,indent=2))
    print(task,summary,flush=True)

if __name__=='__main__':
    import sys
    for task in sys.argv[1:]:measure(task)
