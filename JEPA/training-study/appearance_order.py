"""Retest the original real-middle intervention with only the replay appearance changed."""
import json
import sys
import torch
import numpy as np
from method_pilot import HERE,model_for


@torch.no_grad()
def run(tag):
    model=model_for("reacher",2).eval().requires_grad_(False)
    path=HERE/f"aligned-order-{tag}-reacher.npz"
    with np.load(path) as f:
        ids=f["ids"]
    with np.load(HERE/"reacher-appearance-field.npz") as f:
        assert not set(ids)&set(f["fit"])
    out={"ids":ids.tolist(),"arms":{}}
    for key,name in (("raw",f"order-{tag}-reacher.npz"),("aligned",path.name)):
        with np.load(HERE/name) as f:
            index=[int(np.flatnonzero(f["ids"]==q)[0]) for q in ids]
            mid,truth,acts=[torch.from_numpy(f[k][index]) for k in ("middle","end","actions")]
            if "pre" in f:
                pre,prefix=[torch.from_numpy(f[k][index]) for k in ("pre","prefix")]
            else:
                assert tag=="primary" and key=="raw"
                with np.load(HERE/"choice-branches-reacher.npz") as native:
                    np.testing.assert_array_equal(native["ids"][index],ids)
                    pre,prefix=[torch.from_numpy(native[k][index]) for k in ("pre","prefix")]
        h=pre[:,1:]
        results={"real":[],"imagined":[]}
        for j in (0,1):
            first=torch.cat([prefix[:,-1:],acts[:,j:j+1]],1)
            second=torch.cat([first,acts[:,1-j:2-j]],1)
            prev=model.predict(h,model.action_encoder(first))[:,-1:]
            for k,middle in (("real",mid[:,j:j+1]),("imagined",prev)):
                results[k].append(model.predict(torch.cat([h,middle],1),model.action_encoder(second))[:,-1])
        data={}
        for k,values in results.items():
            err=torch.stack(values,1).double()-truth.double()
            data[k]={"endpoint":err.square().mean((1,2)).tolist(),"order":(err[:,0]-err[:,1]).square().sum(1).tolist()}
        out["arms"][key]=data
    previous=json.loads((HERE/"order-teacher-reacher.json").read_bytes())
    matches=[previous["test"][tag].index(q) for q in ids]
    for a,b in (("imagined","native"),("real","raw")):
        for k in ("order","endpoint"):
            expected=np.asarray(previous["oracle"][tag]["gain"][b][k])[matches]
            np.testing.assert_allclose(out["arms"]["raw"][a][k],expected,atol=2e-4,rtol=2e-4)
    (HERE/f"appearance-order-{tag}.json").write_text(json.dumps(out,allow_nan=False))


if __name__=="__main__":
    torch.set_num_threads(2)
    run(sys.argv[1])
