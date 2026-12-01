"""Two-step gradient routing in one backward pass, sharing the observed prefix."""
import json
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

from forecast_rotation import training_data
from method_pilot import HERE, model_for
from sparse_rollout_step import loss as reference


def decode(model,z,ac,start=0,past=None,rows=None):
    predictor = model.predictor
    x = predictor.dropout(z+predictor.pos_embedding[:,start:start+z.shape[1]])
    tr = predictor.transformer
    x, c = tr.input_proj(x),tr.cond_proj(ac)
    present = []
    for i,block in enumerate(tr.layers):
        s1,k1,g1,s2,k2,g2 = block.adaLN_modulation(c).chunk(6,-1)
        attn = block.attn
        v = attn.norm(block.norm1(x)*(1+k1)+s1)
        q,k,value = [a.unflatten(-1,(attn.heads,-1)).transpose(1,2) for a in attn.to_qkv(v).chunk(3,-1)]
        present.append((k,value))
        if past is not None:
            prefix_k,prefix_v = past[i]
            k = torch.cat((prefix_k[rows],k),2)
            value = torch.cat((prefix_v[rows],value),2)
        attended = F.scaled_dot_product_attention(q,k,value,is_causal=past is None)
        out = attn.to_out(attended.transpose(1,2).flatten(2))
        x = x+g1*out
        x = x+g2*block.mlp(block.norm2(x)*(1+k2)+s2)
    x = tr.output_proj(tr.norm(x))
    return model.pred_proj(x.flatten(0,1)).reshape(z.shape[0],z.shape[1],-1),present


def loss(model,z,raw,subset,mode):
    if model.predictor.training or model.pred_proj.training:
        raise ValueError("This comparison uses fixed prediction-head statistics and dropout disabled.")
    n = len(z)
    ac = model.action_encoder(raw)
    prefix,cache = decode(model,z[:,:2],ac[:,:2])
    mid = prefix[:,1]
    idx = torch.arange(n,device=z.device)
    if mode=="full":
        subset = idx
    w = z.new_zeros(n)
    if mode in ("teacher","routed"):
        w.fill_(1)
        w[subset] -= n/len(subset)
    total_weight = 1/3+w
    observed = z[:,2]
    if mode=="routed":
        # The teacher token carries native and proxy terminal losses together.
        # Send the proxy share of its derivative to mid and its native share to z.
        frac = (w/total_weight)[:,None]
        observed = observed+frac*((mid-mid.detach())-(observed-observed.detach()))
    rows = torch.cat((idx,subset))
    token = torch.cat((observed,mid[subset]))[:,None]
    joint,_ = decode(model,token,ac[rows,2:3],2,cache,rows)
    teacher,rolled = joint[:,0].split((n,len(subset)))
    prefix_loss = (prefix-z[:,1:3]).square().mean()*2/3
    return (prefix_loss+(total_weight*(teacher-z[:,3]).square().mean(1)).mean()
            +(rolled-z[subset,3]).square().mean())


def run(task,batch):
    ids,z,u = training_data(task,set())
    model = model_for(task,u.shape[-1]//5).eval().requires_grad_(False)
    for module in (model.predictor,model.action_encoder,model.pred_proj):
        module.requires_grad_(True)
    pars = [p for p in model.parameters() if p.requires_grad]
    gen = torch.Generator().manual_seed(7727)
    # Distinct windows; in batch=128 some episodes supply a second window.
    windows = torch.randperm(len(ids)*3,generator=gen)[:batch]
    ix = windows//3
    tt = windows[:,None]%3+torch.arange(4)
    zz,aa = z[ix[:,None],tt],u[ix[:,None],tt[:,:3]]
    groups = torch.randperm(batch,generator=gen).chunk(4)
    checks = {}
    for mode in ("full","zero","teacher","routed"):
        def grads(fn):
            x = zz[:8].detach().requires_grad_()
            l = fn(model,x,aa[:8],torch.tensor([2,7]),mode)
            g = torch.autograd.grad(l,[x,*pars])
            return float(l.detach()),torch.cat([v.reshape(-1) for v in g])
        a,v = grads(reference)
        b,w = grads(loss)
        rel = float((v-w).norm()/v.norm())
        assert abs(a-b)<2e-5*max(abs(a),1) and rel<3e-5,(a,b,rel)
        checks[mode] = rel
    elapsed = {name:[] for name in ("full","zero","teacher","routed","teacher_half","routed_half")}
    for repeat in range(10):
        for j in torch.randperm(len(elapsed),generator=gen).tolist():
            name = list(elapsed)[j]
            subset = groups[repeat%4]
            if name.endswith("_half"):
                subset = torch.cat((subset,groups[(repeat+1)%4]))
            model.zero_grad(set_to_none=True)
            start = time.perf_counter()
            loss(model,zz,aa,subset,name.split("_")[0]).backward()
            elapsed[name].append(time.perf_counter()-start)
    out = {"batch":batch,"checks":checks,"seconds":{k:v[2:] for k,v in elapsed.items()}}
    (HERE/f"sparse-rollout-cached-{batch}-{task}.json").write_text(json.dumps(out,allow_nan=False))
    print(task,batch,{k:round(float(np.median(v)),4) for k,v in out["seconds"].items()},flush=True)


if __name__=="__main__":
    torch.set_num_threads(2)
    for name in sys.argv[2:]:
        run(name,int(sys.argv[1]))
