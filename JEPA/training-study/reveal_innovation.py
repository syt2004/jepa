"""Remove only the unpredictable part of successive factual forecast revisions."""
import json
import sys
import torch
from method_pilot import HERE, SEEDS
from trace_offset import assemble, evaluate, test_sets
from transport_offset import inherited


def predict_revision(blocks, labels, train, query):
    """Kernel regression on information available before the next revelation."""
    gram = 0
    cross = 0
    for block in blocks:
        x = block[train].reshape(len(train),-1).double()
        y = block[query].reshape(len(query),-1).double()
        distance = torch.cdist(x,x).square()
        i,j = torch.triu_indices(len(x),len(x),1)
        median = distance[i,j].median().clamp_min(1e-12)
        gram = gram + distance/median
        cross = cross + torch.cdist(y,x).square()/median
    kernel = (-gram/len(blocks)).exp()
    kernel.diagonal().add_(.1)
    mean = labels[train].mean(0)
    return mean + (-cross/len(blocks)).exp()@torch.linalg.solve(kernel,labels[train]-mean)


def corrections(z,u,first,second,residual,train,val):
    initial = [z[:,0],u]
    revealed = [*initial,z[:,1]]
    d = first.shape[-1]
    labels = torch.cat((first,first+second,residual),dim=1)
    all_first = torch.empty_like(labels)
    all_second = torch.empty_like(second)
    for query in (*train.reshape(4,-1),val):
        base = train[~torch.isin(train,query)]
        all_first[query] = predict_revision(initial,labels,base,query)
        all_second[query] = predict_revision(revealed,second,base,query)
    assert len(train)+len(val)==len(z)
    zero = torch.zeros_like(residual)
    first_noise = first-all_first[:,:d]
    second_noise = second-all_second
    sequence = first_noise+second_noise
    wrong = sequence.clone()
    wrong[train] = sequence[train].roll(3,0)
    wrong[val] = sequence[val].roll(3,0)
    return {"ordinary":zero,"nested":sequence,"one_reveal":first+second-all_first[:,d:2*d],
            "raw":first+second,"wrong":wrong,"smooth_label":residual-all_first[:,2*d:],
            "first":first_noise,"second":second_noise}


def fit(H,E,F,R,edit,train,val):
    X = torch.cat((H[train].flatten(0,1),F[train,-1]))
    eig,U = torch.linalg.eigh(X@X.T)
    scale = H[train].square().sum(-1).mean()
    train_cross = X.T@U
    val_cross = F[val,-1]@train_cross
    results = {}
    for key,change in edit.items():
        dest = U.T@torch.cat((E[train].flatten(0,1),R[train,-1]-change[train]))
        choices = []
        for penalty in (.01,.1,1.,10.):
            coef = dest/(eig.clamp_min(0)[:,None]+penalty*scale)
            pred = val_cross@coef
            amplitude = ((pred*R[val,-1]).sum()/pred.square().sum().clamp_min(1e-20)).clamp(0,1)
            score = (amplitude*pred-R[val,-1]).square().mean().item()
            choices.append((score,penalty,amplitude))
        _,penalty,amplitude = min(choices,key=lambda v:v[0])
        results[key] = amplitude*(train_cross@(dest/(eig.clamp_min(0)[:,None]+penalty*scale)))
    a,b = results["ordinary"],results["nested"]
    results["equal_norm"] = a*(b.norm()/a.norm().clamp_min(1e-15))
    results["nested_at_baseline_norm"] = b*(a.norm()/b.norm().clamp_min(1e-15))
    return results


@torch.no_grad()
def run(task):
    model,z,u,ids,H,E,F,R = assemble(task)
    layer = model.pred_proj.net[-1]
    initial = layer.weight.clone()
    free = layer(F.float())
    first = inherited(model.predict,z,model.action_encoder(u),free)[:,-1].double()
    revised = free[:,-1].double()+first
    full = layer(H[:,-1].float()).double()
    second = full-revised
    residual = R[:,-1]
    torch.testing.assert_close(residual-first-second,E[:,-1],rtol=1e-5,atol=1e-6)
    tests = test_sets(task,set(ids))
    groups = torch.arange(len(ids)*3).reshape(-1,3)
    result = {"ids":{k:v[0] for k,v in tests.items()},"splits":{}}
    for seed in SEEDS:
        p = torch.randperm(len(ids),generator=torch.Generator().manual_seed(seed))
        train,val = groups[p[:80]].flatten(),groups[p[80:]].flatten()
        edit = corrections(z,u,first,second,residual,train,val)
        updates = fit(H,E,F,R,edit,train,val)
        row = {"fit":ids[p[:80]].tolist(),"cal":ids[p[80:]].tolist(),"check":{},"arms":{}}
        for name,c in edit.items():
            row["check"][name] = {"target_energy":(residual[val]-c[val]).square().sum(1).reshape(-1,3).mean(1).tolist(),
                                  "control_energy":c[val].square().sum(1).reshape(-1,3).mean(1).tolist()}
        for name,delta in updates.items():
            layer.weight.copy_(initial+delta.T.float())
            row["arms"][name] = evaluate(model,task,tests)
        layer.weight.copy_(initial)
        result["splits"][str(seed)] = row
    (HERE/f"reveal-innovation-{task}.json").write_text(json.dumps(result,allow_nan=False))


if __name__=="__main__":
    torch.set_num_threads(2)
    run(sys.argv[1])
