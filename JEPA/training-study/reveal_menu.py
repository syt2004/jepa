"""Separate a common history correction into translations visible and invisible to action choice."""
import json
import sys
import torch
from balanced_response import alternative, center
from method_pilot import HERE, SEEDS
from motion_train import choose
from reveal_innovation import fit
from trace_offset import assemble, evaluate, test_sets


def contexts(model,z,previous):
    a = model.action_encoder(previous)
    first = model.predict(z[:,:1],a[:,:1])[:,-1:]
    history = torch.cat((z[:,:1],first),1)
    second = model.predict(history,a)[:,-1:]
    return torch.cat((history,second),1),z[:,:3]


def field(model,z,previous,bank):
    head = model.pred_proj.net[-1]
    free,observed = contexts(model,z,previous)
    menu = bank[None].expand(len(z),-1,-1)
    def endpoints(history):
        return head(alternative(model,history,previous,menu).float()).double()
    pred = endpoints(free)
    correction = (endpoints(observed)-pred).mean(1)
    # Differences to the first option span exactly the centered menu.
    _,singular,vectors = torch.linalg.svd(pred[:,1:]-pred[:,:1],full_matrices=False)
    coefficients = (vectors@correction[:,:,None])[:,:,0]
    keep = singular > singular[:,:1]*1e-8
    parallel = ((coefficients*keep)[:,None]@vectors)[:,0]
    normal = correction-parallel
    change = (center(pred)@normal[:,:,None])[:,:,0]
    bound = center(pred).norm(dim=(1,2))*normal.norm(dim=1)
    assert torch.all(change.norm(dim=1) <= 2e-7*bound+1e-10)
    return correction,normal,parallel,free


def scores(pred,end,dist):
    cost = (pred[:,:,None]-end[:,None]).square().mean(-1).numpy()
    got,best = choose(cost,dist,True)
    return (got-best).mean(1)


@torch.no_grad()
def run(task):
    m,z,u,ids,H,E,F,R = assemble(task)
    layer = m.pred_proj.net[-1]
    initial = layer.weight.clone()
    sets = test_sets(task,set(ids))
    groups = torch.arange(len(ids)*3).reshape(-1,3)
    result = {"ids":{k:v[0] for k,v in sets.items()},"splits":{}}
    for seed in SEEDS:
        split = torch.randperm(len(ids),generator=torch.Generator().manual_seed(seed))
        train,val = groups[split[:80]].flatten(),groups[split[80:]].flatten()
        bank = u[groups[split[:8],1],-1]
        assert len(bank.unique(dim=0))==len(bank)
        common,normal,tangent,_ = field(m,z,u[:,:2],bank)
        other = normal.clone()
        for grp in (train,val):
            other[grp] = torch.nn.functional.normalize(normal[grp].roll(3,0),dim=1)*normal[grp].norm(dim=1,keepdim=True)
        edit = {"ordinary":torch.zeros_like(normal),"nested":normal,"common":common,"tangent":tangent,"wrong":other}
        updates = fit(H,E,F,R,edit,train,val)
        measurement = {}
        for tag,(_,pre,prev,cmd,end,dist) in sets.items():
            c,n,t,h = field(m,pre,prev,bank)
            pred = layer(alternative(m,h,prev,cmd).float()).double()
            y = end.double()
            audit = {"normal_energy":n.square().sum(1).tolist(),"total_energy":c.square().sum(1).tolist()}
            for name,v in (("common",c),("normal",n),("tangent",t)):
                audit[name] = {}
                for source,cloud in (("predicted",pred),("true",y)):
                    # Half of score changes after subtracting their common value; independent of goal.
                    audit[name][source] = ((center(cloud)@v[:,:,None])[:,:,0]).square().sum(1).tolist()
                audit[name]["regret"] = scores(pred+v[:,None],y,dist).tolist()
            audit["baseline"] = scores(pred,y,dist).tolist()
            measurement[tag] = audit
        row = {"fit":ids[split[:80]].tolist(),"cal":ids[split[80:]].tolist(),
               "bank":ids[split[:8]].tolist(),"measurement":measurement,"arms":{}}
        for name,delta in updates.items():
            layer.weight.copy_(initial+delta.T.float())
            row["arms"][name] = evaluate(m,task,sets)
        layer.weight.copy_(initial)
        result["splits"][str(seed)] = row
    (HERE/f"reveal-menu-{task}.json").write_text(json.dumps(result,allow_nan=False))


if __name__=="__main__":
    torch.set_num_threads(2)
    run(sys.argv[1])
