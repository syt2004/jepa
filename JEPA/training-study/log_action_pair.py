"""Pair four ordinary single-action logs into two batches and measure the error of both updates."""
import json
import torch
from torch.nn.functional import normalize

from action_gradient_transfer import gradients
from action_moment import collect
from method_pilot import HERE, ROOT, model_for, panel
from trace_offset import test_sets


def paired_energy(vectors, features):
    # Each individual weight gradient is the outer product of its gradient and writer feature.
    gram = (vectors @ vectors.transpose(1,2)) * (features @ features.transpose(1,2))
    constant = gram.diagonal(dim1=1,dim2=2).sum(1,keepdim=True)
    return (constant + 2*pair_products(gram))/8


def pair_products(gram):
    return torch.stack([gram[:,0,a]+gram[:,b,c] for a,b,c in ((1,2,3),(2,1,3),(3,1,2))],1)


def run(task):
    parts = [panel(task,ROOT/p/task/'observations.npz') for p in ('prospective','timing','replication')]
    raw = torch.cat([p[1] for p in parts]).flatten(0,1).double()
    mean = raw.mean(0)
    train_ids = {int(i) for p in parts for i in p[2]}
    model = model_for(task,raw.shape[-1]//5).requires_grad_(False).eval()
    out = {}
    for tag,(ids,h,prefix,opts,y,_) in test_sets(task,train_ids).items():
        with torch.no_grad():
            enc = model.action_encoder(prefix)
            mid = model.predict(h[:,:2],enc)[:,-1]
            features = collect(model,h[:,:2],enc)
        g,_ = gradients(model,h,prefix,opts,mid,y)
        local = g - g.mean(1,keepdim=True)
        # Center the whole weight gradient about its population mean using only evaluation labels.
        # This center is constant across pairings; it never enters the action pairing rule.
        average = g.mean(1).T @ features / len(ids)
        opts = normalize(opts.double()-mean,dim=-1)
        rng = torch.Generator().manual_seed(1307)
        row = {}
        for _ in range(40):
            batch = 64
            starts = torch.rand(batch,len(ids),generator=rng).argsort(1)[:,:4]
            actions = torch.randint(opts.shape[1],(batch,4),generator=rng)
            hist, u = features[starts], opts[starts,actions]
            actual, noise = g[starts,actions], local[starts,actions]
            raw_similarity = u @ u.transpose(1,2)
            history_similarity = normalize(hist,dim=2) @ normalize(hist,dim=2).transpose(1,2)
            risks = dict(conditional=paired_energy(noise,hist),
                         total=paired_energy(actual,hist)
                         -(actual*(hist@average.T)).sum(2).mean(1,keepdim=True)*2+average.square().sum())
            assert all(float(v.min()) >= -1e-7 for v in risks.values())
            rules = dict(raw=pair_products(raw_similarity).argmin(1),
                         local=pair_products(raw_similarity*history_similarity).argmin(1),
                         ordinary_gradient=risks['total'].argmin(1))
            # Selecting smallest factual pair norm uses only observed gradients.
            torch.testing.assert_close(rules['ordinary_gradient'],paired_energy(actual,hist).argmin(1))
            for metric,values in risks.items():
                sums=row.setdefault(metric,{key:0. for key in ('random',*rules)})
                sums['random'] += float(values.mean(1).sum())
                for method,choice in rules.items():
                    sums[method] += float(values[torch.arange(batch),choice].sum())
        out[tag] = {metric:{method:round(100*(1-score/sums['random']),3)
                             for method,score in sums.items()} for metric,sums in row.items()}
    (HERE/f'log-action-pair-{task}.json').write_text(json.dumps(out,allow_nan=False))
    print(task,out['natural'],flush=True)


if __name__ == '__main__':
    torch.set_num_threads(2)
    for name in ('cube','reacher','pusht','tworooms'):
        run(name)
