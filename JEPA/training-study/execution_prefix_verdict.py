import json
import numpy as np
import torch
from execution_fork_scores import forecasts,load,panel
from execution_forks import HERE,model_for
from cube_expert_train import ARMS


def main():
    d=load("cube","paired")
    assert min(d["episode"])>=512
    model=model_for("cube",5).eval()
    named=dict(model.named_parameters())
    def score():
        rows=panel("cube",d,forecasts(model,d),True,True)
        return [r[0]["rates"]["native"] for r in rows]
    out={"episodes":d["episode"].tolist(),"native":score(),"seeds":{}}
    boot=np.random.default_rng(72524).integers(20,size=(4000,20))
    for seed in (173,941,2027):
        arms={}
        for arm in ARMS:
            params=torch.load(HERE/f"fork-adaptation-{seed}-{arm}.pt",weights_only=True)
            for k,v in params.items():named[k].copy_(v)
            arms[arm]=score()
        difference=(np.asarray(arms["real_prefix"])-arms["endpoint"]).reshape(20,2).mean(1)
        out["seeds"][seed]=dict(arms=arms,delta=float(difference.mean()),
            paired_interval=np.quantile(difference[boot].mean(1),[.025,.975]).tolist())
    (HERE/"execution-prefix-verdict.json").write_text(json.dumps(out,allow_nan=False))
    print("native",sum(out["native"]),{s:{a:sum(v) for a,v in r["arms"].items()} for s,r in out["seeds"].items()})


if __name__=="__main__":
    torch.set_num_threads(2)
    with torch.inference_mode():main()
