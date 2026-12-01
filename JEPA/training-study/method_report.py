"""Aggregate paired held-out MSE and timings. Resample episodes, averaging seeds within episode."""
import json
from pathlib import Path
import numpy as np

HERE=Path(__file__).resolve().parent
for path in sorted(HERE.glob("method-pilot-*.json")):
    pack=json.loads(path.read_bytes())
    arms=pack["results"]
    assert all([r["seed"] for r in rows]==[r["seed"] for r in arms["mse"]] for rows in arms.values())
    n=len(pack["ids"])
    w=np.vstack([np.ones(n),np.random.default_rng(86337).multinomial(n,np.full(n,1/n),4000)])
    def compare(v,b):
        totals=1-(w@v)/(w@b)
        return [float(totals[0]),*np.quantile(totals[1:],[.025,.975]).tolist()]
    mse={arm:np.array([v["mse"] for v in rows]).mean(axis=0) for arm,rows in arms.items()}
    original=np.array(pack["original"])
    stats={}
    for arm,mat in mse.items():
        metrics={"native":compare(mat.mean(0),original.mean(0)),
                 "cpu_seconds":float(np.median([r["seconds"] for r in arms[arm]]))}
        for base in ("mse","random","two_step","fixed_two"):
            metrics[base]=compare(mat.mean(0),mse[base].mean(0))
        metrics["h2_vs_two"]=compare(mat[1],mse["two_step"][1])
        metrics["h5_vs_two"]=compare(mat[-1],mse["two_step"][-1])
        stats[arm]=metrics
    out=path.with_name(path.stem.replace("method-pilot","method-stats")+".json")
    out.write_text(json.dumps(stats,indent=2))
    print(path.stem,len(arms["mse"]),[(k,round(v["two_step"][0]*100,2),round(v["native"][0]*100,2),round(v["cpu_seconds"],1)) for k,v in stats.items()])
