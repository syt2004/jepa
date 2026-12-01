"""Compile outcomes of the separation-cost pilot, checking seeds, splits and initial predictions."""
import json
import numpy as np
from update_report import HERE, TASKS, SEEDS, load, get_rows, improvement


def report():
    tables={}
    result={}
    for start in ("cold","warm"):
        for normal in (False,True):
            lines=[]
            for task,name in TASKS.items():
                base=load(f"separation-{start}-{task}.json")
                data=load(f"separation-matched-{start}-{task}.json") if normal else base
                assert base["ids"]==data["ids"] and base["train_ids"]==data["train_ids"]
                assert len(set(base["train_ids"]))==112 and len(set(base["ids"])-set(base["train_ids"]))==48
                mats={**get_rows(base["results"]),**get_rows(data["results"])}
                for i,_ in enumerate(SEEDS):
                    init=base["results"]["one"][i]["initial"]
                    assert all(np.array_equal(init,row[i]["initial"]) for row in data["results"].values())
                errors={k:v.mean(1) for k,v in mats.items()}
                stats={k:improvement(errors["factual"],errors[k]) for k in ("one","two","shuffled","persistence")}
                initial=np.array([r["initial"] for r in data["results"]["factual"]]).mean(1)
                stats["initial"]=improvement(errors["factual"],initial)
                stats["per_seed_two"]=(100*(1-errors["factual"].mean(1)/errors["two"].mean(1))).tolist()
                stats["h5_vs_two"]=improvement(mats["factual"][:,-1],mats["two"][:,-1])
                stats["seconds"]=float(np.median([v["seconds"] for v in data["results"]["factual"]]))
                if normal:
                    ratios=np.array([v["strength_ratio"] for v in data["results"]["factual"]])
                    stats["median_raw_gradient_ratio"]=float(np.median(ratios))
                result[f"{start}-{normal}-{task}"]=stats
                def fmt(v):
                    return f"{v[0]:+.3f}% [{v[1]:+.3f}, {v[2]:+.3f}]"
                lines.append(f"| {name} | "+" | ".join(fmt(stats[k]) for k in ("one","two","shuffled","persistence"))+" |")
            tables[start,normal]="\n".join(lines)
    (HERE/"separation-results.json").write_text(json.dumps(result,indent=2,allow_nan=False))
    header="| 环境 | 相对一步训练 | 相对普通两步 | 相对错配未来 | 相对用当前帧定价 |\n|---|---:|---:|---:|---:|"
    note=HERE.parent/"LeWM-下一帧可分性实验.md"
    doc=note.read_text(encoding="utf-8").split("\n## 结果表")[0].rstrip()+"\n\n## 结果表\n"
    for (start,normal),rows in tables.items():
        title=("动力学随机初始化" if start=="cold" else "从部署权重微调")+("，输出梯度等强" if normal else "，原始损失")
        doc+=f"\n**{title}**\n\n{header}\n{rows}\n"
    note.write_text(doc,encoding="utf-8")
    print("\n".join(key+" "+str([round(val[k][0],3) for k in ("one","two","shuffled","persistence")]) for key,val in result.items()))


if __name__=="__main__":
    report()
