"""Compare per-example credit assignment to full propagation and matched placebos."""
from update_report import HERE, TASKS, SEEDS, get_rows, load, improvement
import json
import numpy as np


def summarize():
    all_stats={}
    lines={}
    for start in ("cold","warm"):
        lines[start]=[]
        for task,name in TASKS.items():
            base=load(f"separation-{start}-{task}.json")
            pack=load(f"writer-credit-{start}-{task}.json")
            assert base["ids"]==pack["ids"] and base["train_ids"]==pack["train_ids"]
            assert len(set(base["ids"])-set(base["train_ids"]))==48
            mats={**get_rows(base["results"]),**get_rows(pack["results"])}
            for i in range(len(SEEDS)):
                initial=base["results"]["two"][i]["initial"]
                assert all(np.array_equal(initial,rows[i]["initial"]) for rows in pack["results"].values())
            avg={k:v.mean(1) for k,v in mats.items()}
            stats={k:improvement(avg["credit"],avg[k]) for k in ("one","two","reader_only","permuted_credit")}
            initial=np.array([r["initial"] for r in pack["results"]["credit"]]).mean(1)
            stats["initial"]=improvement(avg["credit"],initial)
            stats["seeds_vs_two"]=(100*(1-avg["credit"].mean(1)/avg["two"].mean(1))).tolist()
            stats["gate"]=float(np.mean([r["strength_ratio"] for r in pack["results"]["credit"]]))
            stats["h5_vs_two"]=improvement(mats["credit"][:,-1],mats["two"][:,-1])
            all_stats[start+"-"+task]=stats
            fmt=lambda v:f"{v[0]:+.2f}% [{v[1]:+.2f}, {v[2]:+.2f}]"
            lines[start].append(f"| {name} | "+" | ".join(fmt(stats[k]) for k in ("one","two","reader_only","permuted_credit"))+f" | {stats['gate']:.3f} |")
    (HERE/"credit-results.json").write_text(json.dumps(all_stats,indent=2,allow_nan=False))
    table="| 任务 | 对一步 | 对普通两步 | 对完全截断 | 对打乱系数 | 平均放行系数 |\n|---|---:|---:|---:|---:|---:|"
    note=HERE.parent/"LeWM-下一帧可分性实验.md"
    doc=note.read_text(encoding="utf-8").split("\n## 回传对照")[0]
    section=r"""
## 回传对照：谁应为下一帧的错误负责？

普通两步训练中，下一帧损失可以通过两条路径下降：负责读取中间状态的预测器可以学得更准；负责写出中间状态的预测器也可能改变它写出的数值。第二条路径可能鼓励上一步偏离已观测的真实状态，以抵消读取端自己的误差。

这次保持普通两步训练的前向值与读取端的参数梯度，只改变下一帧损失穿过中间状态时传给写入端的梯度。令 \(g\) 为该样本从下一帧收到的梯度，\(e\) 为中间帧自身对原一步 MSE 的梯度，实际回传 \(\alpha g\)，其中

\[
\alpha=\arg\min_{0\le a\le1}\|e-ag\|^2
=\operatorname{clip}_{[0,1]}\frac{\langle e,g\rangle}{\|g\|^2}.
\]

若 \(g=0\) 则回传零。该规则只需在正常反向传播时计算两个内积。它保证单样本在中间表征处接收的额外训练方向与其真实标签的一阶改善相容；共享参数、其他样本和 AdamW 都会影响实际更新，理论没有保证整体模型误差下降。对照分别完全截断这条回传路径，以及在每批内循环错配同一组 \(\alpha\)；后者保留系数总量与分布。

本组复用上面 112 条训练、48 条评估轨迹、32 次更新及同种子初始预测。它属于在前面结果之后提出的探索性实验。按梯度相似度调节辅助信号已有先例；此处可以直接检验的设计是只在写入端与读取端的交界处逐样本分配梯度，读取端始终得到完整训练信号。[Du 等](https://arxiv.org/abs/1812.02224)
"""
    for start in ("cold","warm"):
        section+="\n**"+("动力学随机初始化" if start=="cold" else "从部署权重微调")+"**\n\n"+table+"\n"+"\n".join(lines[start])+"\n"
    extra=load("long-credit-cold-pusht.json")
    assert extra["steps"]==128 and extra["ids"]==load("writer-credit-cold-pusht.json")["ids"]
    scores={k:v.mean(1) for k,v in get_rows(extra["results"]).items()}
    for i in range(len(SEEDS)):
        assert all(np.array_equal(rows[i]["initial"],extra["results"]["two"][i]["initial"]) for rows in extra["results"].values())
    estimates={k:improvement(scores["credit"],scores[k]) for k in ("two","reader_only","permuted_credit")}
    all_stats["128-cold-pusht"]=estimates
    (HERE/"credit-results.json").write_text(json.dumps(all_stats,indent=2,allow_nan=False))
    section+="\n**PushT 延长至 128 次更新。** 沿用配对种子与数据，四组各自从相同的随机初始化训练。相对普通两步、完全截断和打乱系数的五步误差降幅分别为 "+"、".join(fmt(estimates[k]) for k in ("two","reader_only","permuted_credit"))+"。\n"
    print("extended",estimates)
    note.write_text(doc.rstrip()+"\n"+section,encoding="utf-8")
    print("\n".join(lines["cold"]+lines["warm"]))


if __name__=="__main__":
    summarize()
