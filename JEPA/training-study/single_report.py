"""Report the precise scope of the one-outcome gradient identity and its actual training benefit."""
import numpy as np
from order_report import HERE,TASKS,load,change,values
from choice_report import table


def report():
    properties,head,control=[],[],[]
    for task,name in TASKS.items():
        plain=load(f"single-outcome-{task}.json")
        pair=load(f"single-centered-{task}.json")
        assert plain["train"]==pair["train"] and plain["ids"]==pair["ids"]
        for tag,r in pair["identity"].items():
            c=r["control_variates"]
            properties.append([name+(" 复验" if tag=="repeat" else ""),
                    *[f"{np.mean(c[k]['logged']):.3f}" for k in ("none","logs","oracle")],
                    change(c["logs"]["variance"],c["none"]["variance"]),
                    change(c["oracle"]["variance"],c["none"]["variance"])])
        a,b=plain["arms"],pair["arms"]
        for tag in plain["ids"]:
            label=name+("" if tag=="primary" else " 复验")
            path=("order",tag,"order")
            for s in a["two"]:
                np.testing.assert_allclose(a["two"][s]["order"][tag]["order"],b["two"][s]["order"][tag]["order"],rtol=2e-6)
            if tag=="primary":
                effect=("general","imagined","effect_error")
                current=values(b,"both",effect)
                head.append([label,*[change(current,values(b,k,effect)) for k in ("two","mean8","factual_centered","wrong_center")],
                           change(values(b,"both",("general","imagined","regret")),values(b,"two",("general","imagined","regret"))),
                           change(values(b,"both",("general","plan_error")),values(b,"two",("general","plan_error")))])
                control.append([label,*[change(values(a,"near",effect),values(a,k,effect)) for k in ("two","random","wrong","double","mean8")]])
    doc=[
        "## 单个实测终点能否监督动作差",
        r"固定一次可见历史 h 和目标编码器。写 $r_a=F_\theta(h,a)-y_a$、$J_a=\partial_\theta F_\theta(h,a)$。若 $a,b$ 在给定 h 后从同一分布独立抽取，目标是 $L=\frac14\mathbb E\|r_a-r_b\|^2$，则有 $\nabla L=\mathbb E[(J_a-J_b)^\top r_a]$。将平方展开并利用交换对称性即可证明。右边只需一个事实结果 $y_a$，另一动作只需一次模型查询。如果两条潜在轨迹共享未建模扰动，还需抽样对该扰动满足同样的条件。这个等式针对冻结或停止梯度的目标，不能直接覆盖在线目标编码器的全部梯度。",
        r"还可在条件期望里减去公共误差。给定 h，目标梯度为 $\mathrm{Cov}(J,r)$。若公共雅可比和公共残差估计为 $M,b$，使用 $(J-M)^\top(r-b)$ 的偏差恰为 $(\mathbb E[J]-M)^\top(\mathbb E[r]-b)$。这条乘积公式把可行性落到两个能检验的估计上。原日志的策略可能依赖历史和未观测状态，本实验只用相似历史近似条件抽样，没有把日志估计宣称为无偏。利用条件残差估计效应的统计思想已有先例。[Nie 与 Wager](https://arxiv.org/abs/1712.04912)",
        "四个原模拟器的六动作留出面板均保留真实终点。每个起点把六动作作离散均匀分布，显式核对最后一层完整梯度矩阵：分别拿每个动作作唯一有标签动作，再平均，与六个真实残差中心化后计算的梯度相同。下表只看日志中那个动作独自作标签时与六动作完整梯度的余弦，以及若均匀轮流选择单个标签时的估计方差。oracle 使用该起点的六个真实残差均值，训练不可用。",
        table(["任务","单标签余弦","用日志估计公共残差后","用真实公共残差后","日志估计的方差降幅%","真实公共残差的方差降幅%"],properties),
        "训练用每任务 112 条原轨迹，在真实历史相似、来源轨迹不同的训练窗口中选备选动作。先预测中间帧，再用这一状态计算事实及备选终点。实现为将事实残差作为停止梯度的向量，乘以事实与备选预测的差并求内积，普通单步和两步损失保留。扣除公共项的版本对 8 个备选预测头特征取均值，另外 8 个邻居估计公共残差。两组按近邻序号交错选取，源轨迹均被排除，邻居可能来自同一条其他轨迹。三个种子、同批次、各 48 次更新，训练部署最后一层，推理走原 LeWM。",
        table(["任务","两项均扣后六动作误差对普通两步降幅%","对仅扣预测头特征均值%","对仅扣残差均值%","对错配公共残差%","六动作选择损失对两步%","五步物理误差对两步%"],head),
        "另以每次只查询一个近邻备选动作比较抽样和额外更新量。对照依次为普通两步、其他轨迹随机动作、错配事实残差、双倍事实两步损失、取八个近邻备选特征均值。",
        table(["任务","单备选六动作误差对两步降幅%","对随机备选%","对错配残差%","对双倍事实权重%","对八备选均值%"],control),
        "[单结果梯度与原始训练实验](training-study/single_outcome.py)。",
    ]
    return doc
