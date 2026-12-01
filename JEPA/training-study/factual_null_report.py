"""Compare factual-equivalent updates on held-out six-action simulator forks."""
import numpy as np
from choice_report import HERE,TASKS,SEEDS,fmt,improvement,load,table


def write():
    signs,checks,results,frontier,exact,decisions=[],[],[],[],[],[]
    artifacts=[]
    for task,name in TASKS.items():
        x=load(f"action-moment-{task}.json")
        y=load(f"factual-null-{task}.json")
        assert x["ids"]["primary"]==y["ids"] and len(set(y["ids"]))==48
        def series(arm,*keys):
            def pick(seed):
                v=y["splits"][str(seed)]["arms"][arm]
                for k in keys:
                    v=v[k]
                return v
            return np.asarray([pick(s) for s in SEEDS])
        estimates,oracle=[],[]
        for seed in SEEDS:
            s,t=[d["splits"][str(seed)] for d in (x,y)]
            assert s["fit"]==t["fit"] and s["calibrate"]==t["calibrate"]
            assert len(set(t["fit"]+t["calibrate"]+y["ids"]))==160
            a=s["arms"]["moment"]
            b=a["tests"]["primary"]
            estimates.append(a["log_alpha"])
            oracle.append(sum(b["dot"])/sum(b["movement"]))
        signed=lambda v:" / ".join(f"{a:+.2f}" for a in v)
        signs.append([name,signed(estimates),signed(oracle)])
        maxgap=max(series(k,j).max() for k in ("protected","mirror","shuffled") for j in ("single_max","two_max"))
        norms=series("protected","parameter_norm")
        for k in ("mirror","shuffled"):
            np.testing.assert_allclose(norms,series(k,"parameter_norm"),rtol=1e-5,atol=1e-7)
        checks.append([name,str(len(y["ids"])),
                       f"{maxgap:.2g}",*[f"{v:.1f}%" for v in 100*series("protected","fork_change")]])
        def gap(k,ref,*keys):
            return fmt(improvement(series(k,"scores",*keys),series(ref,"scores",*keys)))
        primary=("imagined","effect_error")
        results.append([name,*[gap("protected",ref,*primary) for ref in ("ordinary","mirror","shuffled")],
                        gap("protected","ordinary","imagined","regret"),gap("protected","ordinary","plan_error")])
        curve=load(f"factual-frontier-{task}.json")
        assert curve["ids"]==y["ids"]
        z=[curve["splits"][str(s)] for s in SEEDS]
        for seed,r in zip(SEEDS,z):
            assert r["fit"]==y["splits"][str(seed)]["fit"]
            for scale in ("1","4"):
                a=r["arms"]["exact"+scale]
                m=r["arms"]["mirror"+scale]
                np.testing.assert_allclose(a["parameter_norm"],m["parameter_norm"],rtol=1e-5)
                np.testing.assert_allclose(a["fork_change"],r["curve"][scale],atol=1e-6)
            np.testing.assert_allclose(r["arms"]["ordinary"]["scores"]["imagined"]["effect_error"],
                y["splits"][str(seed)]["arms"]["ordinary"]["scores"]["imagined"]["effect_error"],rtol=1e-6)
        gains=[100*(1-np.mean([v["curve"][k] for v in z])) for k in ("1","4","16")]
        assert gains[0]<=gains[1]<=gains[2]
        half=" / ".join("不可达" if r["half"] is None else f"{r['half']:.2f}" for r in z)
        frontier.append([name,*[f"{v:.1f}%" for v in gains],half])
        def compare(arm,control,*path):
            def get(r,k):
                a=r["arms"][k]["scores"]
                for field in path:
                    a=a[field]
                return a
            return fmt(improvement(np.array([get(r,arm) for r in z]),np.array([get(r,control) for r in z])))
        exact.append([name,compare("exact1","ordinary",*primary),compare("exact4","ordinary",*primary),
            compare("exact4","mirror4",*primary),compare("exact4","ordinary","imagined","regret"),
            compare("exact4","ordinary","plan_error")])
        regret=lambda k:np.array([r["arms"][k]["scores"]["imagined"]["regret"] for r in z])
        changes=(regret("exact4")!=regret("ordinary")).sum(1)
        native=np.asarray(curve["ref"]["imagined"]["regret"])
        decisions.append([name," / ".join(map(str,changes)),compare("exact4","mirror4","imagined","regret"),
                          fmt(improvement(regret("exact4"),native))])
        artifacts.extend(f"[{task} {key}](training-study/{stem}-{task}.json)" for key,stem in (("校准","action-moment"),("干预","factual-null"),("预算边界","factual-frontier")))
    doc=[
        "# LeWM · 保持日志预测一致，能否选出更好的动力学更新？",
        "**Reacher 渲染复核。** 本报告的分叉使用原模拟器外观。保持起点和动作相同，仅替换档案图像与重渲染图像，单标签步长已可反号。判断日志更新的有效性应同时查看档案匹配后的动作分叉复验。[配对复核与原始数据](LeWM-固定动作与起点条件训练实验.md)",
        "保持训练窗口预测一致后，抑制更新对未执行动作的影响，在四倍预算下让 Reacher 留出动作差误差下降 0.27%，让 TwoRoom 上升 1.24%。PushT 的六动作物理选择损失下降 1.17%，三次划分中每次仅有 2/48 个起点的损失改变。现有结果支持区分事实拟合与动作外推，尚未支持把统一抑制外推作为 LeWM 的训练规则。",
        "## 实验问题",
        "同一组日志可以支持多个动力学更新。我们要求各候选在训练窗口每一步给出相同的潜变量预测，再用真正执行过的不同动作判断哪些更新更好。主指标为 48 个留出起点上，六个候选动作各自相对候选均值的预测误差。另比较选动作的物理损失与五步物理终点误差。",
        "## 为什么要固定日志预测",
        r"先用每任务 80 条轨迹拟合一次输出层更新，另用 32 条估计步长。对事实终点残差和输出层特征，分别扣除历史能预测的部分，检验它们与当前动作中超出历史预测部分的协方差。每个拟合窗口的条件均值由其他轨迹估计。沿同一个参数方向，在校准日志上最能减少矩误差的步长，与在真实分叉上最能减少动作差误差的步长可以异号。表中为固定初始中间状态的线性读出，评估分叉所得步长只用于诊断。三个数字是相同 112 条轨迹的三次划分，测试起点完全相同。矩条件的理论背景见 [Muandet 等](https://proceedings.mlr.press/v124/muandet20a.html)。",
        table(["任务","独立日志建议步长","真实分叉事后最佳步长"],signs),
        "## 固定算法与可反驳的预测",
        r"先对同一批日志的两步事实终点做带岭惩罚的输出层最小二乘，得到普通更新 D，在 32 条校准轨迹上确定其幅度。设 H 的各行收集训练窗口真实历史上的隐藏特征，以及普通更新后递推中间状态对应的隐藏特征。任何满足 $HV=0$ 的额外更新 V 都保留这些输出。由于写入的中间预测相同，读取中间状态时的输入特征也相同，因而两步预测仍然相同。该等式针对冻结编码器、预测器主干与偏置时的最后一层。",
        r"对每个训练窗口，从其他训练轨迹抽取两个备选动作，只调用预测器。令 C 的每一行为备选与日志动作在同一预测中间状态上的输出层特征之差。选择 V 使 $‖C(D+V)‖_F^2+λ‖V‖_F^2$ 最小，同时要求 $HV=0$。用 H 的零空间投影做岭回归，并把 V 的范数上限设为 D 的范数。实际代码先求岭回归、再按比例截短，这在上限触发时只保证沿该解方向减小目标。推理只需原输出层。镜像对照改用 −V，错配对照打乱该起点需要抵消的修正，再匹配 V 的范数。三者在训练窗口产生相同的预测，整个参数更新的范数也一致。",
        "## 操作核验",
        "下表给出三次划分及三个干预中最大的事实输出逐坐标绝对差。末三列为保护动作差后剩余的训练分叉变化能量占普通更新的比例，衡量实验是否实际操纵了指定变量。",
        table(["任务","测试起点","事实输出最大差","划分 117","划分 941","划分 2027"],checks),
        "## 留出轨迹结果",
        "正数表示保护动作差的一侧误差更低。先在三次训练划分上按起点取均值，再按留出起点配对重抽 5000 次。区间不包含训练划分的不确定性，多个对照未作多重性校正。五步物理指标来自各任务单独的计划集合。",
        table(["任务","六动作差误差对普通更新降幅%","对镜像%","对错配%","六动作物理选择损失对普通%","五步物理终点误差对普通%"],results),
        "## 最小代价与精确预算对照",
        r"再检验前述结论是否只是岭惩罚或截短太保守。对零空间内的特征差做奇异值分解，给定 $‖V‖_F ≤ c‖D‖_F$，用一个非负拉格朗日乘子精确求最小平方漂移，采用相对阈值 $10^{-9}$ 的数值秩。下表为两条未标注训练备选上的漂移能量最大可降低多少，三次训练划分取平均。最右列给出让能量减半所需的最小额外更新范数与普通更新范数的比例。它只约束此训练子问题，与真实误差能降低多少要分别检验。",
        table(["任务","预算 1 倍最大降幅","预算 4 倍最大降幅","预算 16 倍最大降幅","减半所需倍数，各划分"],frontier),
        "用同一 48 个留出起点重测预算 1 和 4 的精确解。镜像在参数范数和事实轨迹预测上匹配。",
        table(["任务","1 倍六动作误差对普通降幅%","4 倍对普通%","4 倍对镜像%","4 倍物理选择损失对普通%","4 倍五步物理误差对普通%"],exact),
        "同样检查物理选择收益来自多少留出起点，并与输出层更新前的部署模型比较。每个起点的损失是以其他分叉终点作目标时的平均物理超额距离，选择变化但物理损失相同的情况不计数。",
        table(["任务","六动作物理损失变化的起点数 / 48，各划分","对镜像损失降幅%","对原部署模型损失降幅%"],decisions),
        "## 原创性与范围",
        "这项实验对应 ICLR skill 的第一类模式，将事实拟合固定后单独干预动作响应。零空间保护已有 AlphaEdit 等先例。近期反事实 JEPA 也研究过利用实测终点与模型动作差推断替代结果。本实验可归于 LeWM 的具体命题是，一个参数更新在多个事实前缀下完全等价时，能否仅凭未标注动作选择其更好的延拓。各任务收益与对照决定该命题能否成为训练方法。[AlphaEdit](https://proceedings.iclr.cc/paper_files/paper/2025/hash/29c8c615b3187ee995029284702d3f43-Abstract-Conference.html) · [Counterfactual World Models](https://arxiv.org/abs/2611.24778)",
        "[拟合与校准](training-study/action_moment.py) · [固定日志预测的干预](training-study/factual_null.py) · [统计脚本](training-study/factual_null_report.py)",
        " · ".join(artifacts),
    ]
    (HERE.parent/"LeWM-等日志预测的动作更新实验.md").write_text("\n\n".join(doc)+"\n",encoding="utf-8")


if __name__=="__main__":
    write()
