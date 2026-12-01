"""Document the main candidate, its exact scope, and all physical counterchecks."""
import numpy as np
from switch_report import table
from update_report import HERE,TASKS,SEEDS,load,improvement,label


def report(seed=117):
    primary,alternative,shared,transfer,cold=[],[],[],[],[]
    panelnames={"primary":"共同后续动作","confirmation":"共同后续动作，新起点","fork_natural":"即时，原动作菜单",
                "fork_shared":"即时，共享动作菜单","fork_external":"即时，其他起点"}
    for t,title in TASKS.items():
        d=load(f"anchored-radius-{t}.json")
        tr=load(f"common-origin-{t}.json")
        assert d["ids"]==tr["ids"]
        for s in SEEDS:
            for tag in ("train","cal"):
                assert d["splits"][str(s)][tag]==tr["splits"][str(s)][tag]
        def compare(data,n,a,b,metric="regret"):
            def vals(k):
                return np.asarray([data["splits"][str(s)]["arms"][k][n][metric] for s in SEEDS])
            return label(improvement(vals(a),vals(b)))
        for n,ids in d["ids"].items():
            shared.append([title,panelnames[n],len(ids),compare(d,n,"learned","native"),compare(d,n,"joint","vector"),compare(tr,n,"origin","mean_error")])
            if n in ("primary","confirmation"):
                avg=lambda k:np.mean([v["arms"][k][n]["regret"] for v in d["splits"].values()])
                primary.append([title+(" 新起点" if n!="primary" else ""),f"{avg('native'):.4f} → {avg('learned'):.4f}",compare(d,n,"learned","native"),
                                compare(d,n,"joint","vector"),compare(d,n,"learned","native","radius_error")])
                alternative.append([title+(" 新起点" if n!="primary" else ""),*[compare(d,n,"learned",k) for k in ("size","risk","wrong")],
                                    compare(d,n,"observed","native")])
        trans=load(f"radius-transfer-{t}.json")
        assert trans["ids"]==d["ids"]["fork_natural"]
        for k,a in trans["directions"].items():
            arr=lambda field:np.asarray(a[field])
            train=100*arr("fit_error").mean()/max(arr("fit_energy").mean(),1e-30)
            transfer.append([title,"日志菜单→共享菜单" if k=="0" else "共享菜单→日志菜单",f"{train:.3g}%",
                             label(improvement(arr("after"),arr("before"))),label(improvement(arr("moved"),arr("base"))),
                             label(improvement(arr("ridge_loss"),arr("base")))])
    for t in ("reacher","tworooms"):
        models={k:load(f"radius-pixels-{t}-{seed}-{k}.json") for k in ("radius","ordinary","wrong")}
        out=models["radius"]
        for r in models.values():
            assert r["steps"]==24 and r["encoder_delta"]>0 and r["train"]==out["train"]
            assert r["branch"]["ids"]==out["branch"]["ids"] and not set(r["train"])&set(r["branch"]["ids"])
        def comp(a,k,b,j):
            return label(improvement(np.asarray(models[a]["branch"][k]),np.asarray(models[b]["branch"][j])))
        cold.append([TASKS[t],len(out["branch"]["ids"]),comp("radius","radial_regret","ordinary","regret"),
                     comp("radius","regret","ordinary","regret"),comp("radius","radial_regret","radius","regret"),
                     comp("radius","radial_regret","wrong","radial_regret")])
    body=[
        "# LeWM 能否从一条动作日志学到规划需要的第二个量",
        "## 洞见与固定算法",
        "LeWM 用一个预测终点回答关于所有目标的距离问题。若一段动作可能到达多个位置，预测平均终点再求平方距离，会漏掉这些位置的分散程度。即使系统确定，有限模型对运动幅度的估计也可能有系统误差。这两种原因在单次日志里不能直接区分。[LeWM 原文](https://arxiv.org/abs/2603.19312)",
        "取 o 为最后一个真实观测的编码，p 为候选动作的预测终点，Y 为日志里的实际终点。网络继续预测 p，并从同一个隐藏层读出一个有正有负的标量 b，用一条真实日志即可监督：b 的标签是 ‖Y−o‖²−‖p−o‖²。部署时按 ‖p−g‖²+b 对动作排序。这样把预测运动方向和估计移动幅度分开。训练标签停止梯度，调用端仍然传入原来的图像、动作、目标。实验代码统一使用按坐标平均的平方距离。",
        "将平方展开，对任一固定目标 g，有 E‖Y−g‖² = E‖Y−o‖² − 2(EY−o)ᵀ(g−o) + ‖g−o‖²，期望以观测历史和动作计划为条件。若 p 等于条件均值，b 的条件期望就是条件协方差的迹。一般情况下 b 可以为负，换目标后仍会留下与 p−EY 有关的方向误差。同一动作加同一个 b，严格保留“两动作的代价差随目标切换而改变多少”。因此该方法只能挽回与目标无关的动作偏好错误。",
        "最小反例：从 0 出发，动作 A 以相同概率到 −1 或 +1，动作 B 总在 0。两个动作预测平均终点均为 0，对目标 0 的期望平方代价分别是 1 和 0。这说明一个条件均值会丢什么，不说明部署的四个任务都有不可约随机性。",
        "## 训练和能推翻解释的对照",
        "四个原始任务沿用部署编码器。每个划分按轨迹选 80 条训练、32 条校准，三个划分种子。第一轮冻结终点模型，拟合一个线性标量读出；第二轮先用同一批轨迹更新普通向量终点读出，再学习对应的标量。校准不读取模拟器评分。测试时在每个起点重放备选动作，以其他分支达到的状态为目标，排除生成目标的动作。物理误选损失等于所选动作的目标距离减去可选动作中的最小距离。表中是相对损失降幅及按起点配对自举的 95% 描述性区间，正值为改善。三个划分共用同一批测试起点，区间不覆盖训练随机性或多重比较。",
        "绝对误选损失采用各任务已有容差单位。Reacher 每单位为最大关节角误差 0.05 弧度，Cube 为物块位置误差 4 厘米，TwoRoom 为位置误差 16 单位。PushT 取平移差除以 20 与角度差除以 π/9 两者中的较大值。",
        table(["任务","原模型 → 加标量的绝对误选损失","加标量对原模型","先训练普通终点后再加标量","动作间移动幅度误差对原模型"],primary),
        "机制与终点表现有两处值得一起看。Reacher 的物理误选在初筛中下降，所学标量对各动作真实幅度差的均方误差反而上升 7.9%。TwoRoom 的幅度差误差在主面板下降 33.6%，在另一批即时分支起点下降 23.6%，但在后一批起点物理误选损失增加 1.8%。改善代理量和改善真实动作选择是两项独立的实验结果。",
        "下表检验只重标预测位移大小、学习普通预测误差平方、打乱标签三个替代解释。最后一列在测试时用实际到达位置算出精确的移动幅度修正，是只用于诊断的干预；精确修正潜空间幅度也未必改善物理选择。",
        table(["任务","标量对全局位移缩放","对平方误差预测","对错配标签","真实幅度替换对原模型"],alternative),
        "## 换动作菜单与起点",
        "另一个实现用两个连续日志前缀拟合一个历史相关的共同平移 t。终点 pₐ 都加上同一 t，可改变动作间的固定偏好，并严格保留任意两目标之间的偏好变化。对两个动作而言，额外的动作代价差等于 2(pₐ−pᵦ)ᵀt。用两段真实前缀相对起点的移动幅度差学习 t；同一历史平均预测误差的向量回归是它的简单对照。下表同时给出主方法与这个更强结构假设的留出结果。带不同菜单的同一起点不能计作独立重复。",
        table(["任务","测试条件","起点数","标量对原模型","标量对已更新的向量读出¹","共同平移对平均残差平移"],shared),
        "¹ 两边都先做相同的向量读出更新，只有处理组额外学习标量。",
        "有限菜单还存在一个辨识问题。若 k 个预测终点仿射独立且 k≤潜空间维数+1，任意 k 个标量修正均可由某个共同平移在动作差上精确实现。我们在同一批起点上，用一个动作菜单的真实幅度拟合最小范数平移，再换到另一个菜单，剔除重复动作和相应目标。跨菜单的物理结果才检验这种解释能否外推。负数只反驳本次最小范数外推。",
        "稳定性对照只在源菜单内轮流留出一个动作，选择五档岭惩罚或零平移，再在目标菜单计算物理误选。该对照可减小精确插值带来的外推误差。",
        table(["任务","动作更换方向","训练菜单的相对残差能量","新菜单的幅度误差降幅","新菜单的物理误选降幅","源菜单选惩罚后的物理误选降幅"],transfer),
        "## 直接从像素训练",
        f"选初筛中标量有较大正向结果的 Reacher 与 TwoRoom。端到端模型随机初始化，原始图像 64 条训练轨迹，批量 8，24 次更新，种子 {seed}。基线和处理组的初始主干、样本、优化器、普通一步及两步损失均相同。处理组附加零初始化的一个线性标量输出，用真实位移的批平均平方归一化标量损失。错配条件在批内轮换标量标签。测试使用与训练轨迹分离的固定物理分支。关闭标量只移除规划时的额外代价，主干保留该次训练得到的参数。单种子短训练只能判断是否出现值得重复的迹象。",
        table(["任务","测试起点","完整方法对普通训练","关闭标量后对普通训练","同一模型开启对关闭","真实对错配标签"],cold),
        "## 原创性与当前判断",
        "预期代价与概率动力学已有文献。从代数看，把终点相对起点的位移及其平方长度组成一个特征向量，也可视为 successor features 在线性终点代价下的特例。这里检验的具体想法是：LeWM 在训练时只用一条真实轨迹，能否单独学出动作对所有目标共有的代价误差，同时原样保留目标变化带来的动作偏好差。ICLR skill 对应“把任务关系写入模型”与“从反常现象定位机制”。全量 LeWM 训练和官方闭环成功率复现尚未进行；不同起点和普通终点训练的结果限制了可主张的范围。[Successor Features](https://proceedings.neurips.cc/paper/2017/hash/350db081a661525235354dd3e19b8c05-Abstract.html) · [PETS](https://proceedings.neurips.cc/paper/2018/hash/3de568f8597b94bda53149c7d7f5958c-Abstract.html)",
        "[标量训练](training-study/anchored_radius.py) · [共同平移](training-study/common_origin.py) · [跨菜单验证](training-study/radius_transfer.py) · [从头像素训练](training-study/radius_pixels.py) · [方向筛选与轨迹配对对照](LeWM-动作偏好与轨迹配对训练.md)",
    ]
    (HERE.parent/"LeWM-动作移动幅度与规划误选.md").write_text("\n\n".join(body)+"\n",encoding="utf-8")
    print(primary,cold,sep="\n")


if __name__=="__main__":
    report()
