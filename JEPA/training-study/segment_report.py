"""Verify paired comparisons and write the observed-goal supervision results."""
import numpy as np
from choice_report import HERE, TASKS, SEEDS, fmt, improvement, load, physical, ratio, table


def report():
    oracles, split_axes, heads, pooled, gains, pixels = [],[],[],[],[],[]
    for task,name in TASKS.items():
        oracle=load(f"segment-oracle-{task}.json")
        rel=oracle["arms"]
        regrets={k:np.asarray(v["top_regret"]) for k,v in rel.items()}
        oracles.append([name,f"{100*sum(oracle['captured'])/sum(oracle['total']):.1f}",
                        *[f"{regrets[k].mean():.3f}" for k in ("native","segment","mirror")],
                        fmt(improvement(regrets["segment"],regrets["mirror"]))])
        split_axes.append([name,f"{100*sum(oracle['variation'])/sum(oracle['movement']):.1f}",
                           *[fmt(improvement(regrets[k],regrets[k+"_mirror"])) for k in ("action","common")]])
        base=load(f"choice-boundary-{task}.json")
        s=load(f"segment-{task}.json")
        qs=load(f"two-goals-{task}.json")
        calibration=load(f"segment-gain-{task}.json")
        assert all(v["train"]==base["train"] and v["ids"]==base["ids"] for v in (s,qs,calibration))
        assert len(set(base["train"]))==112 and oracle["ids"]==base["ids"]["B"] and len(set(oracle["ids"]))==48
        val={k:[v[str(seed)] for seed in SEEDS] for k,v in {**s["arms"],**qs["arms"]}.items()}
        for seed,run in zip(SEEDS,val["two"]):
            previous=base["arms"]["two"][str(seed)]
            for part in ("A","B"):
                np.testing.assert_allclose(run["mse"][part],previous["mse"][part],atol=2e-6,rtol=3e-4)
            assert run["plans"]["groups"]==previous["plans"]["groups"]
            np.testing.assert_allclose(run["plans"]["cost"],previous["plans"]["cost"],atol=2e-6,rtol=3e-4)
        def regret(records):
            return np.mean([r["branches"]["top_regret"]["imagined"] for r in records],0)
        def mse(records,part):
            return np.mean([np.asarray(r["mse"][part]).mean(0) for r in records],0)
        for target,shuffled,neutral,title in (("segment","shuffle","size","只匹配代价差"),("goals","goals_shuffle","quartic","匹配两项代价")):
            current=val[target]
            heads.append([name,title,*[fmt(improvement(regret(current),regret(val[c]))) for c in ("two",shuffled,neutral)],
                          fmt(improvement(physical(task,current)["error"],physical(task,val["two"])["error"])),
                          fmt(improvement(mse(current,"A"),mse(val["two"],"A"))),
                          fmt(improvement(mse(current,"B"),mse(val["two"],"B")))])
            if target=="goals":
                pooled.append((name,improvement(regret(current),regret(val["two"]))[0],
                               improvement(physical(task,current)["error"],physical(task,val["two"])["error"])[0]))
        scaled=calibration["arms"]
        native=scaled["native"]
        np.testing.assert_allclose(regret([native]),regret([s["native"]]),atol=1e-8)
        values=calibration["gains"]
        gains.append([name,*[f"{values[k]:.4f}" for k in ("segment","mse","shuffle")],
                      *[f"{regret([scaled[k]]).mean():.3f}" for k in ("native","segment","mse","shuffle")]])
    rep=load("segment-validation-tworooms.json")
    source=load("two-goals-tworooms.json")
    initial=load("segment-tworooms.json")
    assert len(set(rep["validation_ids"]))==48 and min(rep["validation_ids"])>=1024
    replay=load("segment-validation-replay.json")
    assert replay["ids"]==rep["validation_ids"] and max(replay["pixels_error"])<1e-4
    checks=[]
    def top(split,arm):
        return np.mean([rep["arms"][arm][str(seed)][split]["top_regret"]["imagined"] for seed in SEEDS],0)
    for arm,label in (("two","普通两步"),("goals","匹配两项代价"),("goals_shuffle","方向错配"),("quartic","两个目标均取终点")):
        original=initial if arm=="two" else source
        for seed in SEEDS:
            v,w=(f["arms"][arm][str(seed)] for f in (rep,original))
            np.testing.assert_allclose(v["mse"]["B"],w["mse"]["B"],atol=2e-6,rtol=3e-4)
            np.testing.assert_allclose(v["branches"]["top_regret"]["imagined"],w["branches"]["top_regret"]["imagined"],rtol=0,atol=1e-8)
        checks.append([label,*[f"{top(s,arm).mean():.4f}" for s in ("branches","validation")],
                       *[fmt(improvement(top(s,arm),top(s,"two"))) for s in ("branches","validation")]])
    cold=load("choice-pixels-tworooms-117-48.json")
    assert len(set(cold["plans"]+cold["train"]+cold["test"]))==153
    for key in ("segment","size","shuffle","goals","goals_shuffle","quartic"):
        z=load(f"choice-pixels-{key}-tworooms-117-48.json")
        assert all(z[k]==cold[k] for k in ("train","test","plans"))
        cold["runs"][key]=z["runs"][key]
    def physical_cold(v):
        return physical("tworooms",[{"plans":{"groups":cold["plans"],"cost":v["cost"]}}])
    r0=physical_cold(cold["runs"]["two"])
    for key,label in (("one","一步"),("two","普通两步"),("segment","只匹配代价差"),("shuffle","代价差方向错配"),
                      ("size","仅按位移幅度加权"),("goals","匹配两项代价"),("goals_shuffle","两项目标方向错配"),("quartic","两个目标均取终点")):
        v=cold["runs"][key]
        assert v["encoder_change"]>0 and np.isfinite(v["cost"]).all()
        r=physical_cold(v)
        pixels.append([label,str(int(r["success"].sum()))+"/57",f"{r['error'].mean():.3f}",
                       fmt(improvement(r["error"],r0["error"])),f"{sum(v['mse'])/sum(v['copy']):.0f}",f"{v['rank']:.1f}"])
    comparison="，".join(f"{name} {effect:+.1f}%" for name,effect,_ in pooled)
    confirmation=improvement(top("validation","goals"),top("validation","two"))
    base_hits=int(r0["success"].sum())
    candidate_hits=int(physical_cold(cold["runs"]["goals"])["success"].sum())
    doc=[
        "# LeWM 训练实验 · 用一次真实位移的起点和终点监督预测",
        f"**结果。** 预测头训练三个种子平均后，匹配两个已观测目标的代价，相对普通两步训练的动作选择损失降幅分别为 {comparison}。正值表示真实选出的动作更接近目标。具体误差、对照和留出区间列于下表。",
        f"**独立复验与取舍。** 在新的 48 条 TwoRoom 轨迹和新抽取的备选动作上，损失降幅为 {fmt(confirmation)}%。从随机像素编码器开始短训，候选方法和普通两步训练分别成功 {candidate_hits}/57 和 {base_hits}/57 次。结合四项任务，现有结果支持继续研究哪些方向会造成物理损失，但不足以把这条训练规则定为跨任务主算法。",
        "## 训练规则",
        "沿日志动作，从真实中间图像编码 $z$ 到达下一图像编码 $y$。模型先预测中间状态，再用它预测终点 $p$。原规划器到目标 $g$ 的代价为 $C(p,g)=\\|p-g\\|^2$。同一条日志给出了两个可以精确计算的目标代价：真实终点到自身为零，到出发点为 $\\|y-z\\|^2$。令 $e=p-y, d=y-z$，两个代价的预测误差恰好是 $A=\\|e\\|^2$ 和 $B=\\|e\\|^2+2e^Td$。",
        "候选算法在原始一步损失之外，用 $A^2+B^2$ 监督两步预测，只需四帧和已有的动作。它有唯一的零点 $p=y$。如果只匹配两项代价之差，得到 $(e^Td)^2$，这个量会忽略所有与 $d$ 垂直的误差。两个目标的完整规则在 $d=0$ 时退化为四次方误差，保留对这些方向的监督。这里的位移是实际发生的图像变化在编码空间中的表示，单条轨迹无法区分动作、惯性和外界变化各自贡献了多少。",
        "为检验方向的独立价值，对每批辅助梯度作整体缩放，使其在预测终点处的范数等于普通两步 MSE；真实端点差 $d$ 作为停止梯度的几何参照。几何方向错配对照保留每个样本自己的 $\\|d\\|$，借用批内另一条样本的方向。完整规则的方向无关对照把两个目标都放到终点，对应四次方误差；只匹配差值的对照按每个样本的 $\\|d\\|^2$ 加权 MSE。所有训练使用相同更新数。原训练和评测入口保持兼容，实验使用独立小脚本。",
        "## 如果能准确修正这个方向，实际动作会改善多少",
        "每个任务 48 个留出起点。六条动作从同一状态执行；轮流用一条真实分支的终点作目标，模型从其余五条中选一条。选择损失是选中动作与这五条中最佳动作的真实终点误差之差，单位为各任务原有容差。最佳动作也可能无法达到目标。按每个起点先平均各目标，再在起点间求均值。",
        "知道真实终点时，可从预测中减去 $c=\\mathrm{proj}_d(e)$。镜像对照取 $c'=2\\mathrm{proj}_e(c)-c$；它与 $c$ 有相同长度、相同的 $e^Tc$，因此两种修正消除的当前平方误差逐例精确相等。第一列是沿真实位移的误差能量占全部终点误差能量的比例。最后一列是相对镜像的选择损失降幅，括号内为按完整起点配对重抽 5000 次的 95% 区间。",
        table(["任务","方向误差占比%","原始选择损失","沿位移修正","镜像修正","相对镜像降幅%"],oracles),
        "用同一起点的六个真实终点的均值划分两部分：均值相对出发点的共同位移，以及每个动作的终点相对均值的偏移。后者表明在此候选集合中哪些变化能区别动作。两部分分别与自己的等误差镜像比较。该诊断需要多次模拟器回放，只用于解释，训练仅用已执行的轨迹。",
        table(["任务","六动作间差异占真实位移能量%","修分支差异相对镜像降幅%","修共同位移相对镜像降幅%"],split_axes),
        "## 用可见历史和日志训练预测头",
        "四个原环境各取 112 条训练轨迹，每个方案从部署权重用相同的三个种子微调最后一层。每批 16、48 次更新。除上述物理分叉外，独立的五步计划回放使用 Reacher、PushT、Cube、TwoRoom 各 57、22、57、57 个起点。A/B 为两组留出轨迹上的五步平均潜变量 MSE，PushT 的两组来自同源演示的不同渲染。表内均为相对降幅（%），正值有利。区间先平均种子，再对起点配对重抽，未作多重比较校正。重复的普通两步训练已与上一轮逐轨迹预测和逐计划代价核对。",
        table(["任务","训练规则","选择损失对普通两步","对方向错配","对无方向对照","五步物理终点误差对两步","五步 MSE 对两步 A","五步 MSE 对两步 B"],heads),
        "## TwoRoom 独立复验",
        "初轮四项任务中，TwoRoom 的完整规则在相同起点上的选择损失出现正向变化。锁定损失、步数、三个种子和主指标后，从原数据集编号 1024 至 1535 的独立区段抽取另外 48 条轨迹，排除已用于本轮训练和比较的轨迹，重新抽取备选动作并执行原模拟器。两批评测使用同一训练方案；复验训练在原面板上的逐轨迹误差和选择损失已核对。按起点配对重抽，表内给出平均物理选择损失及相对普通两步的降幅。",
        table(["方法","初轮损失","新轨迹损失","初轮降幅%","新轨迹降幅%"],checks),
        f"单独把 48 条日志动作各执行 25 步，回放位置与档案真实位置的最大误差为 {max(replay['pixels_error']):.5f} 像素。物理选动作评分使用重新分叉后的真实终点。[独立复验脚本](training-study/segment_validation.py)",
        "## 单一运动倍率能否复现事后修正",
        "仅用训练集拟合一个非负标量。部署时把每一步的原预测改成“当前编码 + 倍率 × 原预测位移”。对于预测位移 $v$ 与实际位移 $d$，用真实运动方向拟合的倍率最小化 $\\sum(s v^Td-\\|d\\|^2)^2$；普通最小二乘拟合 $\\sum\\|sv-d\\|^2$。训练数据内闭式求解，方向错配沿用相同长度。这个检验给模型最简单的执行手段，只能纠正共同的幅度偏差。",
        table(["任务","位移方向倍率","最小二乘倍率","错配倍率","原选择损失","按位移方向","按最小二乘","按错配"],gains),
        "## TwoRoom 从像素随机初始化",
        "64 条训练轨迹、32 条验证和 57 个物理选动作起点互不重叠。每个方案使用相同种子 117、相同小批次和 SIGReg，从零训练原视觉编码器、动作编码器与预测器 48 次，每批 8 个窗口；从六条预先回放的计划中选一条。均匀随机选择的成功率为 26.0%。复制误差是直接用起始编码预测未来的误差。该规模用于检验早期训练，不能代表原论文完整训练或在线闭环规划。",
        table(["方法","物理成功数","平均终点误差","终点误差对两步降幅%","五步 MSE / 复制误差","编码有效秩"],pixels),
        "## 与已有工作的关系",
        "TD-JEPA 学习随时间距离变化的代价；Time-to-Goal 将学得的时间度量用于规划。本实验保留原有的欧氏规划代价，考察从原轨迹直接得出的两项精确代价能否给动力学预测器提供更好的梯度。它对应 ICLR skill 中把已有任务关系写入训练约束的模式。恒等式与完整训练收益需要分别验证。[TD-JEPA](https://arxiv.org/abs/2607.25337) · [Time-to-Goal](https://arxiv.org/abs/2611.05847) · [创新模式](iclr-research-patterns/SKILL.md)",
        "复核代码见[训练梯度](training-study/segment_supervision.py)、[等误差修正](training-study/segment_oracle.py)、[倍率拟合](training-study/segment_gain.py)、[训练对照](training-study/choice_boundary.py)、[像素训练](training-study/choice_pixels.py)与[统计汇总](training-study/segment_report.py)。"
    ]
    (HERE.parent/"LeWM-真实位移与目标代价实验.md").write_text("\n\n".join(doc)+"\n",encoding="utf-8")


if __name__=="__main__":
    report()
