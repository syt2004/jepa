"""Can predictive deviations from the image target be identified and retained during training?"""
import numpy as np
from choice_report import HERE,TASKS,SEEDS,table,fmt,ratio
from order_report import load,change,values
from motion_train import choose


def report():
    decisions=[]
    basis,calibration,trained,velocity,angles,cold,hybrid,teach,attrib,scale_rows,memory=[],[],[],[],[],[],[],[],[],[],[]
    for task,name in TASKS.items():
        primary=load(f"useful-residual-audit-{task}.json")
        cal=load(f"useful-residual-cal-{task}.json")
        run=load(f"useful-residual-train-{task}.json")
        amp=load(f"order-gain-{task}.json")
        direction=load(f"response-angle-{task}.json")
        scalar=load(f"order-scale-{task}.json")
        token=load(f"order-memory-{task}.json")
        assert scalar["train"]==run["train"] and scalar["ids"]==run["test"]
        assert direction["train"]==run["train"]
        assert run["train"]==primary["train"] and set(cal["fit"]+cal["tune"])==set(run["train"])
        assert not set(cal["fit"])&set(cal["tune"]) and run["test"]==primary["test"]
        for tag,rows in primary["order"].items():
            name2=name if tag=="primary" else name+" 复验"
            replay=load(f"order-decision-{tag}-{task}.json")
            assert replay["ids"]==run["test"][tag]
            arms=replay["arms"]
            original=arms["model_model"]
            actual=arms["real_real"]
            gain=np.array(original["regret"])-actual["regret"]
            point,low,high=ratio(gain,np.ones_like(gain))/100
            decisions.append([name2,str(len(gain)),str(len(gain)-sum(replay["physically_tied"])),
                str(np.count_nonzero(np.array(original["choice"])!=actual["choice"])),
                *[f"{np.mean(arms[k]['regret']):.4f}" for k in ("model_model","real_model","model_real","real_real")],
                f"{point:+.4f} [{low:+.4f}, {high:+.4f}]"])
            assert amp["test"][tag]["ids"]==run["test"][tag]
            q=amp["test"][tag]["sources"]
            angles.append([name2,f"{amp['calibration']['observed']:.2f} / {amp['calibration']['imagined']:.2f}",
                           *[change(q["observed"][k],q["imagined"][k]) for k in ("raw","adjusted","direction_only")]])
            hybrids=amp["test"][tag]["hybrid"]
            branch=direction["branches"].get(tag)
            hybrid.append([name2,*[change(hybrids[k],q["imagined"]["raw"]) for k in ("true_direction","true_magnitude")],
                  *[change(branch[k]["effect"],branch["native"]["effect"]) if branch else "—" for k in ("true_direction","true_magnitude")]])
            initial,final=np.array(q["imagined"]["raw"]),np.array(q["observed"]["raw"])
            one,two=np.array(hybrids["true_direction"]),np.array(hybrids["true_magnitude"])
            direction_gain=.5*(initial-one+two-final)
            length_gain=.5*(initial-two+one-final)
            np.testing.assert_allclose(direction_gain+length_gain,initial-final,rtol=1e-9,atol=1e-9)
            attrib.append([name2,fmt(ratio(direction_gain,initial)),fmt(ratio(length_gain,initial))])
            da=direction["arms"]
            teach.append([name2,change(values(da,"angle",("order",tag,"order")),values(da,"two",("order",tag,"order"))),
                *[change(values(da,"angle",("general","imagined","effect_error")),values(da,k,("general","imagined","effect_error"))) if tag=="primary" else "—" for k in ("two","full","radius","wrong")]])
            basis.append([name2,str(primary["spectrum"]["rank"]),
                          *[change(rows["negative"][metric],rows[k][metric]) for metric,k in
                            (("mse","observed"),("order","observed"),("order","imagined"),("order","uniform"),("order","random"))]])
            r=cal["order"][tag]
            calibration.append([name2,f"{cal['steps']['negative']:g} / {cal['steps']['uniform']:g}",
                        change(r["small_negative"]["mse"],r["observed"]["mse"]),
                        change(r["cal_negative"]["mse"],r["observed"]["mse"]),
                        change(r["cal_negative"]["mse"],r["cal_uniform"]["mse"]),
                        change(r["cal_negative"]["order"],r["observed"]["order"])])
            a=run["arms"]
            se=token["panels"][tag]["scores"]
            assert token["panels"][tag]["ids"]==run["test"][tag]
            memory.append([name2,f"{token['fit']['observed']:.2f} / {token['fit']['imagined']:.2f}",
                change(se["observed_neutral"]["order"],se["observed_native"]["order"]),
                change(se["observed_fit"]["order"],se["observed_native"]["order"]),
                change(se["imagined_fit"]["order"],se["imagined_native"]["order"]),
                change(token["general"]["fit"]["plan_error"],token["general"]["native"]["plan_error"]) if tag=="primary" else "—"])
            sr=scalar["arms"]
            order=lambda k,stage:sr[k]["order"][tag][stage]["order"]
            scale_rows.append([name2,f"{scalar['gains']['simple']:.2f} / {scalar['gains']['adjusted']:.2f}",
                change(order("adjusted","end_only"),order("native","native")),
                change(order("adjusted","rollout"),order("native","native")),
                change(order("adjusted","rollout"),order("simple","rollout")),
                change(sr["adjusted"]["general"]["plan_error"],sr["native"]["general"]["plan_error"]) if tag=="primary" else "—"])
            metric=("order",tag,"order")
            cols=[change(values(a,"negative",metric),values(a,k,metric)) for k in ("two","uniform","random","opposite")]
            general=("general","imagined","effect_error")
            physical=("general","plan_error")
            trained.append([name2,*cols,*[change(values(a,"negative",v),values(a,"two",v)) if tag=="primary" else "—" for v in (general,physical)]])
    v=load("order-velocity-reacher.json")
    for tag,r in v["test"].items():
        assert not set(v["train"])&set(r["ids"])
        d=r["velocity_mse"]
        out=r["outcomes"]
        velocity.append(["Reacher"+("" if tag=="primary" else " 复验"),
             change(d["image_error"],d["image"]),change(d["history_action"],d["image"]),
             change(out["velocity"]["order"],out["observed"]["order"]),
             change(out["without_velocity"]["order"],out["imagined"]["order"])])
    coldpack={k:load(f"motion-pixel-tworooms-941-48-spectrum-{k}.json") for k in ("two","negative","uniform","random","opposite")}
    base=coldpack["two"]
    phys=load("transition-physics-tworooms.json")
    for key,title in (("two","普通两步"),("negative","放开负特征方向"),("uniform","等梯度范数"),("random","随机同维子空间"),("opposite","相反谱端")):
        r=coldpack[key]
        assert all(r[k]==base[k] for k in ("train","test","plans")) and r["plans"]==phys["groups"]
        assert r["order"]["ids"]==base["order"]["ids"] and not set(r["order"]["ids"])&set(r["train"])
        success,error=[choose(r["scores"]["cost"],np.array(phys[k]))[0] for k in ("success","error")]
        cold.append([title,str(int(np.median(r["ranks"]))),f"{success.sum():g}/57",f"{error.mean():.3f}",
                     change(r["order"]["rollout"]["distance"],base["order"]["rollout"]["distance"]),
                     change(r["branch"]["regret"],base["branch"]["regret"])])
    repeated=[]
    metrics={k:{"success":[],"error":[],"regret":[]} for k in ("two","negative","random")}
    for seed in SEEDS:
        row=[str(seed)]
        for k in metrics:
            r=load(f"motion-pixel-tworooms-{seed}-48-spectrum-{k}.json")
            assert all(r[x]==base[x] for x in ("train","test","plans"))
            assert r["branch"]["ids"]==base["branch"]["ids"]
            for metric in ("success","error"):
                values_=choose(r["scores"]["cost"],np.array(phys[metric]))[0]
                metrics[k][metric].append(values_)
            reg=np.array(r["branch"]["regret"])
            metrics[k]["regret"].append(reg)
            row.append(f"{metrics[k]['success'][-1].sum():g}/57 · {metrics[k]['error'][-1].mean():.3f} · {reg.mean():.3f}")
        repeated.append(row)
    comparisons=[]
    for k in ("two","random"):
        gains=np.asarray(metrics["negative"]["success"])-np.asarray(metrics[k]["success"])
        comparisons.append(["普通两步" if k=="two" else "同秩随机",
                   fmt(ratio(gains.mean(0),np.ones(gains.shape[1]))),
                   change(metrics["negative"]["error"],metrics[k]["error"]),change(metrics["negative"]["regret"],metrics[k]["regret"])])
    doc=[
        "# LeWM · 哪些偏离真实图像的预测误差应该保留？",
        "## 可复验的矛盾",
        "在 Reacher 的同一真实起点，将两个连续动作块分别按 AB 和 BA 执行。模型预测出中间状态后，用真实中间图像编码替换它，再继续预测。两组互不重叠的 48 个起点上，两个终点的平均平方误差分别下降 50.63% 和 48.46%，但两终点之差的误差分别上升 119.95% 和 57.11%。PushT 同样操作则同时改善两者。正负方向按任务变化。完整模拟器回放、原始物理间距和置信区间见[动作顺序实验](LeWM-真实中间帧与动作顺序实验.md)。",
        "为排除单纯的尺度变化，分别给真实中间帧与预测中间帧的顺序响应拟合一个非负倍率。全局倍率在各任务初始面板上拟合，锁定后用于独立面板。逐起点的最佳倍率用到了该起点的真实后果，是检验方向的事后下界。表中正值表示真实中间帧的误差更低。",
        table(["任务","真中间帧 / 预测中间帧倍率","原始顺序误差降幅%","两者都校准后的降幅%","两者均取逐起点最佳倍率后的降幅%"],angles),
        "另做不需要未来真值选倍率的交换实验。用真帧读出的方向配预测帧读出的长度，再反过来，用预测帧的方向配真帧的长度。以下均对原始预测帧结果计算误差降幅。六动作实验保持终点组的均值不变，将去均值后的六个响应作为一个整体，分别交换其方向与总长度。两种面板衡量不同的动作关系。",
        table(["任务","两顺序只换方向%","两顺序只换长度%","六动作只换方向%","六动作只换长度%"],hybrid),
        "将先换方向与先换长度两条替换顺序的边际收益取平均，得到整次真帧替换的精确加法分解。两列之和等于完整替换相对原顺序误差的降幅，负值表示该分量使误差上升。区间分别按起点重抽。",
        table(["任务","方向对完整替换的贡献（百分点）","长度对完整替换的贡献（百分点）"],attrib),
        r"把目标选在事实轨迹的下一段动作之后，即时刻 25，而两个候选都停在时刻 20。每个起点重放两种顺序，用原模拟器验证两终点间的物理距离，另渲染目标图像。目标沿日志顺序产生，各起点均为同场景后续目标。令两候选预测的中点为 m，差为 D。平方距离之差是 $-2(g-m)^	op D$。因此给非零 D 乘任意正数，二选一的结果相同。下表逐个替换中点或方向，比较实际选择的动作到物理目标的距离超出两个动作中最优值多少，单位为任务容差。最后一列报告全替换使其下降的绝对值与起点配对的 95% 区间。选择变化数包含物理平局。",
        table(["任务","起点","非物理平局","全替换改选数","原预测","只换中点","只换方向","两者都换","全替换的物理损失降幅（绝对量）"],decisions),
        "[真实后续目标回放与逐项选动作代码](training-study/order_decision.py)",
        r"专门检验单独教方向的训练收益。预测帧与真帧分别给出两候选动作的终点差 $s,t$。辅助项为 $\mathrm{sg}(\|s\|^2)(1-\hat s^\top\hat t)$，教师停止梯度。仅此项对非零 $s$ 的梯度与 $s$ 正交，对响应长度的一阶导数为零。按相同的日志动作、异轨迹备选和三种子预测头训练比较普通两步、全差、只教长度和错配方向。用不同动作训练世界模型的切向响应已有直接先例，角度蒸馏本身也已使用。[ΔWAM](https://arxiv.org/abs/2610.09734) · [Relational Knowledge Distillation](https://openaccess.thecvf.com/content_CVPR_2019/html/Park_Relational_Knowledge_Distillation_CVPR_2019_paper.html)",
        table(["任务","训练后顺序误差对两步降幅%","六动作差误差对两步%","对全差%","对只教长度%","对错配方向%"],teach),
        r"一个可直接部署的幅度对照仅估计单个标量。令 $d=(p_{AB}-p_{BA})/2$，$v=y_{AB}-(p_{AB}+p_{BA})/2$，只需原日志真实执行的 AB 终点。直接将 v 回归到 d，或先按起点和无序动作对用四折核回归扣除两者可预测的公共部分，再估计非负倍率。选动作前可调用现有预测器重算两个顺序，把 $(\alpha-1)d$ 加回当前终点。推理输入输出相同，计算次数增加。单独校正最后一个终点与整段递推均接受校正分开测试。该对照未使用物理反序结果训练。",
        table(["任务","普通 / 扣公共项的倍率","仅末端校正对原顺序误差降幅%","全程递推降幅%","全程递推对普通倍率%","五步物理误差对原模型%"],scale_rows),
        "另检验上一条动作是否经中间帧和动作历史重复传入。固定整段图像历史、中间状态和当前命令 B，只将上一条命令的输入 token 从 A 换成 B。原输出与替换输出的均值定义为零基准，二者之差的一半为直接历史通路。日志 AB 的真实终点可独立标定该通路的一个线性系数，原模型为 1。此处改变模型能读到的历史标签，物理轨迹保持原样。",
        table(["任务","事实 / 想象中间帧日志拟合系数","真帧去掉历史对比后的顺序误差降幅%","真帧按日志标定%","预测帧按日志标定%","全程部署后五步物理误差降幅%"],memory),
        "## 候选训练规则",
        r"记 $e=\hat z-z$ 为中间状态对真实图像编码的残差，$g=\nabla_z\frac12\|F(h,z,a)-y\|^2$ 为在真实中间状态处对后继预测损失求得的梯度。对任意正交投影 $P$，把 $z$ 换成 $z+tPe$，则 $t=0$ 处平均损失的导数为 $\operatorname{tr}(PS)$，其中 $S=\tfrac12\mathbb E[eg^\top+ge^\top]$。这一步只用事实后继及日志动作。",
        r"在 $S$ 的特征基下，$\operatorname{tr}(PS)=\sum_i\lambda_i u_i^\top P u_i$ 且每个权重位于 $[0,1]$。取负特征值的全部方向恰好达到下界 $\sum_{\lambda_i<0}\lambda_i$。因此训练时只在其正交补上计算单步图像误差 $\|(I-P)e\|^2$，完整保留普通两步预测损失。推理仍使用原预测器。这一定理只保证在估计该矩阵的数据上、真实中间状态附近的一阶性质；有限步长、留出轨迹和动作比较都需实测。",
        "## 先检验所选方向",
        "部署模型固定，每任务用 112 条训练轨迹的 336 个四帧窗口估计 S，再将留出真实中间状态替换为 z+Pe。对照为真帧、完整预测帧、每样本同范数的原残差方向和固定随机同秩子空间。表中给出相对于列名对照的误差降幅。95% 区间按完整起点配对重抽 5000 次，未校正多重比较。",
        table(["任务","负特征方向数 / 192","终点误差对真帧%","顺序误差对真帧%","对完整预测帧%","对同范数原方向%","对同秩随机方向%"],basis),
        "另外用 80 条训练轨迹估计子空间，32 条独立训练轨迹选步长，候选为 0、1/16、1/8、1/4、1/2、1。均匀方向单独选步长。留出物理回放上的 0.01 步检验局部效应。",
        table(["任务","拟议 / 均匀步长","0.01 步终点误差对真帧%","选定步长终点误差对真帧%","对单独调步长的均匀方向%","选定步长顺序误差对真帧%"],calibration),
        "## 预测残差是否在携带关节速度",
        "仅用于机制诊断。用 Reacher 原档案中包含六个对应时刻关节速度的 64 条轨迹训练线性读出，以轨迹为单位选择岭回归强度。比较当前图像、当前图像加预测残差，以及图像加已有真实历史与动作。另重放两种顺序，取得独立中间时刻的模拟器关节速度。将残差投到联合速度读出对残差的两个权重向量张成的空间，分别只保留或剔除这两维，再评价模型对顺序的预测。",
        table(["任务","加入残差后的速度 MSE 降幅%","加入历史和动作后的速度 MSE 降幅%","仅保留速度方向的顺序误差对真帧降幅%","剔除速度方向的顺序误差对完整预测帧降幅%"],velocity),
        "## 从训练效果判断",
        "三个种子共享每个训练方案的任务、初始部署权重和小批次，预测头最后一层训练 48 步，梯度穿过预测中间状态。每个对照均保留普通两步监督。均匀对照逐样本匹配单步残差梯度范数，相反谱端与随机子空间使用相同维数。每个起点先平均三个种子，再配对重抽起点；置信区间不含种子间不确定性。",
        table(["任务","顺序误差对普通两步降幅%","对等范数%","对随机%","对相反谱端%","六动作差误差对两步%","五步物理终点误差对两步%"],trained),
        "TwoRoom 再从像素随机初始化原编码器、预测器及投影，64 条训练轨迹、每批 8、48 次更新、种子 941。每次使用先前批次累计的一阶矩选择投影，首批做普通两步训练。SIGReg 保留。校准后的子空间向量无需随推理模型保存。选动作物理距离越低越好；短预算结果不能判断长期收敛。",
        table(["方法","秩中位数","五步成功数","五步物理误差","两顺序选择距离对两步降幅%","六动作选择损失对两步降幅%"],cold),
        "针对第一个种子成功数的差距，再用两个初始化与小批次种子重复，三个方案都使用相同轨迹。每格依次为五步成功数、五步物理误差、六动作选择损失。按起点计算的区间先在三个种子间取平均，不能替代更多训练种子。",
        table(["种子","普通两步","负特征方向","同秩随机"],repeated),
        "按 ICLR skill 的第一类模式定位干预产生的反向效应，第三类模式检验相同梯度预算下保留哪个方向。用多步受控预测定义状态有较早先例，自回归模型如何纠正自身误差也已有理论。本实验检验的具体命题是部署 LeWM 的图像残差能否依其后继损失的一阶符号被识别和保留。[Predictive Representations of State](https://proceedings.neurips.cc/paper/2001/hash/1e4d36177d71bbb3558e43af9577d70e-Abstract.html) · [Self-Correcting Models](https://arxiv.org/abs/1612.06018)",
        "[子空间与训练](training-study/useful_residual.py) · [幅度与方向诊断](training-study/order_gain.py) · [真实关节速度诊断](training-study/order_velocity.py) · [像素实验](training-study/motion_pixels.py) · [统计代码](training-study/residual_report.py)",
    ]
    from single_report import report as single_report
    doc[-2:-2]=single_report()
    doc[1:1]=[
        "## 一页结论",
        "**Reacher 渲染复核。** 这里的 119.95% 和 57.11% 来自原重渲染条件。用另外 24 条原轨迹估计固定像素偏差后，真实中间帧使顺序误差分别增加 30.85%（48 个起点）和 22.48%（43 个独立起点）。新版复核确认效应方向，对其大小作了实质修订。下文的分量归因使用原外观。[配对复核与原始数据](LeWM-固定动作与起点条件训练实验.md)",
        "真实后续目标把隐空间幅度误差与规划后果区分开来。Reacher 两个面板各 48 个起点，换回真帧分别改变 10 和 12 次选择，但相对最优候选的平均物理距离损失分别减少 0.0863 和增加 0.0554 个任务容差。仅改变正的响应长度在两候选平方距离排序中代数上不会改选。这个结果没有确立动作幅度失真是共同规划瓶颈。",
        "在 Reacher 上，真实中间帧对动作比较造成的损失主要来自对效果幅度的错误修正。只换长度、保留原方向，两批 48 个起点的顺序误差分别增加 129.3% 和 58.5%；只换方向则分别下降 4.7% 和增加 4.4%。PushT 在相同协议下换回整帧有明显好处。因而应分别检验真实中间帧对公共位置、动作差方向、动作差长度能教什么。",
        "用后继损失的一阶导数挑选值得保留的图像残差，得到一个无额外推理模块的训练候选。三个种子的预测头微调在四任务六动作差误差上均未建立稳定优势。线性关节速度读出也无法解释 Reacher 的反转。以下各实验使用原训练数据；新模拟器结果仅用于检验。",
        "另一项训练干预直接估计动作差的梯度。六分支真实回放表明，若能知道同一起点各动作共有的平均残差并扣除，四个任务上的单标签梯度估计方差可下降 29.4% 至 73.2%。仅用原日志的近邻估计这个均值，四任务上的动作差预测均未取得可靠收益。这里验证了估计量的性质和近邻实现的局限。",
        table(["像素端到端（三种子）","成功率差（百分点）","五步物理误差降幅%","六动作选择损失降幅%"],comparisons),
    ]
    (HERE.parent/"LeWM-预测残差与后续动作实验.md").write_text("\n\n".join(doc)+"\n",encoding="utf-8")


if __name__=="__main__":
    report()
