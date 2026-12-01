"""Paired comparisons for successive revelations and delayed action choices."""
import numpy as np
from choice_report import fmt,load,ratio,table
from update_report import HERE,TASKS,SEEDS,improvement


def stats(task,prefix,method):
    data = load(f"{prefix}-{task}.json")
    ordinary = load(f"attained-stationarity-{task}.json")
    assert ordinary["ids"]==data["ids"]
    rows = [data["splits"][str(s)] for s in SEEDS]
    for r,s in zip(rows,SEEDS):
        ref=ordinary["splits"][str(s)]
        assert all(r[k]==ref[k] for k in ("fit","cal"))
        for tag,ids in data["ids"].items():
            assert not set(ids)&set(r["fit"]+r["cal"])
            np.testing.assert_allclose(r["arms"]["ordinary"][tag]["effect"],ref["arms"]["ordinary"][tag]["effect"],rtol=3e-4,atol=2e-5)
    def result(tag,metric,arm=method,control="ordinary"):
        arr=lambda k:np.asarray([r["arms"][k][tag][metric] for r in rows])
        return fmt(improvement(arr(arm),arr(control)))
    return data,rows,result


def cold_confirmation():
    phys=load("transition-physics-cube.json")
    confirmation=load("postponed-choice-confirm-cube.json")
    experiment=load("postponed-pair-confirm-cube.json")
    source=load("postponed-confirm-render.json")
    replay=load("postponed-confirm-state.json")
    ids=source["ids"]
    assert experiment["ids"]==confirmation["ids"]["confirm"]==replay["ids"]==ids
    assert not set(ids)&set(load("postponed-pair-cube.json")["ids"])
    head=[]
    for control in ("ordinary","mirror","future","wrong"):
        def risk(mode):
            return np.array([confirmation["splits"][str(s)]["arms"][mode]["follow"]["regret"] for s in SEEDS])
        head.append([control,fmt(improvement(risk("later_only"),risk(control)))])
    def paired(arm):
        return np.mean([r["options"][arm]["unseen"] for r in experiment["rows"]],axis=0)
    paired_effect=fmt(improvement(paired("later"),paired("mirror")))
    ordinary_effect=fmt(improvement(paired("later"),paired("base")))
    mse=np.mean(source["frame_mse"])/np.mean(source["step_mse"])
    dist=np.asarray(replay["distance"])
    outcomes={}
    totals=[]
    ref=None
    for mode in ("ordinary","later","mirror","future"):
        rr=[load(f"postponed-pixels-cube-{s}-24-{mode}.json") for s in SEEDS]
        follow,five,success=[],[],[]
        for s,r in zip(SEEDS,rr):
            assert r["encoder_delta"]>0 and r["steps"]==24 and r["seed"]==s
            assert r["plans"]==phys["groups"]
            layout=[r["train"],r["val"],r["plans"],r["follow"]["ids"]]
            if ref is None:
                ref=layout
            assert ref==layout and not set(ids)&set(sum(layout,[]))
            assert len(set(sum(layout[:3],[])))==sum(map(len,layout[:3]))
            assert not set(layout[0])&set(layout[3])
            c=np.asarray(r["scores"]["cost"])
            tie=c==c.min(1,keepdims=True)
            for target,key in ((five,"error"),(success,"success")):
                target.append((np.asarray(phys[key])*tie).sum(1)/tie.sum(1))
            follow.append(r["follow"]["regret"])
        outcomes[mode]=list(map(np.asarray,(follow,five,success)))
        totals.append([mode,*[f"{v:.4f}" for v in np.mean(follow,axis=1)],
                       " / ".join(f"{v:g}" for v in np.sum(success,axis=1))])
    cold=[]
    for other in ("ordinary","mirror","future"):
        a,b=outcomes["later"],outcomes[other]
        suc=(a[2]-b[2]).mean(0)
        cold.append([other,fmt(improvement(a[0],b[0])),fmt(improvement(a[1],b[1])),fmt(ratio(suc,np.ones(len(suc))))])
    with np.load(HERE/"motion-follow-cube.npz") as f:
        keep=np.isin(f["ids"],ref[3])
        np.testing.assert_array_equal(f["ids"][keep],ref[3])
        distance=f["dist"][keep]
    diag=np.eye(distance.shape[1],dtype=bool)[None]
    uniform=np.where(diag,0.,distance).sum(1)/(distance.shape[1]-1)
    best=np.where(diag,np.inf,distance).min(1)
    uniform_regret=float((uniform-best).mean())
    return [
        "## Cube 新起点复验与从头训练",
        f"四任务初筛后选 Cube 做复验。固定改变的评测因素为起点和备选动作：从原档案第 1280–1535 号中抽 48 条轨迹，更换抽取五个备选动作的种子。结果揭晓前已固定规则和普通、镜像、完整未来梯度对照。确认这 48 个起点与初筛、预测头训练、像素训练和五步评测分开。使用已部署编码器对比原始和重渲染的五个时刻，渲染差平方均值为相邻档案帧编码位移平方均值的 {100*mse:.2f}%。复放 25 个日志控制，每五个动作测一次物块位置，和档案位置差的中位数为 {np.median(dist):.6g} 米，最大为 {dist.max():.6g} 米。",
        f"新目标上，等误差干预相对镜像的物理损失降幅为 {paired_effect}%，相对无干预为 {ordinary_effect}%。训练预测头后在新起点六选一的结果如下。",
        table(["预测头对照","新起点后续物理额外距离降幅%"],head),
        f"在 Cube 原图像上随机初始化整个编码器、投影、动作编码器和预测器。64 条训练轨迹、32 条验证轨迹。每组 24 次更新，每批 8 个四帧窗口，使用原有一步损失与 0.09 SIGReg，叠加相同的三步终点损失。三种子分别为 117、941、2027，同一初值及批次下比较四组，共 12 次训练。各组都计算候选方向，未保存模型检查点。ordinary 为普通三步，later 为本方法，mirror 的当前辅助损失与本方法在同一参数处相等，但方向为镜像，future 使用全部未来梯度。物理后续评测使用初筛中的 {len(ref[3])} 个训练外起点，五步计划有 {len(ref[2])} 个起点。",
        table(["训练组","后续额外距离 · 种子117","种子941","种子2027","各种子五步成功数"],totals),
        table(["本方法对照","后续额外距离降幅%","五步误差降幅%","五步成功率差 · 百分点"],cold),
        f"在用于此处像素小试的 {len(ref[3])} 个后续起点上，均匀抽取可选动作的期望额外距离为 {uniform_regret:.4f} 个任务容差。这个参照不需要训练。",
        "从头小试与新起点预测头复验各有不同的训练状态及评测群体。该预算只覆盖优化的早期。在线规划和完整训练预算尚无本方法的测量结果。[新起点取样与复放核查](training-study/postponed_confirmation.py)",
    ]


def finite_repairs(task,confirm=False):
    prefix="confirm-" if confirm else ""
    panel=load(f"postponed-pair-{prefix}{task}.json")
    source="motion-follow-confirm" if confirm else "aligned-follow" if task=="reacher" else "motion-follow"
    with np.load(HERE/f"{source}-{task}.npz") as q:
        np.testing.assert_array_equal(q["ids"],panel["ids"])
        d=q["dist"]
    collected={k:[] for k in ("toward","away","benefit","harm","plus","minus","base","offset","mismatch","logged_plus","logged_minus")}
    for j,r in enumerate(panel["rows"],1):
        mask=[k for k in range(d.shape[1]) if k not in (0,j)]
        gap=d[:,j][:,mask]-d[:,0][:,mask]
        left=np.sign(r["options"]["plus"]["all_gaps"])
        other=np.sign(r["options"]["minus"]["all_gaps"])
        extra=(left-other)/2
        delta=gap*extra
        source_record=r["options"]
        bias=np.asarray(source_record["plus"]["gap"])-source_record["minus"]["gap"]
        offset=np.sign(np.asarray(source_record["minus"]["all_gaps"])+bias[:,None])
        np.testing.assert_allclose(delta.mean(1),np.array(source_record["minus"]["unseen"])-source_record["plus"]["unseen"],atol=2e-7)
        np.testing.assert_allclose(source_record["plus"]["middle_error"],source_record["minus"]["middle_error"],atol=1e-8,rtol=1e-8)
        fields={"toward":(extra>0).mean(1),"away":(extra<0).mean(1),"benefit":delta.clip(0).mean(1),"harm":(-delta).clip(0).mean(1)}
        fields["offset"]=np.asarray(source_record["minus"]["unseen"])-((offset-other)*gap/2).mean(1)
        fields["mismatch"]=(offset!=left).mean(1)
        for k in ("plus","minus","base"):
            fields[k]=np.asarray(source_record[k]["unseen"])
        for k in ("plus","minus"):
            fields["logged_"+k]=np.asarray(source_record[k]["logged_goal"])
        for k,x in fields.items():
            collected[k].append(x)
    x={k:np.mean(v,0) for k,v in collected.items()}
    denom=x["minus"].mean()
    return [TASKS[task]+("复验" if confirm else ""),fmt(improvement(x["plus"],x["minus"])),fmt(improvement(x["plus"],x["base"])),
            f"{100*x['toward'].mean():.2f} / {100*x['away'].mean():.2f}",
            f"{100*x['benefit'].mean()/denom:.2f} / {100*x['harm'].mean()/denom:.2f}",
            f"{x['logged_plus'].mean():.5f} / {x['logged_minus'].mean():.5f}",
            f"{100*x['mismatch'].mean():.2f}",fmt(improvement(x["plus"],x["offset"]))]


def shared_training():
    records=[]
    for task,confirm in [*((t,False) for t in TASKS),("cube",True)]:
        tag="confirm-" if confirm else ""
        file=load(f"postponed-shared-{tag}{task}.json")
        ref=load(f"postponed-choice-{tag}{task}.json")
        assert file["ids"]==ref["ids"]["confirm" if confirm else "natural"]
        for s in map(str,SEEDS):
            assert all(file["splits"][s][k]==ref["splits"][s][k] for k in ("fit","cal"))
        def get(k,data=file):
            return np.array([data["splits"][str(s)]["arms"][k]["follow"]["regret"] for s in SEEDS])
        info=[r["arms"]["shared"]["calibration"] for r in file["splits"].values()]
        total=np.mean([r["total"] for r in info])
        pct=f"{100*np.mean([r['common_normal'] for r in info])/total:.2f}" if total>0 else "更新为零"
        records.append([TASKS[task]+("复验" if confirm else ""),fmt(improvement(get("shared"),get("ordinary",ref))),
                        fmt(improvement(get("shared"),get("mirror"))),fmt(improvement(get("shared"),get("zero"))),
                        fmt(improvement(get("plus"),get("minus"))),fmt(improvement(get("plus"),get("ordinary",ref))),pct])
    return records


def report():
    training,paired,early,menu,transfer,plans,all_sets,continued,counts = [],[],[],[],[],[],[],[],[]
    for task,name in TASKS.items():
        data,rows,metric = stats(task,"postponed-choice","later_only")
        for tag in data["ids"]:
            label={"natural":"原六动作","external":"另组起点","shared":"共享八动作"}[tag]
            training.append([name,label,metric(tag,"regret"),metric(tag,"regret",control="future"),
                             metric(tag,"regret",control="wrong"),metric(tag,"regret",control="random"),
                             metric(tag,"regret",arm="small"),metric(tag,"effect")])
            all_sets.append([name,label,*[metric(tag,"regret",control=k) for k in ("current","repeat_middle","matched")]])
        plans.append([name,metric("plan","error"),metric("plan","error",control="future"),
                      metric("plan","error",control="wrong"),f"{np.median(data['ratio']):.3f}"])
        continued.append([name,metric("follow","regret"),metric("follow","regret",control="mirror"),metric("follow","regret",control="future"),
                          metric("follow","regret",control="wrong"),metric("follow","regret",control="random"),
                          metric("follow","effect")])
        p=load(f"postponed-pair-{task}.json")
        assert p["ids"]==data["ids"]["natural"]
        def losses(arm,key):
            return np.mean([r["options"][arm][key] for r in p["rows"]],0)
        def pair(key,arm,other):
            return fmt(improvement(losses(arm,key),losses(other,key)))
        np.testing.assert_allclose(losses("later","middle_error"),losses("mirror","middle_error"),rtol=1e-9,atol=1e-10)
        flips=[]
        for key in ("later","mirror"):
            flips.append(np.stack([np.sign(r["options"][key]["all_gaps"])!=np.sign(r["options"]["base"]["all_gaps"]) for r in p["rows"]]))
        differs=np.stack([np.sign(r["options"]["later"]["all_gaps"])!=np.sign(r["options"]["mirror"]["all_gaps"]) for r in p["rows"]])
        net=losses("mirror","unseen")-losses("later","unseen")
        counts.append([name,f"{differs.sum()}/{differs.size}",str(np.any(differs,axis=(0,2)).sum()),
                       str((net>1e-6).sum()),str((net< -1e-6).sum())])
        logged_diff = losses("mirror","logged_goal")-losses("later","logged_goal")
        mid,lo,hi = ratio(logged_diff,np.ones(len(logged_diff)))/100
        paired.append([name,pair("middle_error","later","base"),pair("unseen","later","mirror"),
                       pair("unseen","later","base"),f"{mid:+.5f} [{lo:+.5f}, {hi:+.5f}]",
                       f"{100*np.mean(flips[0]):.2f}",f"{100*np.mean(flips[1]):.2f}"])
        d,rows,metric = stats(task,"reveal-innovation","nested")
        energy=lambda k:np.mean([r["check"][k]["target_energy"] for r in rows])
        for tag in d["ids"]:
            label={"natural":"原六动作","external":"另组起点","shared":"共享八动作"}[tag]
            early.append([name,label,f"{100*(1-energy('nested')/energy('ordinary')):.1f}",
                          metric(tag,"regret"),metric(tag,"regret",control="one_reveal"),metric(tag,"regret",control="smooth_label")])
        d,rows,metric = stats(task,"reveal-menu","nested")
        for tag in d["ids"]:
            label={"natural":"原六动作","external":"另组起点","shared":"共享八动作"}[tag]
            obs=[r["measurement"][tag] for r in rows]
            size=100*np.mean([v["normal_energy"] for v in obs])/np.mean([v["total_energy"] for v in obs])
            def fraction(cloud):
                return 100*np.mean([v["normal"][cloud] for v in obs])/np.mean([v["common"][cloud] for v in obs])
            transfer.append([name,label,f"{size:.1f}",f"{fraction('predicted'):.1f}",f"{fraction('true'):.1f}"])
            menu.append([name,label,metric(tag,"regret"),metric(tag,"regret",control="common"),
                         metric(tag,"regret",control="tangent"),metric(tag,"regret",control="wrong"),metric(tag,"effect")])
    body=[
        "# LeWM 训练实验 · 当前动作排序看不到的误差，下一步会读到吗？",
        "**结论。** 当前中间帧误差和所有当前目标的两动作代价差都相等时，下一步仍可选出不同动作，这一现象在四项任务均有实测例子。用已达目标确定该往哪边修，能够使模型更偏好日志动作，但其他目标有时需要备选动作。Cube 初筛中相对等误差镜像少损失 4.43%，另外 48 条原始轨迹复验为多损失 0.43%，区间跨零。Cube 随机初始化的 12 次像素短训中，本方法比普通三步多损失 2.00%，比完整未来梯度少损失 15.70%。当前证据不足以把它定为通用主算法。",
        "## 一个可以精确隔离的训练方向",
        "同一起点预测两个动作的终点 pₐ、pᵦ。给两者都加上 c 后，它们到任意目标 g 的平方距离之差只改变 2⟨pᵦ−pₐ,c⟩。因此只要 c 垂直于 pᵦ−pₐ，当下对这两个动作的代价差就精确保持，对所有目标同时成立。先前的等长度误差实验没有固定这个量。",
        "让两个终点继续执行同一条日志动作。用日志里的下一帧编码作目标，求下一步两个平方距离之差对共享位移 c 的梯度 h。令 v 为 h 在上述垂直空间中的投影，再归一化。在所有保持当前代价差且长度相同的共享移动中，±v 使下一步代价差的一阶变化绝对值最大。这由柯西–施瓦茨不等式直接得到；投影为零时没有这样的非零一阶信号。这个性质涉及模型代价，物理正确性需要单独测量。",
        "训练保留原本的事实监督，另在日志中间状态用一个标量 (vᵀ(pₐ−z))² 监督预测。v 在反向传播时固定。中间动作的对照取标准化坐标零向量，下一步动作及目标取同一日志。实验中辅助项按潜变量维度校准，使均匀随机单位方向的期望二次损失与普通平方损失同尺度。没有额外可训练网络。",
        "## 用同等修正检验物理选择",
        "四个部署任务每项 48 个起点。每个起点取已执行动作和五条备选分别配对。两分支执行相同的下一动作，分别有真实终点图像和原模拟器距离。Reacher 的两时刻图像均经档案外观校正。方向构造只用事实分支的下一目标。用另四条分支作目标，判断在两个候选中选谁，避免用来构造 v 的目标直接给自己打分。",
        "设 e 为事实中间状态的真实编码减去预测。把 s=v⟨v,e⟩ 作为两个候选共享的修正。对照把 s 在当前不可见空间内沿 e 的投影轴做镜像。二者共享同一位移范数、同一修正后事实 MSE、同一当前动作代价差。用各自修正的中间状态继续预测，比较实际挑选动作造成的额外物理距离。正值为减少，下表区间按起点配对重抽，五个动作对和四个目标均在起点内平均。",
        table(["任务","两者共同的中间误差降幅%","留出目标对镜像%","留出目标对零修正%","事实目标对镜像（容差单位）","对零修正翻转率%","镜像翻转率%"],paired),
        "直接对比两个当前完全等价的修正。960 个判断来自 48 个起点，每个起点上有五个动作对、每对有四个留出目标。下面的起点净改善及净恶化使用 0.000001 个任务容差单位的数值阈值，其余为平局。",
        table(["任务","下一步选了不同动作","至少一次选不同的起点","物理净改善起点","物理净恶化起点"],counts),
        "Cube 的初筛中，镜像与候选方向的平均额外距离分别为 0.29149 和 0.27859 个任务容差。一个容差为 4 厘米，相减约为 0.52 毫米。4.43% 的相对收益需要结合这项绝对量和独立复验解读。",
        "## 排除原干预幅度太小的解释",
        "再把两种修正的预算固定为相同且更大的值。记 eₙ 为事实误差在当前不可见空间的分量，b 为未来事实目标的代价差梯度去掉当前可见方向和 eₙ 方向后的单位向量。取 s± = (eₙ ± ‖eₙ‖ b)/2。在非退化情形两者都消掉一半可修正的平方误差，范数都为 ‖eₙ‖/√2，当下所有目标的代价差仍然完全相等。对固定的误差改善和范数，剩下的自由度是垂直于 eₙ 的球面，±b 最大化未来事实目标代价差的一阶分离。正号按偏好已执行动作定向。零梯度退化时两组使用同一修正。这里的比较针对有限干预；正号实际能否帮助其他目标由模拟器判定。",
        "标量偏置对照在事实目标上读取正负干预的代价差改变量，将这个数原样加到负号组的全部其他目标上，再重新选动作。它只从事实目标提取一个数，未读取任何留出目标的物理反馈。",
        table(["任务","正号对负号物理降幅%","正号对无修正%","改选日志动作 / 改选备选动作，占全部判断%","物理收益 / 损失占负号基准%","事实目标额外距离，正 / 负","与标量偏置选择相异%","对标量偏置物理降幅%"],[finite_repairs(t) for t in TASKS]+[finite_repairs("cube",True)]),
        "## 训练是否值得采用",
        "冻结部署视觉编码和其他层，在四项原任务上更新预测器最后一层。每个任务 112 条轨迹，3 种划分，每种用 80 条训练、32 条选岭惩罚和更新幅度。每条轨迹取三个四帧窗口。基础损失含全部三个事实一步以及普通三步滚动终点。三个划分使用完全相同的标准，各行比较同一动作集合；物理列为所选动作相对最佳可选动作的额外距离降幅，动作差列为潜空间各动作相对位移平方误差降幅。括号为先平均种子再重抽起点的 95% 区间。",
        table(["任务","评测","物理对普通","对完整未来梯度","对错配方向","对随机垂直方向","双方普通更新范数","动作差对普通"],training),
        table(["任务","评测","物理对当前方向","物理对重复中间监督","双方方法更新范数"],all_sets),
        table(["任务","五步物理误差对普通%","对完整未来梯度%","对错配%","未来梯度保留范数比例中位数"],plans),
        "与训练假设直接对应的主评测是再走一步。各模型从相同的两个真实前缀帧出发，分别执行六条中间动作，再执行同一日志后续动作。用其余真实分支的终点作为目标，排除产生该目标的动作，按改动后的模型实际选择的动作计算物理损失。这里评估训练后的预测，推理不接收真实中间帧或任何修正。",
        table(["任务","后续物理距离对普通%","对镜像%","对完整未来梯度%","对错配%","对随机垂直方向%","后续动作差对普通%"],continued),
        *cold_confirmation(),
        "## 核查训练与直接干预之间的差别",
        "直接干预给两个候选加上相同位移，仅监督日志动作时，参数更新可能给另一个候选不同的位移。额外对照显式训练两个分支：对每个候选，用它自己的冻结预测加上同一修正作目标，各占一半权重，保留基础事实损失。分别与相同强度的零位移、镜像位移、较大预算的正负位移比较。最后一列检查 32 条校准轨迹中，实际参数更新在两分支产生的位移能量有多少落在共同且垂直于当前动作差的部分。",
        table(["任务","双分支对普通%","对双分支镜像%","对零位移%","大预算正号对负号%","大预算正号对普通%","共同垂直位移能量%"],shared_training()),
        "## 为什么还要比较更简单的规则",
        "先检验直接减少训练目标中不可预见的成分。对同一终点分别算出全预测、换入第一帧、换入两帧的预测，两次相邻修正为 Δ₁、Δ₂。分别减去每次修正中按此前已知信息估计不了的部分。若用的确实是条件均值，则两项控制变量在最早信息下的条件期望均为零，平方误差的总体最优预测得以保持。在有限数据里，此条件无法保证。实验按轨迹四折交叉拟合条件均值，只用当前已知编码及计划动作。原有历史诊断检验过条件均值性质；这里实际修改训练标签。训练时利用中间观测提高学习效率有直接相关的工作。[Karlsson 等，AISTATS 2022](https://proceedings.mlr.press/v151/k-a-karlsson22a.html)",
        table(["任务","评测","校准集目标残差能量降幅%","物理对普通","对一次揭示","对平滑整个标签"],early),
        "另一项对照用八个训练动作预测终点，将读入两帧带来的平均位移投影到这组动作的垂直空间，作为公共训练标签修正。按定义它不改变参考八动作的任意代价差；换动作菜单后，等式需要重新核实。泄漏列衡量垂直位移引起的中心化代价变化平方和占未投影公共位移所引起的平方和（%）。真实分支编码和物理状态只用于评估。",
        table(["任务","评测","保留公共位移能量%","其他预测动作的代价变化占比%","真实动作几何的代价变化占比%"],transfer),
        table(["任务","评测","物理对普通","对完整位移","对切向位移","对错配","动作差对普通"],menu),
        "这个设计遵循 ICLR skill 的第一类模式：把当下所有目标的动作代价差以及对真实中间帧的误差都固定，让两种解释只在继续执行动作后产生不同预测。按价值梯度加权模型误差和用决策等价性约束模型已有文献。本实验的具体主张是分离下一步代价差梯度中、在当前配对动作的所有目标上都不可见的部分。[VaGraM](https://arxiv.org/abs/2204.01464) · [价值等价原理](https://arxiv.org/abs/2011.03506)",
        "初筛的起点已在此前探索中使用。区间没有多重比较校正。共享平移、有限候选与局部导数限定了几何结论的范围。[方向与预测头训练](training-study/postponed_choice.py) · [等误差干预](training-study/postponed_pair.py) · [端到端训练](training-study/postponed_pixels.py) · [两帧训练对照](training-study/reveal_innovation.py) · [参考菜单对照](training-study/reveal_menu.py) · [统计汇总](training-study/reveal_report.py)",
    ]
    (HERE.parent/"LeWM-当前与后续动作排序训练实验.md").write_text("\n\n".join(body)+"\n",encoding="utf-8")
    return training,paired,menu


if __name__=="__main__":
    for rows in report():
        for row in rows:
            print(" | ".join(row))
