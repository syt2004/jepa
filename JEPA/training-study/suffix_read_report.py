"""Rebuild the method decision and controls from held-out per-start observations."""
from single_center_report import HERE,load,table,diff,rate
from reflected_report import paired_gain


def report():
    tables=[[] for _ in range(5)]
    oracle,methods,geometry,training,repeats=tables
    observed=[]
    radii=[]
    prediction=[]
    for task,name in (("tworooms","TwoRoom"),("pusht","PushT"),("reacher","Reacher"),("cube","Cube")):
        x=load(f"suffix-read-{task}.json")
        assert not any(set(x["train"])&set(ix) for ix in x["ids"].values())
        assert set(x["seeds"])=={"117","941"}
        actual_oracle=load(f"suffix-oracle-{task}.json")
        assert actual_oracle["ids"]==x["ids"]
        oc=actual_oracle["oracle"]["natural"]
        observed.append([name,paired_gain(oc["past_menu"]["actual"],oc["next"]["actual"]),
                         paired_gain(oc["wrong"]["actual"],oc["next"]["actual"]),
                         diff([oc["next"]["decision"]],[oc["past_menu"]["decision"]]),
                         diff([oc["next"]["decision"]],[oc["native"]["decision"]])])
        radii.append([name,*[diff([oc["next"]["radii"][str(f)]],[oc["past_menu"]["radii"][str(f)]]) for f in (.03,.3,1.)]])
        for tag in ("natural","external","shared"):
            if tag not in x["ids"]:
                continue
            n=len(x["ids"][tag])
            c=x["oracle"][tag]
            def a(key):
                return [row[key][tag] for row in x["seeds"].values()]
            actual=a("next")
            g=lambda f,k: paired_gain(c["past_menu"][f],c[k][f])
            if tag=="natural":
                oracle.append([name,n,g("propagated","next"),g("actual","next"),
                               paired_gain(c["wrong"]["propagated"],c["next"]["propagated"])])
                methods.append([name,sum(actual[0]["trials"]),f"{rate([x['native'][tag]]):.2f}",
                                f"{rate(a('two')):.2f}",f"{rate(actual):.2f}",
                                diff(actual,a("two")),diff(actual,a("past")),diff(actual,a("blind")),
                                diff(actual,a("swap_at_test"))])
                for_vs=lambda rows: paired_gain([row["mse"] for row in rows],[row["mse"] for row in actual])
                prediction.append([name,for_vs([x["native"][tag]]),for_vs(a("two")),for_vs(a("past")),for_vs(a("blind"))])
            else:
                repeats.append([name,tag,n,sum(actual[0]["trials"]),diff(actual,a("two")),
                                diff(actual,a("past")),diff(actual,a("swap_at_test"))])
        q=load(f"motion-coordinates-{task}.json")
        assert not any(set(q["train"])&set(ix) for ix in q["ids"].values())
        assert all(set(d)=={"ordinary","motion","wrong"} for d in q["arms"].values()) and len(q["arms"])==2
        native=q["frozen"]["fork"]
        geometry.append([name,len(q["ids"]["fork"]),sum(native["cls"]["trials"]),
                         *[f"{rate([native[k]]):.2f}" for k in ("cls","metric","patch","true_cls","true_patch")]])
        def rr(k):
            return [v[k]["fork"]["cls"] for v in q["arms"].values()]
        training.append([name,f"{rate(rr('ordinary')):.2f}",f"{rate(rr('motion')):.2f}",
                         diff(rr("motion"),rr("ordinary")),diff(rr("motion"),rr("wrong"))])
    scratch=[]
    for arm,tag in (("initial","随机初始化"),("ordinary","普通两步"),("joint","加入局部预测监督")):
        x=load(f"spatial-scratch-tworooms-117-{arm}.json")
        f,p=x["scores"]["fork"],x["scores"]["plan"]
        scratch.append([tag,x["training_updates"],f"{rate([f['native_cls']]):.2f}",f"{rate([f['local_patch']]):.2f}",
                        f"{sum(p['native_cls']['success']):g}/{len(p['native_cls']['success'])}"])
    pixel=[]
    for arm,tag in (("two","普通两步"),("next","读取下一动作"),("past","读取过去动作")):
        x=load(f"suffix-pixels-117-{arm}.json")
        assert x["encoder_weight_change"]>0
        if arm=="two":
            baseline=x
        assert x["train"]==baseline["train"] and x["ids"]==baseline["ids"]
        f,p=x["scores"]["fork"],x["scores"]["plan"]
        pixel.append([tag,f"{rate([f]):.2f}",diff([f],[baseline["scores"]["fork"]]),
                      f"{sum(p['success']):g}/{len(p['success'])}",paired_gain(baseline["scores"]["plan"]["distance"],p["distance"])])
    return f"""# 下一步动作是否应该决定怎样读取中间预测？

LeWM 的同一个中间预测会被不同候选动作继续使用。我们检验一个训练假设：模型可以输出同一个中间状态，但在向后推演每条候选计划前，根据该计划已经给出的下一步动作，对中间状态作一次小修正。实验只用原有日志训练，模拟器的真实分支只参与评测。

**结论。** 这个想法准确预测了一个四任务现象：在修正长度固定、允许读取真实未来的条件下，为不同动作分别选方向，比所有动作共用一个方向更能降低未来嵌入的预测误差。但在 10% 修正预算下，四个任务的物理动作选择均未显示分动作修正有明确优势。把修正长度增至 100%，TwoRoom 的决策正确率反而下降 3.11 个百分点。TwoRoom 从像素训练 24 次更新后，原生两步模型成功 13/57，按下一动作修正成功 9/57。现有结果支持误差方向影响预测，尚不足以把这种训练方法定为论文主线。

## 一个算子和一个可证伪的预测

记已观测潜状态为 $z$，前一步预测为 $m$，下一条候选动作为 $a$。预测器仍报告 $m$ 作为中间状态。在下一步调用原有预测器之前，用下式作为它读取的中间输入，历史中其他状态不动。

$$m_a=m+W[(V(m-z))\\odot(1+\\tanh(Ua+b))].$$

通道数固定为 8，$W$ 零初始化。只用真实执行过的动作和真实未来图像的嵌入回归下一步终点。候选计划本来就给出了 $a$，应用时无需未来图像、回报或额外模拟。小试冻结部署权重，只训练这个低秩修正。对照让同一算子读取上一步动作、全零动作，或给每个候选分配另一个候选的动作。普通两步对照则更新原预测头最后一层，同时拟合一步和两步预测。

理论上，设 $g_a$ 为某个后续损失对中间状态的梯度。若每次修正的欧氏长度至多为 $r$，一阶近似下，共用一个修正向量至多降低平均损失 $r\\|\\mathbb E_a g_a\\|$，分别修正至多降低 $r\\mathbb E_a\\|g_a\\|$。两者差由三角不等式保证非负。各动作梯度同向时两者相等。这个结论刻画了真实梯度可见时的潜在收益，不能推出用单轨迹日志就能学到它；还要实测对物理动作选择的收益。

## 给理想修正相同的长度

在同一起点换后续动作，其他历史均固定。参考终点取同一个冻结模型读取**真实中间帧**所得预测。分别用各动作自己的梯度方向、该起点所有候选的平均梯度方向，以及另一个候选的梯度方向修正中间状态。所有非零修正长度均取实际中间误差的 10%。下表报告相对误差下降百分比，方括号为按起点配对重采样 5,000 次的 95% 区间。“真实未来”单独对照物理分支终点的图像嵌入。理想实验使用了只能在评测中访问的真实中间帧。

{table(["任务","起点","相对共同方向：传播误差","相对共同方向：真实未来误差","相对错配方向：传播误差"],oracle)}

第二个理想对照把梯度的监督目标换成**各动作执行后的真实未来图像**，保留完全相同的修正长度。候选终点用于指定理想修正，计分用的两个目标来自另外两条物理分支。该表测量“知道真实结果时有没有值得学习的动作差异”，属于使用额外信息的诊断。

{table(["任务","真实误差相对共同方向下降 (%)","相对错配方向下降 (%)","双目标正确率相对共同方向（百分点）","相对原始预测（百分点）"],observed)}

改变理想修正的步长，检查上述决策差是否仅受 10% 的预算限制。四个步长均展示，检验半径属于探索性分析。

{table(["分动作相对共同方向（百分点）","实际中间误差的 3%","30%","100%"],radii)}

这两个指标为何能给出不同结果？令 $q_i,q_j$ 为两条动作计划的预测终点，$g$ 为给定目标。规划器比较 $M=\\|q_i-g\\|^2-\\|q_j-g\\|^2$ 的符号。两终点分别移动 $u_i,u_j$ 后，有精确等式

$$M'-M=2\\langle q_i-g,u_i\\rangle-2\\langle q_j-g,u_j\\rangle+\\|u_i\\|^2-\\|u_j\\|^2.$$

训练误差考察两条预测各自离**自己实际到达的位置**有多远。换目标时，两个动作却要相对于**同一个目标**比较。两条终点预测都变准，依然可能保持原排序，也可能让原本正确的排序翻转。这给出了设立“所有候选共用一个方向”对照的理由。

## 从单轨迹日志学习，再选物理动作

各任务有 112 个训练回合，每条取四帧窗口。分别训练 100 次更新，两个种子，批次一致。比较两条候选动作，并从其他分支选两个目标；只在换目标后物理上应当改选动作且两侧距离优势均超过 0.01 的实例上计分。两次都选对才得分。每个起点的全部比较作为一个重采样单位，种子在同一起点内平均。主表前三个正确率为百分数，差值为百分点。所有区间均为探索性的，未作多重比较校正。普通两步与低秩读入法的可训练参数和优化器学习率不同；过去动作对照的参数量、步数和学习率与所提方法完全相同。

{table(["任务","反转数","冻结原模型","普通两步","下一动作","对普通两步","对上一步动作","对动作无关读入","测试时打乱下一动作的差值"],methods)}

本轮最直接的学习目标是分支未来图像的嵌入。下面用同一组物理分支、同一冻结编码器，对照训练后各组的真实终点预测误差。正数表示读入下一动作降低误差。

{table(["真实终点误差相对下降 (%)","对冻结原模型","对普通两步","对上一步动作","对动作无关读入"],prediction)}

在相同测试起点上，把同一组动作交给所有起点执行（shared），或更换测试起点（external）。shared 和主表之间不能按独立重复计数。

{table(["任务","面板","起点","反转数","对普通两步","对上一步动作","相对测试时打乱下一动作"],repeats)}

**同一方法从像素随机初始化。** TwoRoom，64 个训练回合，一个种子，每组 24 次更新。三组共享 LeWM 的初始参数、优化器设置、采样批次和正则项，端到端更新编码器和预测器。给出一个起始图像、每个起点六条候选计划，再用物理执行结果核对选中计划的真实终距和成功数。24 次更新只检验算法能否在这个预算下改变行为。

{table(["方法","双目标正确率 (%)","相对普通两步（百分点）","成功数","终距相对普通两步下降 (%)"],pixel)}

## 为什么排除了局部图像位移这条捷径

另取每任务 64 条训练轨迹，在线性回归中把全局潜状态位移映射到图像块特征位移。保持冻结 LeWM 的候选预测完全相同，分别用原目标距离、把预测和目标都经过同一线性变换后的距离、以及从目标图片直接读取的局部位移距离选动作。最后两列用候选动作执行后的真实图片替换预测，供诊断。这里的轨迹源、起始历史与上一张表有差别，跨表分数不能直接比较。Cube 的分支执行动作后再执行同一段后续动作。PushT 使用真实重复起点的原始轨迹；其他三个任务使用物理回放。

{table(["任务","起点","反转数","原模型","同一线性度量","目标图像局部位移","真实终点全局特征","真实终点局部特征"],geometry)}

再固定原生目标距离，只改两步**训练标签**。用训练日志中局部位移超过全局位移线性预测的残差，经阻尼伪逆映回潜状态，修正第二步监督目标。每组 48 次更新相同的预测头，两个种子。错配组把同样的修正量配给其他训练回合。

{table(["任务","普通两步","位移监督","对普通两步（百分点）","对错配（百分点）"],training)}

最后用 TwoRoom 原始像素随机初始化全部 LeWM 参数，比较 24 次更新的普通两步训练和附加局部预测监督的训练。每组结束后，都用本组冻结编码器和同预算重新训练一个局部卷积头。单种子结果仅用于检查短训能否区分方法。并列候选均分成功分数。

{table(["训练","整网更新次数","原模型双目标正确率 (%)","局部头双目标正确率 (%)","原目标距离的六计划成功数"],scratch)}

## 原创性和证据边界

这项候选的具体主张是，同一个已经预测的中间状态，是否值得为**已知的下一动作**学习不同的读取修正。后续动作进入预测器本来就是 LeWM 的设计。额外需要检验的是把动作放到读取中间状态的这个位置有没有价值。经典预测状态表示使用未来动作和观测来定义状态，FiLM 已使用条件信号调制特征通道，早期视频预测也已用动作调制视觉特征。这个算子是检验新假设的原型，其代数形式已有先例。[LeWM](https://le-wm.github.io/) · [预测状态表示与规划](https://web.eecs.umich.edu/~baveja/Papers/uai2004psrplanning.pdf) · [FiLM](https://arxiv.org/abs/1709.07871) · [Action-Conditional Video Prediction](https://arxiv.org/abs/1507.08750)

通过局部特征规划和以稠密特征监督紧凑潜状态分别已有 DINO-WM 与 Anchor-WM 的先例。改变潜空间各方向的尺度以改善 LeWM 规划已有 AnisoWM 的直接实验。本文把这些操作作为对照。所有方法均在独立研究脚本中运行；本试验未进行官方闭环 CEM、全量从头重训或与 SADL 的同预算性能比较。项目早先使用过这些测试面板，因此独立起点区间描述本次配对差异，不能代替新的确认实验。[DINO-WM](https://arxiv.org/abs/2411.04983) · [Anchor-WM](https://arxiv.org/abs/2610.23984) · [AnisoWM](https://arxiv.org/abs/2609.37441)

作为论文证据强度的参照，SADL 同时给出了投影端约束与编码器塌缩能够共存的机制，以及十个随机种子上的塌缩率干预结果。要让本研究具有相近的说服力，关键数字是正确后续动作相对同容量错配动作的独立增益，并且该增益需要出现在实际任务结果上。两篇研究处理的问题和指标不同。[SADL 原文](https://arxiv.org/abs/2611.21596)

[下一动作训练与理想对照](training-study/suffix_read.py) · [下一动作方法从像素训练](training-study/suffix_pixels.py) · [局部位移读出与监督](training-study/motion_coordinates.py) · [空间与预测器交叉实验](training-study/spatial_choice.py) · [局部监督从像素训练](training-study/spatial_scratch.py)
"""


if __name__=="__main__":
    (HERE.parent/"LeWM-下一动作与中间状态的读取.md").write_text(report(),encoding="utf8")
