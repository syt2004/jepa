"""Render the main hypothesis, its geometric control, and paired action-selection tests."""
import numpy as np
from single_center_report import HERE,load,table,rate,diff
from reflected_report import paired_gain


def auc(rows):
    a,b=(np.asarray(rows[k]) for k in ("numerator","denominator"))
    w=np.random.default_rng(93272).multinomial(len(a),np.full(len(a),1/len(a)),5000)
    den=w@b
    if not b.sum():
        return "无合格比较"
    lo,hi=np.quantile((w@a)[den>0]/den[den>0],[.025,.975])
    return f"{a.sum()/b.sum():.3f} [{lo:.3f}, {hi:.3f}]"


def partition_results():
    rows=[]
    novelty=[]
    calibrated=[]
    for task,title in (("tworooms","TwoRoom"),("pusht","PushT"),("reacher","Reacher"),("cube","Cube")):
        p=load(f"partition-native-{task}.json")
        s=load(f"partition-frames-{task}.json")
        q=load(f"action-partition-{task}.json")
        angle=load(f"partition-angle-{task}.json")
        cal=load(f"partition-cal-{task}.json")
        assert set(cal["seeds"])=={"117","941","2027"}
        assert all(set(data["seeds"])=={"117","941"} for data in (p,q,angle))
        arm=lambda key:[v["arms"][key]["natural"] for v in p["seeds"].values()]
        geom=lambda key:[v["arms"][key]["geometry"]["error"] for v in p["seeds"].values()]
        mse=lambda key:np.mean([s["scores"][f][key] for f in ("2","3")],axis=0)
        rows.append([title,diff(arm("partition"),arm("two")),diff(arm("partition"),arm("observation")),
                     diff(arm("partition"),arm("wrong")),paired_gain(geom("two"),geom("partition")),
                     paired_gain(mse("interpolation"),mse("partial")),paired_gain(mse("native"),mse("end"))])
        def g(data,k,field):
            return [v["arms"][k]["natural"][field] for v in data["seeds"].values()]
        def e(data,k):
            return 100*np.mean(g(data,k,"response_energy"))/np.mean(g(data,k,"true_energy"))
        for seed in ("117","941"):
            a=q["seeds"][seed]["arms"]["ordinary"]["natural"]
            b=angle["seeds"][seed]["arms"]["ordinary"]["natural"]
            for key in ("trials","correct"):
                np.testing.assert_equal(a[key],b[key])
        novelty.append([title,paired_gain(g(q,"ordinary","cut_disagreement"),g(q,"contrast","cut_disagreement")),
                        f"{e(q,'ordinary'):.1f}",f"{e(q,'contrast'):.1f}",f"{e(angle,'unit'):.1f}",
                        diff([v["arms"]["unit"]["natural"] for v in angle["seeds"].values()],
                             [v["arms"]["ordinary"]["natural"] for v in angle["seeds"].values()])])
        cc=lambda k:[v["arms"][k]["natural"] for v in cal["seeds"].values()]
        correction=lambda key:paired_gain([v[key] for v in cc("velocity")],[v[key] for v in cc("partition")])
        calibrated.append([title,f"{np.mean([v['arms']['partition']['coefficients'][-1] for v in cal['seeds'].values()]):+.3f}",
                           correction("middle_mse"),correction("end_mse"),diff(cc("partition"),cc("velocity"))])
    return f"""### 用同一串动作的不同分段作参照

为排除局部目标本身与物理比较无关的问题，又检验了一条只依赖真实控制序列的约束。固定已有的五个原子动作，比较一次预测和把它们按 $2+3$ 或 $3+2$ 推演到同一时刻的结果。两种方式都只使用起始历史；模型内部的中间状态可能不同。分别在这两个中间预测之后尝试后续动作 B、C。如果两种推演都正确，B 相对 C 的真实终点差在两条计算路径上应一致。余弦损失只约束其方向，将额外梯度传回一次预测的中间状态。测试仍运行原版整块 LeWM。

原模型只接收五步动作块，因此短段采用明确的近似：保序重采样到五个位置，再按实际时长缩放预测位移。我们用原始数据集中第 6、7、8、9 个原子时刻的**真实图像**核对这项近似。后两列汇总两个训练切点，正数表示误差更低。中途对照是按时间线性插值原模型的整段预测，终点对照是原模型一次整段预测。表中同时比较把真实中间图像作为训练参照、或把另一训练起点的动作差配给当前起点。各训练臂使用两种子、每种子 80 条训练日志、48 次更新。

{table(["任务","动作正确率对普通两步（百分点）","对真实中间图像（百分点）","对错配参照（百分点）","真实动作差误差相对普通下降 (%)","中途图像误差相对线性插值下降 (%)","终点图像嵌入误差相对整段预测下降 (%)"],rows)}

再检验这条近似是否含有可提取的信息。在各训练划分上用普通最小二乘拟合两个标量，分别乘以整段模型所预测的位移和最近一次已观察到的位移。实验组仅多拟合一个系数，乘以两种分段估计的均值与整段预测之差。三个种子，测试起点与拟合回合互斥。下表比较加上分段估计之后的增量。

{table(["任务","分段估计的平均系数","中间误差下降 (%)","后续终点误差下降 (%)","双目标正确率差（百分点）"],calibrated)}

另用原 LeWM 的冻结视觉表示、两个随机种子，从头拟合可接收变长控制的小型残差动力学。每任务每种子 80 条训练日志、240 次更新，所有试验复用相同批次。普通对照同时拟合整段与分段的事实终点和两步未来，使用同一网络。要求切分前后的动作差向量接近时，比较未见 $1+4$ 切点上预测的差异，以及模型实际保留了多少动作间变化。能量为候选动作预测去除同起点均值后的平方和，除以真实终点的相应平方和。余弦对照移除了通过缩小向量直接降低平方损失的途径。这个小网络只用于检查机制，其分数不能作为部署 LeWM 的性能。

{table(["任务","动作差随切点的波动下降 (%)","普通模型的动作差能量/真实 (%)","平方一致性的能量/真实 (%)","方向一致性的能量/真实 (%)","方向一致性的正确率对普通（百分点）"],novelty)}

组合一致性已有 Deep-OSG 等先例，本处检验其在**有序控制串、候选动作差与 JEPA 中间误差**上的作用。学习分层时域的 H-JEPA 是相邻方向。[Deep-OSG](https://arxiv.org/abs/2302.03358) · [H-JEPA](https://arxiv.org/abs/2610.06805) · [原模型上的分段训练](training-study/partition_native.py) · [真实中间图像核对](training-study/partition_frames.py) · [分段预测的校准](training-study/partition_calibration.py) · [可变时长模型](training-study/action_partition.py)
"""


def report():
    geom=[]; trained=[]; controls=[]; diagnose=[]; others=[]; probe=[]; experience=[]
    for t,title in (("tworooms","TwoRoom"),("pusht","PushT"),("reacher","Reacher"),("cube","Cube")):
        first=load(f"achieved-cell-{t}.json")
        q=load(f"partial-null-{t}.json")
        r=q["rows"]
        ok=np.asarray(r["whole"],dtype=bool)
        conditional=lambda k:np.asarray(r[k])[ok].mean()
        assert max(np.asarray(r["max_gap_identity_error"]).ravel())<1e-8
        assert q["ids"]==first["ids"]["natural"]
        d=load(f"lost-partial-{t}.json")
        assert set(d["seeds"])=={"117","941"}
        counts=np.sum([s["arms"]["two"]["counts"] for s in d["seeds"].values()],axis=0)
        geom.append([title,f"{100*ok.mean():.1f}",f"{100*conditional('any_motion'):.1f}",
                     f"{100*conditional('any_random'):.1f}",f"{100*conditional('pair_expected'):.1f}",
                     f"{100*conditional('pair_random'):.1f}",f"{100*counts[3]/counts[0]:.1f}"])
        def arms(mode,tag="natural"):
            return [s["arms"][mode][tag] for s in d["seeds"].values()]
        def change(tag,k):
            return diff(arms("lost",tag),arms(k,tag))
        for v in d["seeds"].values():
            assert not set(v["train"])&set(d["ids"]["natural"]+d["plan_ids"])
        trained.append([title,sum(arms("two")[0]["trials"]),f"{rate(arms('two')):.2f}",
                        f"{rate(arms('lost')):.2f}",change("natural","two"),change("natural","swap"),
                        paired_gain([v["distance"] for v in arms("two","plan")],[v["distance"] for v in arms("lost","plan")])])
        for tag in d["ids"]:
            if tag!="natural":
                others.append([title,tag,len(d["ids"][tag]),change(tag,"two"),change(tag,"swap")])
        p=load(f"partial-goal-{t}.json")
        assert set(p["seeds"])=={"117","941","2027"}
        v=lambda mode:[s["arms"][mode]["natural"] for s in p["seeds"].values()]
        o=load(f"partial-goal-oracle-{t}.json")
        oracle=lambda k:[s["natural"]["steps"]["0.3"][k] for s in o["seeds"].values()]
        controls.append([title,diff(v("cell"),v("ordinary")),diff(v("cell"),v("raw")),
                         diff(oracle("cell"),oracle("raw")),diff(oracle("cell"),oracle("full")),
                         change("natural","all"),change("natural","direction")])
        a=load(f"cert-decisions-{t}.json")["natural"]
        assert a["ids"]==q["ids"]
        diagnose.append([title,int(sum(a["wrong"])),int(sum(a["corrected"])),
                         auc(a["auc"]["lost"]["mistake"]),auc(a["auc"]["mse"]["mistake"]),
                         auc(a["auc"]["lost"]["recovery"]),auc(a["auc"]["changed"]["recovery"])])
        f=first["diagnostic"]["natural"]
        probe.append([title,diff([f["cell"]],[f["native"]]),diff([f["cell"]],[f["matched"]])])
    for mode,title in (("two","普通两步"),("lost","监督丢失的局部目标"),("swap","打乱监督方向")):
        p=load(f"partial-pixels-pusht-{mode}.json")
        assert set(p["scores"])=={"0","24","64"} and p["encoder_delta"]>0
        if mode=="two":
            base=p
        assert p["train"]==base["train"] and p["test"]==base["test"] and p["action_index"]==base["action_index"]
        assert not set(p["train"])&set(p["test"])
        assert p["scores"]["0"]==base["scores"]["0"]
        scores=p["scores"]
        experience.append([title,*[f"{rate([scores[str(i)]['imagined']]):.2f}" for i in (0,24,64)],
                           diff([scores["64"]["imagined"]],[base["scores"]["64"]["imagined"]]),
                           f"{rate([scores['64']['observed']]):.2f}"])
    return f"""# 一条实际轨迹能告诉 LeWM 哪些中间误差值得修吗？

**当前判断。** 一条日志确实能揭示完整目标打分掩盖的局部排序错误，但这个信号未能稳定改善实际动作选择。四个部署模型的训练对照中，只修正预测中间状态所丢失的方向，相对普通两步训练的双目标正确率差在 −0.06 至 +0.11 个百分点之间，四个区间都包含零。最有解释力的是投影方向的对照：沿候选预测的连线，原排序精确保持；换成随机方向，即使整目标排序正确，也很容易得到相反结论。当前证据不足以将这条损失作为通用训练方法。

## 方法

一条日志记录动作 $a$ 最终到达图像 $y$。即使其他候选动作的真实结果未知，也知道 $a$ 对这个目标能取得零距离。更强的一点是，对任何给定的单位方向 $v$，$a$ 同样实际到达了标量坐标 $v^T y$。因此可以在原图像预测整体得分正确时，检验预测是否仅因某些方向足够准确而掩盖了其他方向的偏差。

每次从原日志另取五条动作作为候选，只用 LeWM 为它们生成预测。设 $q_a$ 是已执行动作的预测终点，各替代动作预测为 $q_b$。投影误差为 $e_v=v^T(q_a-y)$，最近竞争者的投影距离为 $b_v=\\min_{{b\\ne a}}|v^T(q_b-y)|$。如果 $|e_v|>b_v$，模型在这个标量目标上把实际到达它的动作排在另一动作之后。不同动作可能同样到达目标，因此允许并列。

**唯一的训练改动**是分别用实测中间帧和模型预测的中间状态继续推演。只在实测中间帧能够通过上述比较、换成预测中间状态后失败的方向上，向预测中间状态传回 $(|e_v|-b_v)_+^2$ 的梯度。替代动作的距离和方向选择停止梯度。保留普通两步损失，把附加梯度的批次范数与中间预测的一步误差梯度匹配。训练方向取其他回合的真实潜位移。推理沿用 LeWM 原来的预测器和目标距离，没有新增参数。

这份监督有一个可明确指出的限度。给定同一条已记录轨迹，如果把两个未执行动作的真实终点互换，日志中的所有标量坐标都不变；但对于两个终点中的任意一个，哪条未执行动作更好随之改变。模型要学会这项区别，需要借助其他轨迹上的动作覆盖或动力学的可迁移结构。因此实验把“已达到的目标能发现判断矛盾”和“这个矛盾值得用于更新动力学”分别检验。

## 现象为什么既普遍又不够说明问题

每个任务的部署模型在 48 个留出起点上各比较六个分支。前三个百分数分别说明全向量判断通过的比例、在全向量已通过时运动方向上的失败率，以及换成随机方向后的失败率。“五个竞争者”表示任意一个超过已执行动作就计失败。“单个竞争者”使用五个对手的平均概率。最后一列是训练过程中普通两步对照的批次，分母为所有方向判断。

{table(["任务","完整目标通过 (%)","运动方向失败，五个竞争者 (%)","随机方向失败，五个竞争者 (%)","单个竞争者，几何预测 (%)","单个竞争者，随机实测 (%)","实测中间帧通过而预测中间帧失败 (%)"],geom)}

**一个精确的对照。** 记两条候选在达到同一目标时的预测残差为 $r,s$。均匀随机方向上的优劣翻转涉及 $(v^T(r-s))(v^T(r+s))>0$。两因子非退化时，概率精确等于 $1-\\angle(r-s,r+s)/\\pi$。表中每个任务都使用 8,192 个随机方向核对。另一个等式更直接：沿两条预测终点的连线 $v=(q_i-q_j)/\\|q_i-q_j\\|$ 投影时，两个标量平方距离之差**精确等于**原空间的平方距离之差，对任意目标成立。其余方向上的排序翻转可以是换了比较对象的几何结果。随机超平面的角度恒等式已有经典推导。[Charikar, STOC 2002](https://www.cs.princeton.edu/courses/archive/spr04/cos598B/bib/CharikarEstim.pdf)

## 核心训练结果

每任务从 112 个原始回合的池中按种子选 80 个，使用三段四帧窗口。冻结部署模型的编码器和预测主干，更新原预测头的最后一层。两组种子，48 次更新，所有方法共享数据、初值、批次、候选数、预测调用和学习率。数值为在两个物理目标间切换时两次都选对动作的比例。两个目标来自候选对以外的分支，且各自物理优势超过 0.01。差值单位为百分点；括号为按起点配对重采样 5,000 次的 95% 区间。长计划终距按物理执行结果统计，正数表示更接近目标。

{table(["任务","双目标反转数","普通两步 (%)","本方法 (%)","对普通两步","对打乱监督方向","较普通两步的五步计划终距下降 (%)"],trained)}

“打乱监督方向”把实测中间帧在哪些方向上通过判定的布尔标记，在同一窗口内重新分配。真实未来、候选动作、方向数与更新预算相同。另在共享候选动作和不同起点上检验，shared 中的起点与主表重叠。

{table(["任务","面板","起点","对普通两步（百分点）","对打乱方向（百分点）"],others)}

## 这些判断能否找出有物理后果的错误

对同一起点的一对候选，计算它们对各自实际到达目标丢失了多少个标量比较，再检查另两个目标的物理动作选择。AUC 只在同一起点内计算，0.5 表示无辨别力。“可恢复”专指原来选错、换入真实中间帧后两次都选对的比较。两种定位指标均使用真实结果，仅供分析。

{table(["任务","原来选错","其中可恢复","丢失方向定位错误 AUC","普通终点误差定位错误 AUC","丢失方向定位可恢复 AUC","所有变化方向定位可恢复 AUC"],diagnose)}

## 从原始像素重新训练

PushT 使用 64 个训练起点，每个仅公开一条真实日志，另 32 个起点评测六条真实轨迹。整网随机初始化，单种子、每批八条，同样的图像、被监督动作、训练次序、防塌缩正则和优化器。记录初始化、24 和 64 次更新。“输入真实终点图像”使用同一训练所得编码器，便于区分表征几何和学出的动力学。初始化时所有动作并列，两次公平打破并列的期望得分是 25%。64 次更新时三组在 788 个比较中分别答对 1、5、3 个，仍接近零正确率，无法据此推断充分训练后的性能。

{table(["训练","初始正确率 (%)","24 次更新 (%)","64 次更新 (%)","64 次对普通两步（百分点）","64 次输入真实终点图像 (%)"],experience)}

## 替代解释和复现

<details>
<summary>整目标对照、等长度修正和时间分段实验</summary>

先只使用整个已达到的目标做理想干预，求使已执行动作成为弱最优所需的最小共同平移。求解器用三个解析例和 32 个独立数值例核对；与循环投影的最大逐坐标差小于 $2\\times10^{{-15}}$。给定一个真实终点后，只在其他动作和其他目标上计分。

{table(["任务","最小平移对不修正（百分点）","对沿完整残差的等长度修正（百分点）"],probe)}

去掉“中间帧导致”的限定，直接用标量目标训练终点预测头，比较普通损失与沿相同方向直接回归。另允许读取各候选的实际终点，用同等长度（实际残差的 30%）的理想修正逐个移动预测，分别选择标量排名、方向回归和完整残差方向。最后两列回到上游训练，比较使用全部失败方向，或沿全部运动方向回归的对照。各列均为双目标正确率差，单位百分点。

{table(["任务","直接监督对普通","直接监督对方向回归","理想修正对方向回归","理想修正对完整残差","本方法对全部失败方向","本方法对全部方向回归"],controls)}

{partition_results()}

</details>

使用已执行计划诊断评分错误已有先例。用最小改动使已知解满足最优性，也属于逆优化。这里实际检验的是能否从一条日志提取在观测转为预测时丢失的方向判断，并用这个信号改善 LeWM 的训练。四个任务的测试面板曾用于本项目的前序研究，统计区间按起点聚类，均为探索性结果。正式闭环 CEM 和与 SADL 的同预算全量重训仍待验证。[Search or Scoring?](https://arxiv.org/abs/2611.25347) · [Inverse Optimization](https://pubsonline.informs.org/doi/10.1287/opre.49.5.771.10607)

[上游训练方法](training-study/lost_partial_goal.py) · [像素训练](training-study/partial_goal_pixels.py) · [投影几何](training-study/partial_goal_null.py) · [物理错误定位](training-study/certificate_decisions.py) · [直接监督](training-study/partial_goal.py) · [等长修正](training-study/partial_goal_oracle.py) · [整目标对照](training-study/achieved_cell.py)
"""


if __name__=="__main__":
    (HERE.parent/"LeWM-已达局部目标与中间误差监督.md").write_text(report(),encoding="utf8")
