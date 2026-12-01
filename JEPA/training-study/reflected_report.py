"""Write the evidence for the reflected-target experiment from per-episode results."""
import numpy as np
from single_center_report import HERE,load,table,rate,diff


def paired_gain(before,after):
    a=np.mean(np.atleast_2d(before),axis=0)
    b=np.mean(np.atleast_2d(after),axis=0)
    assert len(a)==len(b)
    weights=np.random.default_rng(72005).multinomial(len(a),np.full(len(a),1/len(a)),5000)
    ratios=100*(1-(weights@b)/(weights@a))
    lo,hi=np.quantile(ratios,[.025,.975])
    return f"{100*(1-b.sum()/a.sum()):+.2f} [{lo:+.2f}, {hi:+.2f}]"


def report():
    history,diagnosis,fits,plans,controls,planes=[],[],[],[],[],[]
    for task,name in (("reacher","Reacher"),("pusht","PushT"),("cube","Cube"),("tworooms","TwoRoom")):
        h=load(f"causal-prefix-{task}.json")["2"]
        def hist(k):
            return [s["arms"][k]["natural"] for s in h["splits"].values()]
        history.append([name,diff(hist("error"),hist("ordinary")),diff(hist("revision"),hist("ordinary")),
                        diff(hist("velocity"),hist("ordinary"))])
        geom=load(f"reflection-geometry-{task}.json")
        learn=load(f"reflected-targets-{task}.json")
        for panel,title in [("natural",name)]+([("confirmation",name+" 独立起点")] if task=="cube" else []):
            g=geom[panel]["arms"]
            # The independent Cube geometry panel is the immediate fork; training's confirmation
            # panel is one block later. Treat them as distinct outcomes.
            diagnosis.append([title,sum(g["native"]["trials"]),f"{rate([g['native']]):.2f}%",
                    *[diff([g[k]],[g["native"]]) for k in ("actual","odd","even","training_bank")]])
            def score(k):
                return [s["arms"][k]["branches"][panel] for s in learn["splits"].values()]
            fits.append([title,f"{rate(score('two')):.2f}%",*[diff(score(k),score("two")) for k in ("odd","odd_centered","full","wrong")]])
        def values(mode,field):
            return [s["arms"][mode][field] for s in learn["splits"].values()]
        plans.append([name,paired_gain(values("two","trajectory_mse"),values("odd","trajectory_mse")),
                      paired_gain(values("full","trajectory_mse"),values("odd","trajectory_mse")),
                      paired_gain(values("two","distance"),values("odd","distance")),
                      f"{100*(np.mean(values('odd','success'))-np.mean(values('two','success'))):+.2f}"])
        controls.append([name,round(100*np.mean([r["even_energy_ratio"] for r in learn["splits"].values()]),2),
                         round(100*np.mean([r["odd_predictability"] for r in learn["splits"].values()]),2),
                         paired_gain(values("two","label_power"),values("odd","label_power"))])
        plane=load(f"observed-state-plane-{task}.json")["natural"]
        arms=plane["arms"]
        planes.append([name,round(100*np.mean(plane["share"]),1),
                       paired_gain(arms["remove_normal"]["mse"],arms["remove_tangent"]["mse"]),
                       paired_gain(arms["wrong_normal"]["mse"],arms["wrong_tangent"]["mse"]),
                       paired_gain(arms["cross"]["mse"],arms["phase"]["mse"]),
                       diff([arms["retract"]],[arms["native"]])])
    scratch=[]
    phys=load("transition-physics-tworooms.json")
    def metrics(mode):
        x=load(f"motion-pixel-tworooms-117-24-reflect-{mode}.json")
        assert x["plans"]==phys["groups"] and not set(x["train"])&set(x["plans"]+x["test"]+x["branch"]["ids"])
        costs=np.array(x["scores"]["cost"])
        picks=costs==costs.min(1,keepdims=True)
        def result(key):
            return (picks*np.array(phys[key])).sum(1)/picks.sum(1)
        return result("success"),result("error"),x
    _,base_distance,base=metrics("two")
    for arm,name in (("two","普通两步"),("odd","去奇分量"),("full","去完整修正"),("wrong","错配奇分量")):
        ok,d,x=metrics(arm)
        for key in ("train","test","plans"):
            assert x[key]==base[key]
        assert x["branch"]["ids"]==base["branch"]["ids"]
        scratch.append([name,f"{ok.sum():g}/{len(ok)}",paired_gain(base_distance,d),
                        paired_gain(base["branch"]["regret"],x["branch"]["regret"]),
                        f"{np.sum(x['scores']['mse'])/np.sum(x['scores']['copy']):.3f}"])
    doc=f"""# LeWM 训练中的误差反射实验

**结论。** 去除中间误差传播中会变号的部分，使部署模型重新拟合预测头后的五步潜状态误差在 PushT、Cube 和 TwoRoom 分别下降 4.47%、3.17% 和 7.55%。但只使用真实中间帧、少做一次前向的对照取得了相近结果，四个任务都未显示反射步骤有独立优势。TwoRoom 的像素从头训练中，反射、完整修正和打乱修正三组在 57 个起点上逐个选择了相同的动作计划。这项候选目前不适合作为方法论文主线。

## 需要解释的现象

早期误差的方向会影响后续预测。上轮在 PushT 的重复起点上，用实测误差修复新动作有明显收益，移除相同起点后收益大幅缩小。本轮检验是否能从普通单轨迹训练样本中提取误差方向的信息，让模型在未见起点上受益。所有训练样本来自现有四个数据集。

先在已部署模型上做因果时间顺序对照。所有方法在预测时都已看到三帧、真实历史动作和对应的一步原生预测。给普通回归头相同的当前状态和候选预测，再分别补上上一帧实测预测误差、这一误差经未来动作传播得到的修正、或最近两帧的位移。每次只用过去的信息。此处评测之后的两个预测步，主指标是两个相反目标都改选正确动作的比例，差值单位为百分点。

{table(["任务","补上实测误差","补上预测修正","补上最近位移"],history)}

## 候选方法

在四帧训练窗口里，以前两帧和已执行动作为条件，预测中间帧嵌入 $m$；实际观测是 $z=m+e$。固定另一段已知动作，用同一个下游预测器 $F$ 分别读取 $m$、$m+e$、$m-e$，其余历史和动作均相同。定义

$$O(e)=[F(m+e)-F(m-e)]/2,\\quad E(e)=[F(m+e)+F(m-e)]/2-F(m).$$

恒有 $F(m+e)-F(m)=O(e)+E(e)$。$O$ 在翻转误差时变号，$E$ 保留原值。训练目标为原有单步预测和防塌缩项，加上 $\\|F(m)-[y-\\mathrm{{sg}}(O(e))]\\|^2$。$y$ 是已记录的真实后一帧嵌入。只在训练时额外计算真实与反射中间状态的两个输出，对修正项停止梯度。推理仍调用原始预测器。不需要到达反射点的真实轨迹；反射点可能位于表示流形以外，不能视为实际可达状态。

**理论成立的条件。** 给定预测时可知的信息 $X$（包括动作），冻结生成标签的模型。如果 $e$ 与 $-e$ 条件同分布，则 $\\mathbb E[O(e)\\mid X]=0$，减去 $O(e)$ 不改变最优平方损失条件均值。对向量取协方差的迹，标签方差的减少量为 $2\\operatorname{{tr}}\\mathrm{{Cov}}(y,O\\mid X)-\\operatorname{{tr}}\\mathrm{{Var}}(O\\mid X)$。它可以为负。联合更新编码器时，该陈述只针对固定参数下一次构造的目标。一般日志没有对称性保证，因此同时测试了从其他训练回合拟合其可预测均值、仅扣除剩余部分的对照。该校正的有效性仍取决于条件均值估计质量。

这一性质也给出了方法的上限。固定表示和教师、允许任意读出时，两种平方损失的最优预测精确相差 $-\\mathbb E[O(e)\\mid X]$。若无偏条件成立，能争取的是有限数据或计算预算下的估计效率；单凭这一公式无法推导更优的最终动作选择。要证明该算法有独立价值，需要同时胜过普通两步训练，以及只用真实中间帧、无需反射的完整修正对照。

## 未见起点上的机制干预

使用部署模型和原生物理回放，在同一前缀上改变中间状态，并在至少有 0.01 物理距离优势的目标反转上计分。理想干预读取测试时真正到达的中间帧。实际可用的对照从分离的 112 条训练轨迹里选八条误差方向，各取正负，用十六个预测的均值替换普通预测。所有区间按独立起点配对重采样，5,000 次。未进行多重比较校正。

这些评测面板曾用于项目的前序实验，区间属于探索性结果。反射标签的均值分析以重复采样为条件；前序四任务方向干预并不要求同一图像对应多个未来。

{table(["任务","反转数","原始正确率","真实中间帧","只补奇分量","只补偶分量","训练库正负方向均值"],diagnosis)}

## 在四个已部署模型上更改训练目标

每任务 112 条日志，每条取三个四帧窗口；按回合分为 80 条拟合和 32 条校准，使用三个预设划分。用相同数据、相同单步与两步特征、相同校准真实预测误差的规则，重新拟合预测头最后一层权重的增量。测试时把权重写回原预测器，重新自回归生成潜状态。这里的读出拟合固定了训练设计矩阵，与贯穿所有层的端到端优化有区别。错配对照保留修正项总体分布，在训练回合中把它配给另一条轨迹。

{table(["任务","普通两步正确率","去奇分量 vs 普通","先去可预测均值 vs 普通","去完整修正 vs 普通","错配 vs 普通"],fits)}

接着从单张初始图像预测五步，对六条预定计划执行 25 个原子动作后的物理距离和成功标准打分。距离和轨迹误差列报告相对普通两步的百分比改善，正数表示更低。成功率差为百分点。三个种子先在起点内平均，再重采样起点。这里的有限计划选择和官方闭环 CEM 是不同的任务设置。

{table(["任务","五步潜状态 MSE 相对普通改善","五步 MSE 相对完整修正改善","真实物理终距相对普通改善","物理成功率差"],plans)}

{table(["任务","偶分量能量/奇分量能量 (%)","已知前缀预测奇分量的 R² 相对零 (%)","去奇分量后的标签残差均方下降 (%)"],controls)}

最后一列是相对普通二步目标、以基础预测为参照的校准集残差均方变化。这个统计量包含偏差，不能据此认定条件方差下降或对称性成立。

## 从原始像素随机初始化

TwoRoom 选 64 个独立训练回合，每批八条，固定随机种子 117，端到端训练 24 次更新。四组共享初始权重、批次顺序、数据变换、优化器及辅助前向次数；唯一改变是从两步监督标签扣除哪一项。32 个回合评估预测，57 个起点评估真实计划，另外的物理分支评估新动作与目标。跨编码器比较采用相对复制首帧的误差比值。所有模拟器信息仅参与评测。

{table(["训练方法","真实计划成功数","真实终距相对普通改善 (%)","分支选择遗憾相对普通改善 (%)","预测/复制首帧 MSE"],scratch)}

## 复核与文献

另外检查能否从真实轨迹的几何形状识别该优先纠正的方向。在每个未见起点，用 112 条训练轨迹中距离实际中间帧最近的 24 条轨迹各取一帧，求局部主成分的前八个方向。分别消除等量的局部平面内、平面外误差，物理动作和后续图像都固定。再把不同起点的平面轮换，另用当前轨迹最近一次真实位移代替平面。三组差值衡量按所选方向修正后，下步预测 MSE 比修正等量正交误差降低多少。最后一列使用部署时可得的预测中间帧去选邻域，直接投影预测，评估动作选择。有限参考库得到的是局部线性近似，不能视为真实状态流形或精确切空间。[几何干预代码](training-study/observed_state_plane.py)

{table(["任务","平面内误差能量占比 (%)","优先修正平面内 (%)","换用其他起点平面 (%)","优先修正最近运动方向 (%)","直接投影的正确率差（百分点）"],planes)}

与对称采样传播非线性均值相关的已有工作包括无迹变换和 PILCO。这里检验的具体问题是能否用一条实际转移及其反射构造更好的 JEPA 两步训练标签；既有方法和当前实验均无法证明其首创性。[无迹变换](https://www.cs.ubc.ca/~murphyk/Papers/Julier_Uhlmann_mar04.pdf) · [PILCO](https://icml.cc/2011/papers/323_icmlpaper.pdf)

[历史误差对照](training-study/causal_prefix_repair.py) · [反射机制干预](training-study/reflection_geometry.py) · [训练目标和四任务读出实验](training-study/reflected_targets.py) · [像素随机初始化训练](training-study/motion_pixels.py) · [报告生成器](training-study/reflected_report.py)
"""
    (HERE.parent/"LeWM-中间误差反射与两步训练.md").write_text(doc,encoding="utf8")


if __name__=="__main__":
    report()
