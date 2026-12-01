"""Rebuild the Chinese experiment note from episode-level measurements."""
from pathlib import Path
import numpy as np
from update_report import HERE, TASKS, SEEDS, improvement, load


def row(cells):
    return "| " + " | ".join(cells) + " |"


def table(header, rows):
    return "\n".join([row(header),row(["---"]*len(header)),*rows])


def effect(after, before, ci=False):
    value, lo, hi = improvement(np.asarray(after), np.asarray(before))
    return f"{value:+.2f} [{lo:+.2f}, {hi:+.2f}]" if ci else f"{value:+.2f}"


def by_episode(v):
    a = np.asarray(v)
    assert a.shape == (5,48) and np.isfinite(a).all()
    return a.mean(0)


def main():
    proximal, cross, reference, treated, gradient, alternatives, sham = ([] for _ in range(7))
    for task, name in TASKS.items():
        primary = load(f"learnable-repair-{task}.json")
        repeat = load(f"learnable-repeat-{task}.json")
        path = load(f"path-repair-{task}.json")
        span = load(f"repair-span-{task}.json")
        feedback = load(f"feedback-repair-{task}.json")
        label = load(f"intervention-label-{task}.json")
        trained = load(f"intervention-sgd-{task}.json")
        assert (set(primary["ids"]) == set(repeat["ids"])) if task == "pusht" else not set(primary["ids"]).intersection(repeat["ids"])
        for split, data, tag in (("primary",primary,"A"),("repeat",repeat,"B")):
            ids = data["ids"]
            assert len(ids)==48 and len(set(data["train"]))==112 and not set(ids).intersection(data["train"])
            assert all(expt["eval"][split]["ids"]==ids for expt in (span,label,trained))
            assert path["ids"][split]==ids and feedback["settings"]["deployed"]["eval"][split]["ids"]==ids
            setup = [name, tag]
            p = data["probe"]
            proximal.append(row(setup + [effect(p["predictable"][k],p["native"][k],True) for k in ("one","transport","next")]))
            sham.append(row(setup+[effect(p["predictable"]["next"],p[key]["next"],True) for key in ("bias","wrong_episode")]))
            native = np.asarray(p["native"]["next"])
            transport = np.subtract(p["native"]["transport"],p["predictable"]["transport"])
            total = native-np.asarray(p["predictable"]["next"])
            cross.append(row(setup + [effect(native-v,native,True) for v in (transport,total-transport,total)]))
            ordinary = by_episode(data["folded_ridge"])
            np.testing.assert_allclose(by_episode(data["native"]),by_episode(path["native"][split]),rtol=2e-5,atol=1e-6)
            solved = {k:by_episode(v) for k,v in label["eval"][split]["mse"].items()}
            np.testing.assert_allclose(ordinary,solved["calibration"],rtol=2e-5,atol=1e-6)
            reference.append(row(setup+[effect(ordinary,by_episode(data["native"]),True)]))
            treated.append(row(setup+[effect(solved["joint"],solved[k],True) for k in ("calibration","wrong","constant")]))
            def arm(k):
                return np.mean([by_episode(r["mse"][split]) for r in path["arms"][k]],0)
            measured = trained["eval"][split]["mse"]
            def matched(k):
                return np.mean([by_episode(measured[f"{k}_{s}"]) for s in SEEDS],0)
            gradient.append(row(setup+[effect(matched("joint"),v,True) for v in (matched("calibration"),matched("wrong"),matched("constant"),arm("two"))]))
            s = {k:by_episode(v) for k,v in span["eval"][split]["mse"].items()}
            f = {k:by_episode(v) for k,v in feedback["settings"]["deployed"]["eval"][split]["mse"].items()}
            alternatives.append(row(setup+[effect(arm("path"),arm("two")),effect(arm("path"),arm("double")),
                effect(s["recursive"],s["wrong"]),effect(f["counterfactual"],f["observed"])]))

    doc = [
        "# LeWM 训练实验 · 一次可预见的修正，值多少未来误差？",
        "四个已部署模型的中间帧误差都含有可从历史预测的部分。只改一次中间帧，三个任务在两组轨迹上都改善了真实后继帧的潜变量预测。TwoRoom 的效果接近零。进一步把后继反馈写进训练标签，尚未得到稳定超越普通校准与打乱对照的方法。",
        "## 1. 先确认训练时有可用的信号",
        "冻结每个任务原有的编码器和预测器。用前两帧及其动作预测第三帧，在原预测头最后一个线性层之前取特征。训练集按轨迹交叉验证岭回归，拟合真实第三帧编码减原预测的残差。测试时只从前缀估计修正量。用同一动作、同一个冻结预测器读取修正前后的第三帧。这里的“真实下一帧”均指原视频观测经冻结编码器得到的潜变量。",
        "每项均为相对误差降幅（%），正值有利。方括号是固定训练样本下配对轨迹自助法的 95% 区间。传播差距指模型读取预测中间帧与读取真实中间帧时，两个后继输出之间的平方距离。各列的分母分别是原模型相应指标。",
        table(["任务","样本组","中间帧","传播差距","真实下一帧"],proximal),
        "同一真实下一帧指标下，对照一给每条样本训练集平均修正，对照二把正确幅度和方向作为一个整体移到另一条测试轨迹上。",
        table(["任务","组","相对常数修正","相对错配修正"],sham),
        "## 2. 为什么 TwoRoom 的中间帧大有改善，下一帧却几乎没变",
        "令 $p_0,p_1$ 为读取原始、修正后中间帧得到的后继，$t$ 为读取真实中间帧得到的后继，$y$ 为实际后继帧编码。平方损失给出逐样本恒等式（内积和范数按维度取平均）。",
        "$$\\|p_0-y\\|^2-\\|p_1-y\\|^2 = \\underbrace{\\|p_0-t\\|^2-\\|p_1-t\\|^2}_{A} + \\underbrace{2\\langle p_0-p_1,t-y\\rangle}_{B}.$$",
        "A 衡量修正后是否更接近读取真实中间帧时的预测。B 衡量修正产生的输出位移与模型在真实输入上的预测残差如何相互作用。两项共用原模型的真实下一帧 MSE 作分母，因此可以相加。B 由两项记录的风险差反推。",
        table(["任务","组","A（百分点）","B（百分点）","合计（%）"],cross),
        "## 3. 固定候选方法：让真实后继决定一次可预见修正的幅度",
        "对每条训练轨迹，用其他折拟合的预测头给出方向 $r$。分别让原模型读取 $p$ 和 $p+r$，测出后继变化 $d=F(p+r)-F(p)$。设 $e=z-p$、$q=y-F(p)$。在同一可实现方向上，同时最小化当前帧与下一帧的误差。若后继在这段路径上近似线性，最优幅度有闭式解。",
        "$$s_1=\\operatorname{clip}_{[0,1]}\\frac{\\langle r,e\\rangle}{\\|r\\|^2},\\qquad s_{12}=\\operatorname{clip}_{[0,1]}\\frac{\\langle r,e\\rangle+\\langle d,q\\rangle}{\\|r\\|^2+\\|d\\|^2}.$$",
        "它们分别最小化当前项及当前项加后继项。实际训练标签取 $z+(s_{12}-s_1)r$，保留真实观测的其他分量。修正方向为零时标签自然退化为观测。推理只调用原模型。系数的最优性只适用于这条固定线段和仿射近似，不能推出训练后五步预测必然改善。",
        "在训练窗口实际读取 $p+s_{12}r$，与线性插值结果核对。四个任务的近似误差 RMS 相对后继实际位移 RMS 为 0.21%–2.99%。这只检查线段上的计算近似，不能替代留出轨迹上的训练检验。",
        "以原最终线性层、同一批特征和同一岭惩罚拟合标签。三项对照分别使用真实观测、跨轨迹打乱的幅度差、训练集统一平均幅度差。下表比较从一帧真实观测开始的连续五步平均 MSE。打乱保留整条轨迹三个窗口的幅度差分布。",
        table(["任务","组","相对普通校准（%）","相对打乱幅度差（%）","相对统一幅度差（%）"],treated),
        "TwoRoom 是最容易误判的例子。逐轨迹决定幅度相对普通校准能改善两组五步结果，但训练集的统一幅度差也能得到接近的收益。数据支持调整整体修正强度，未能证明必须判断每条轨迹的后继。",
        "再用 AdamW 做 48 次等更新步数检验。三个固定种子，同一初始预测头和相同小批次。标签组共享原始单步损失并在中间帧施加等权额外监督；普通两步组的额外监督直接作用于真实后继帧。复算单步对照的逐轨迹结果，并与原两步实验的配套单步记录数值核对。没有做等墙钟成本匹配。",
        table(["任务","组","相对普通标签（%）","相对打乱（%）","相对统一幅度差（%）","相对普通两步（%）"],gradient),
        "## 4. 哪部分收益可以由简单解释覆盖",
        "把第一节的普通岭回归修正直接合并到原输出层，每一步都使用同一输出头。下面只比较它与部署时的原权重；这个结果给后续方法设立了强基线。",
        table(["任务","组","五步 MSE 降幅（%）"],reference),
        "其他探索也保留失败的对照。路径法在修过的前缀上只拟合尚欠的修正量；重复补偿对照再次施加整份修正。三方向法用三种可实现的权重改动拟合轨迹；错配对照打乱拟合这些改动的轨迹。反馈法仅在自回归步补偿读取预测前缀造成的偏移；直接监督对照使用同容量拟合真实后继。各列比较同一组中所列候选相对其对照的五步 MSE 降幅。",
        table(["任务","组","路径 / 普通两步","路径 / 重复补偿","三方向 / 错配","反馈 / 真实后继"],alternatives),
        "## 5. 取样、复核与结论边界",
        "每个任务 112 条训练轨迹，每条取三个相邻四帧窗口。A、B 各 48 条，均与训练轨迹分离。PushT 两组为同一批 48 个演示来源的不同渲染，其他三项两组轨迹不重叠。两组都在此前项目探索中使用过。区间以轨迹为单位重采样 5000 次，先对同一轨迹的窗口、预测步长或训练种子取平均，没有校正探索中多次比较。",
        "所有结果来自已部署视觉编码器的固定潜变量。候选方法只更新最终预测层。覆盖四个任务、一次单点干预和五步离线预测；端到端从头训练、规划成功率及 SADL 同协议比较仍待检验。",
        "复算入口分别为[修正量与单点干预](training-study/learnable_repair.py)、[固定候选训练](training-study/intervention_label.py)、[路径训练](training-study/path_repair.py)、[三方向实验](training-study/repair_span.py)、[反馈实验](training-study/feedback_repair.py)和[本报告生成器](training-study/learnable_report.py)。",
    ]
    dest = Path(HERE).parent / "LeWM-可学习修正实验.md"
    dest.write_text("\n\n".join(doc)+"\n", encoding="utf-8")


if __name__=="__main__":
    main()
