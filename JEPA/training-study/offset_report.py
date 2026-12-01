"""Aggregate the paired readout and end-to-end tests of inherited rollout error."""
import numpy as np
from choice_report import fmt, load, ratio, table
from update_report import HERE, SEEDS, TASKS, improvement


def head_rows():
    primary, secondary, controls = [], [], []
    for task, name in TASKS.items():
        data = load(f"transport-offset-{task}.json")
        simpler = load(f"trace-offset-{task}.json")
        prefix = load(f"prefix-attribution-{task}.json")
        witness = load(f"offset-witness-{task}.json")
        assert data["ids"] == simpler["ids"] == prefix["ids"]

        def stack(file, arm, tag, key):
            return np.array([file["splits"][str(s)]["arms"][arm][tag][key] for s in SEEDS])

        for s in map(str, SEEDS):
            split = data["splits"][s]
            assert not set(split["fit"]) & set(split["cal"])
            for other in (simpler, prefix):
                assert all(split[k] == other["splits"][s][k] for k in ("fit", "cal"))
            for ids in data["ids"].values():
                assert not set(ids) & set(split["fit"] + split["cal"])
        for tag, ids in data["ids"].items():
            effect = stack(data, "inherited", tag, "effect")
            base = stack(data, "ordinary", tag, "effect")
            np.testing.assert_allclose(base, stack(simpler, "ordinary", tag, "effect"),
                                       rtol=3e-4, atol=2e-5)
            def diff(metric, control):
                return fmt(improvement(stack(data, "inherited", tag, metric), stack(data, control, tag, metric)))
            cond = None
            if task == "reacher":
                old = load("appearance-confirmation-reacher.json")
                alias = "primary" if tag == "shared" else tag
                assert old["ids"][alias] == ids
                for s in map(str, SEEDS):
                    assert old["splits"][s]["fit"] == data["splits"][s]["fit"]
                cond = stack(old, "conditional", alias, "effect")
            elif tag == "natural":
                old = load(f"action-moment-{task}.json")
                assert old["ids"]["primary"] == ids
                for s in map(str, SEEDS):
                    assert old["splits"][s]["fit"] == data["splits"][s]["fit"]
                cond = np.array([old["splits"][str(s)]["arms"]["conditional_ridge"]["rollout"]["imagined"]["effect_error"]
                                 for s in SEEDS])
            primary.append([name, {"natural":"原六动作", "shared":"共享八动作", "external":"另组起点"}[tag],
                            str(len(ids)), diff("effect","ordinary"), diff("effect","matched"), diff("effect","wrong"),
                            "—" if cond is None else fmt(improvement(effect,cond)), diff("regret","ordinary")])
        tag = "natural"
        controls.append([name, *[diff_for(data, arm, tag) for arm in ("constant","reverse_time")],
                         fmt(improvement(stack(simpler,"trace",tag,"effect"), stack(simpler,"ordinary",tag,"effect")))])
        w = witness["sets"][tag]
        assert w["ids"] == data["ids"][tag]
        witness_err = lambda k: np.array(w["scores"][k]["effect"])
        attrib = lambda k: stack(prefix,k,tag,"effect")
        secondary.append([name, fmt(improvement(witness_err("prefix"),witness_err("native"))),
                          fmt(improvement(witness_err("prefix"),witness_err("all_real"))),
                          fmt(improvement(attrib("prefix"),attrib("ordinary"))),
                          fmt(improvement(attrib("prefix"),attrib("wrong")))])
    return primary, controls, secondary


def diff_for(data, control, tag):
    def errors(arm):
        return np.array([data["splits"][str(s)]["arms"][arm][tag]["effect"] for s in SEEDS])
    return fmt(improvement(errors("inherited"), errors(control)))


def swapped_geometry():
    rows, scales = [], []
    for task in ("reacher","tworooms"):
        swap = load(f"offset-decision-{task}.json")
        fitted = load(f"transport-offset-{task}.json")
        for tag in ("natural","external"):
            parts = [swap[str(s)][tag] for s in SEEDS]
            assert all(p["ids"] == fitted["ids"][tag] for p in parts)
            def error(pos,shape):
                return np.mean([p["regret"][pos+"/"+shape] for p in parts],axis=0)
            a,b = "ordinary","inherited"
            aa,bb = error(a,a),error(b,b)
            for arm,combined in ((a,aa),(b,bb)):
                original = np.mean([fitted["splits"][str(s)]["arms"][arm][tag]["regret"] for s in SEEDS],axis=0)
                np.testing.assert_allclose(original,combined,atol=1e-7)
            ab,ba = error(a,b),error(b,a)
            position = ((ba-aa)+(bb-ab))/2
            relative = ((ab-aa)+(bb-ba))/2
            np.testing.assert_allclose(position+relative,bb-aa,atol=1e-12)
            rows.append([TASKS[task],"原六动作" if tag=="natural" else "另组起点",
                         fmt(ratio(-position,aa)),fmt(ratio(-relative,aa)),fmt(ratio(aa-bb,aa))])
            scaled = []
            for metric in ("effect","regret"):
                def value(shape,size):
                    return np.mean([p["scale_swap"][shape+"/"+size][metric] for p in parts],axis=0)
                start,end = value(a,a),value(b,b)
                size_part = (value(a,b)-start+end-value(b,a))/2
                shape_part = (value(b,a)-start+end-value(a,b))/2
                np.testing.assert_allclose(size_part+shape_part,end-start,atol=1e-12)
                scaled.extend([fmt(ratio(-size_part,start)),fmt(ratio(-shape_part,start))])
            scales.append([TASKS[task],"原六动作" if tag=="natural" else "另组起点",*scaled])
    return rows, scales


def cold_rows():
    rows, details = [], []
    for task in ("reacher", "tworooms"):
        phys = load(f"transition-physics-{task}.json")
        arms = {}
        reference = None
        for arm in ("ordinary", "inherited", "wrong"):
            records = [load(f"offset-pixels-{task}-{seed}-48-{arm}.json") for seed in SEEDS]
            values = {k: [] for k in ("regret", "success", "error", "effect", "energy")}
            for s,r in zip(SEEDS,records):
                assert r["seed"] == s and r["steps"] == 48 and r["encoder_delta"] > 0
                assert r["plans"] == phys["groups"]
                selections = [r[k] for k in ("train","validation","plans")] + [r["branch"]["ids"]]
                if reference is None:
                    reference = selections
                assert selections == reference
                assert len(set(sum(selections[:3],[]))) == sum(map(len,selections[:3]))
                assert not set(selections[0]) & set(selections[-1])
                score = np.asarray(r["scores"]["cost"])
                tie = score == score.min(1,keepdims=True)
                for k in ("error","success"):
                    values[k].append((np.asarray(phys[k])*tie).sum(1)/tie.sum(1))
                br = r["branch"]
                for k,field in (("effect","effect_error"),("energy","effect_energy"),("regret","regret")):
                    values[k].append(br[field])
            arms[arm] = {k:np.asarray(v) for k,v in values.items()}
            a = arms[arm]
            details.append([TASKS[task],{"ordinary":"普通三步","inherited":"本方法","wrong":"错配轨迹"}[arm],
                            str(len(reference[-1])), " / ".join(f"{v:g}" for v in a["success"].sum(1)),
                            f"{a['regret'].mean():.4f}",f"{a['error'].mean():.4f}",
                            " / ".join(f"{v:.3f}" for v in a["effect"].sum(1)/a["energy"].sum(1)),
                            " / ".join(f"{r['scores']['rank']:.1f}" for r in records)])
        for label,key in (("普通三步","ordinary"),("错配轨迹","wrong")):
            a,b = arms["inherited"],arms[key]
            ds=(a["success"]-b["success"]).mean(0)
            rows.append([TASKS[task],label,fmt(improvement(a["regret"],b["regret"])),
                         fmt(improvement(a["error"],b["error"])),fmt(ratio(ds,np.ones(len(ds))))])
    return rows, details


def stationary_rows():
    rows = []
    for task,name in TASKS.items():
        d = load(f"attained-stationarity-{task}.json")
        ref = load(f"prefix-attribution-{task}.json")
        assert d["ids"] == ref["ids"]
        for tag in ("natural","external"):
            if tag not in d["ids"]:
                continue
            def arr(mode,metric):
                return np.array([d["splits"][str(s)]["arms"][mode][tag][metric] for s in SEEDS])
            for seed in map(str,SEEDS):
                assert d["splits"][seed]["fit"] == ref["splits"][seed]["fit"]
            np.testing.assert_allclose(arr("ordinary","effect"),np.array([
                ref["splits"][str(s)]["arms"]["ordinary"][tag]["effect"] for s in SEEDS]),rtol=3e-4,atol=2e-5)
            values = [fmt(improvement(arr("action",metric),arr(ctrl,metric))) for metric,ctrl in
                      (("effect","ordinary"),("regret","ordinary"),("regret","wrong"),("regret","repeat"),("regret","matched"))]
            values.append(fmt(improvement(arr("action_at_ordinary_norm","regret"),arr("ordinary","regret"))))
            rows.append([name,"原六动作" if tag=="natural" else "另组起点",f"{d['half_step_cosine']:.4f}",*values])
    return rows


def report():
    primary, controls, secondary = head_rows()
    physical, raw = cold_rows()
    swapped, scale = swapped_geometry()
    body = [
        "# LeWM 小实验 · 多步预测该怎样给一次早期失误分配训练信号？",
        "**判断：保留这一训练实验，淘汰这条损失作为主算法。** Reacher 从像素训练后，选错动作造成的额外物理距离比错配对照少 4.60%，比普通三步少 2.55%，后一项区间跨零。TwoRoom 比普通三步多 14.07%，95% 配对区间为多 6.01% 至 23.04%。两个任务的五步物理终点误差均未显示改善。现在的证据支持早期误差的传播方向带有信息，尚不足以支持把沿这个方向的全部残差从多步训练中消去。",
        "等长误差沿不同方向传播会产生不同后果。这里考察一个更具体的训练假设：一次早期失误可能在三步损失里连续出现；如果单步监督已要求模型修好源头，后续步骤还能从剩下的误差中学到什么？",
        "## 候选方法",
        "用日志里的四帧、三个动作做普通三步滚动，得到预测序列 p。只把第一步预测换成同一条日志里的真实编码，再执行完全相同的后两个动作，得到 q。令 T = q − p，r = z − p。T 是一次替换在三个时刻留下的位移，把三步拼成一个向量，每个样本共享一个系数。",
        "保留 LeWM 单步预测、SIGReg 及原有网络。把三步辅助损失换成 minᵦ ‖r − βT‖²，按元素数取平均。每条轨迹独立计算 β = ⟨r,T⟩ / ‖T‖²；T 为零时取零。训练时对 T 和 β 停梯度。相对普通三步训练，方法多两次无梯度预测，推理计算与原模型相同。物理状态、模拟器分叉和规划标签只用于检验。",
        "固定 T 时，最小化精确消去 r 在 T 上的投影，因此 r 与 r+cT 给出相同的辅助损失。若后两步动力学在所访问状态上完全准确，整段误差都由第一步引起，则替换后 q=z，辅助损失为零，第一步仍有原有单步监督。这个极限给出方法的动机，也暴露它的弱点：后面新产生的误差只要恰好沿 T，同样会被消去。一个干预只能给出一个方向，不能辨识同方向误差的来源。",
        "## 从原始像素随机初始化",
        "Reacher、TwoRoom 各取 64 条训练轨迹，另留 32 条验证轨迹。三组用相同的随机初值、窗口、AdamW、梯度裁剪和 48 次更新，每批 8 窗，每窗 4 帧。视觉编码器、动作编码器、预测器和投影一起更新。普通三步组、按窗口配对的本方法、在批内把 T 移给另一条轨迹的错配组三者执行同样数量的前向计算。每任务三个种子 117、941、2027，共 18 次训练，无模型检查点。",
        "分叉额外距离衡量选出的动作与最佳可选动作差多少。目标来自另一条真实分支，产生该目标的动作被排除。另有五步规划小测，每个任务 57 个起点，每个起点从六条计划选一条，读取已回放的物理误差与成功标记。正值有利；成功率用百分点，其余用相对降幅（%）。区间为固定三种子先按起点平均、再配对重抽 5000 次的 95% 区间。",
        table(["任务","本方法对照","物理分叉额外距离降幅","五步物理误差降幅","五步成功率差"],physical),
        table(["任务","训练","分叉起点","各种子五步成功数 / 57","平均分叉额外距离","平均五步物理误差","各种子动作差误差 / 真实动作差能量","编码有效秩"],raw),
        "两个任务、三个种子中，各组归一化动作差误差均大于 1。48 步时，模型预测的动作差甚至比给所有动作相同位移的参照误差更高。这给小试的反向结果划定了范围：它发生在从头训练的早期，完整预算下的表现仍未知。",
        "分叉动作差误差以同一起点各动作的平均编码为中心计算，零表示所有相对位移都预测正确。各模型使用自身编码器归一化，数值仍受表征改变影响；完全预测零动作差时该比值恰为 1。物理指标可以直接跨模型比较。Reacher 的 43 个分叉起点也在 57 个五步起点中，TwoRoom 的两组评测起点互不重叠。Reacher 在五步候选中仅 5 个起点同时包含成功和失败计划，TwoRoom 有 43 个，故同时给出连续误差。",
        "## 部署模型预测头",
        "冻结编码与特征，对最后一个线性层做带岭惩罚的小样本拟合。每任务 112 条轨迹，按轨迹划为 80 条训练、32 条选择正则强度及更新幅度，重复三种划分。各组对事实终点使用相同校准准则。普通拟合和投影使用相同的单步与三步令牌；等幅对照把普通更新缩放至本方法的参数范数。强对照沿用此前直接拟合事实终点的条件岭回归。自然动作、共享动作与另组起点分别报告；同一批起点更换动作集合不能视为独立重复。",
        table(["任务","分叉组","起点","动作差对普通","对等幅","对错配","对先前条件岭回归","物理额外距离对普通"],primary),
        "Reacher 另组 43 个起点中，36 个起点的动作差误差下降。物理额外距离的三种子均值从 0.02550 增至 0.02889 个任务容差单位。逐起点看，5 个恶化、1 个改善、37 个持平；其中 3 个同时出现动作差预测改善与物理选择恶化。13.33% 的相对变化由这 6 个起点贡献。",
        "同一个冻结编码器内，把一组预测终点拆成绝对中心和相对中心的动作位移。互换两种训练所得的中心或位移，重新选择动作并查真实物理距离。分别在两种替换顺序下求边际贡献，再取平均，两项精确加总为总改变量。分解只定位两组预测在既有测试面板的决策差异。",
        table(["任务","分叉组","替换中心的贡献（%）","替换动作位移的贡献（%）","总物理额外距离降幅（%）"],swapped),
        "进一步固定普通模型的中心，把整组动作位移分为一个共同的范数及归一化后各动作的配置。再次交换并平均两个替换顺序。配置包括方向以及不同动作彼此的相对长度。物理列的两项只加总到固定中心下的变化。",
        table(["任务","分叉组","动作差误差 · 范数贡献","动作差误差 · 配置贡献","物理距离 · 范数贡献","物理距离 · 配置贡献"],scale),
        "下表固定自然动作组，比较保留同一方向但重复第一步位移、倒放方向的时间顺序，以及直接减去各窗口的时间均值。前三列均是动作差误差的相对降幅。",
        table(["任务","本方法对重复首步","本方法对时序倒放","简单减时间均值对普通"],controls),
        "前缀另测在第三个动作执行之前，仅用第二帧预测残差估计传播强度。前两列允许测试时看到先前的额外观测，后两列只用它构造训练目标，推理输入与原预测器一致。这一对照区分利用额外观测的收益和把规律学进参数的收益。",
        table(["任务","观测修正对自由滚动","观测修正对完整真实前缀","训练目标修正对普通","训练目标修正对错配系数"],secondary),
        "## 补充检验 · 用已达目标选择该修的方向",
        "针对动作差预测改善而选动作受损的结果，单独检验一种训练信号。以日志真实终点为目标，已执行的三个动作在确定性回放中达到零距离。若终点映射可微，真实目标代价沿首个动作块任意方向的一阶变化为零。模型端对应的条件是 Jᵀ(p−z)=0，其中 J 是预测终点对首个动作块的雅可比。沿单个随机控制方向 v，先计算归一化的 Jv，再增加终点残差沿该方向的平方投影。此条件对已达目标成立，无需假定示范者了解给定任务的最优策略；有过程噪声时不能直接解释为期望代价的最优性。",
        "冻结部署模型估计动作方向，标准化动作坐标内用 RMS 为 0.01 的双边扰动近似导数。保持基础事实损失，在 80 条训练轨迹上精确拟合最后一层；投影损失乘潜变量维度，对各向同性的随机单位方向，其期望等于普通平方误差。对照包括再加一次普通终点损失、错配方向及等更新范数。余弦为抽查 24 个窗口时与半步长导数的中位相似度。训练成功的必要条件是已达日志目标提供的方向能泛化到其他目标；原理本身只保证前者。利用局部最优条件监督学习在逆最优控制中已有先例。[Levine 与 Koltun](https://arxiv.org/abs/1206.4617) · [实现](training-study/attained_stationarity.py)",
        table(["任务","分叉组","半步余弦","动作差对普通","物理距离对普通","物理距离对错配","物理距离对重复终点","拉齐到方法范数","拉齐到普通范数"],stationary_rows()),
        "已达目标驻点约束在 Reacher 原六动作组比普通训练减少 17.75% 的物理额外距离，换到另一组起点和动作后点估计转为增加 20.63%，区间跨零。TwoRoom 的两个点估计都偏向有利，PushT 和 Cube 缺少稳定收益。它给出了一个可由日志推导的方向，但现有结果不支持用这项补充方案替代主方案并扩大训练。",
        "## 原创性与证据边界",
        "该设计对应 ICLR skill 中把已知结构变成学习约束的模式。具体待检验的贡献是用一次事实中间帧替换测出整条传播方向，再决定哪些多步误差应参与梯度。最小二乘消元有经典先例，系统辨识也研究过多步模拟中初态与动力学误差的耦合。上述推导和小试均无法证明全球首创或优于 SADL。[变参投影原文](https://doi.org/10.1137/0710036) · [基于编码器的非线性系统辨识](https://arxiv.org/abs/2012.07721)",
        "SADL 从投影器归一化遮蔽编码器共享分量出发，预测哪些表示差异会丢失，再直接约束编码器。作者报告十个种子上的塌缩率从 50% 到 0%。本方法提出可消去的时间方向，跨任务证据与 SADL 尚有距离；本轮没有做两者同预算直接比较。[SADL 原文](https://arxiv.org/abs/2611.21596)",
        "两项冷启动任务依据预测头结果挑选。相同评测面板已参与过此前探索，区间未校正多重比较，也未覆盖训练种子的总体不确定性。48 次更新只能比较小预算优化的早期行为。原始数据集未写入，本轮只持久化小型统计和用于物理评估的回放图像。",
        "同一个损失可从原训练脚本用 Hydra 覆盖项 `+loss.rollout=inherited` 启用。本机精简环境缺 Hydra、Lightning、stable-pretraining、stable-worldmodel，官方训练器未在本轮启动。部署的 CPU 入口用 `local_cpu.py train --rollout inherited` 在原 PushT 样例上完成一步，编码器确有更新，临时检查点已清理。等价性校验在同一输入上逐项比较了三组实验实现与抽出的公共函数，损失、图像表征梯度、动作表征梯度、末层权重梯度完全相等。完整训练入口应在官方依赖齐备的环境验证。",
        "[训练损失](le-wm/rollout_loss.py) · [像素小试](training-study/offset_pixels.py) · [预测头对照](training-study/transport_offset.py) · [统计复核](training-study/offset_report.py)",
    ]
    (HERE.parent/"LeWM-早期误差传播与从头训练实验.md").write_text("\n\n".join(body)+"\n",encoding="utf-8")


if __name__ == "__main__":
    report()
