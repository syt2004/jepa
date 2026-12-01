"""Score the logged-pair training rule and check its implied target on disjoint simulator pairs."""
import numpy as np
import torch
from choice_report import HERE, TASKS, SEEDS, load, table, fmt, improvement
from method_pilot import model_for
from crossed_logs import projected
from motion_train import choose


@torch.no_grad()
def signal(task, replication=False):
    original = "segment-validation-branches" if replication else "choice-branches"
    crossed = "crossed-repeat" if replication else "crossed-replay"
    with np.load(HERE / f"{original}-{task}.npz") as f, np.load(HERE / f"{crossed}-{task}.npz") as extra:
        np.testing.assert_array_equal(f["ids"], extra["ids"])
        pre, prefix, a, y, other = [torch.from_numpy(v) for v in (f["pre"], f["prefix"], f["branches"][:, 0], f["end"][:, 0], extra["other"])]
        mate = torch.from_numpy(extra["mate"])
    m = model_for(task, a.shape[-1] // 5).eval().requires_grad_(False)
    h = torch.cat([pre[:, :2], m.predict(pre[:, :2], m.action_encoder(prefix))[:, -1:]], 1)
    def forecast(last, history):
        ac = m.action_encoder(torch.cat([prefix, last[:, None]], 1))
        return m.predict(history, ac)[:, -1].double()
    p, q = forecast(a, h), forecast(a[mate], h)
    clean_p, clean_q = forecast(a, pre), forecast(a[mate], pre)
    i = torch.where(torch.arange(len(y)) < mate)[0]
    j = mate[i]
    observed_residual = ((y[j] - p[j]) - (y[i] - p[i]))
    true_effect = .5 * (other[i] - y[i] + y[j] - other[j])
    predicted_effect = .5 * (q[i] - p[i] + p[j] - q[j])
    desired = true_effect - predicted_effect
    actual = observed_residual
    teacher = .5 * (clean_q[i] - clean_p[i] + clean_p[j] - clean_q[j]) - predicted_effect
    proposed = projected(actual, teacher, "project")
    # Improvement at a unit step is the condition under which the proposed target itself is closer.
    norm = lambda x: x.square().sum(1).numpy()
    fit = [str(len(i)), f"{torch.nn.functional.cosine_similarity(actual,desired).median():.3f}",
            fmt(improvement(norm(desired - actual), norm(desired))),
            f"{100 * ((desired * actual).sum(1) > 0).double().mean():.1f}"]
    proxy = [fmt(improvement(norm(desired - proposed), norm(desired - c))) for c in
             (torch.zeros_like(actual), teacher, projected(actual, teacher, "matched_teacher"), projected(actual, teacher, "wrong"))]
    return fit, proxy


def report():
    training, physics, projection, checked, cold, transfer = [], [], [], [], [], []
    for task, name in TASKS.items():
        pack = load(f"crossed-logs-{task}.json")
        for label, ids in pack["test"].items():
            for arm in pack["arms"].values():
                assert set(map(str, SEEDS)) == set(arm)
                assert all(len(v[label]["effect"]) == len(ids) for v in arm.values())
            def score(arm, key):
                return np.asarray([pack["arms"][arm][str(s)][label][key] for s in SEEDS])
            def effect(key, base):
                return fmt(improvement(score("action", key), score(base, key)))
            training.append([name + (" 独立复验" if label == "replication" else ""), effect("effect", "two"),
                             effect("effect", "diagonal"), effect("effect", "context"), effect("effect", "mispaired"),
                             effect("regret", "two")])
        baseline, check = signal(task)
        physics.append([name, *baseline])
        checked.append([name, *check])
        if task == "tworooms":
            extra_base, extra_check = signal(task, True)
            physics.append([name + " 独立复验", *extra_base])
            checked.append([name + " 独立复验", *extra_check])
        other = load(f"crossed-project-{task}.json")
        assert other["train"] == pack["train"] and other["test"] == pack["test"]
        ridge = load(f"crossed-fit-{task}.json")
        assert ridge["train"] == pack["train"] and ridge["test"] == pack["test"]
        for label in other["test"]:
            def vals(arm, key):
                r = other["arms"][arm]
                assert set(r) == set(map(str, SEEDS))
                return np.asarray([r[str(s)][label][key] for s in SEEDS])
            for seed in SEEDS:
                np.testing.assert_allclose(other["arms"]["two"][str(seed)][label]["effect"],pack["arms"]["two"][str(seed)][label]["effect"],rtol=1e-6)
            proposed = vals("project", "effect")
            projection.append([name + (" 独立复验" if label == "replication" else ""),
                               *[fmt(improvement(proposed, vals(arm, "effect"))) for arm in ("two", "teacher", "matched_teacher", "wrong")],
                               fmt(improvement(vals("project","regret"),vals("two","regret")))])
            rr = ridge["arms"]
            def change(base, key):
                return fmt(improvement(np.asarray(rr["project"][label][key]), np.asarray(rr[base][label][key])))
            info = ridge["fit"]["project"]
            transfer.append([name + (" 独立复验" if label == "replication" else ""),
                             f"{100*info['validation_R2_zero']:.2f}",str(info["lambda"]),
                             change("native","effect"),change("matched_teacher","effect"),change("scalar","effect"),change("native","regret")])
    arms = {arm: load(f"motion-pixel-tworooms-941-48-cross-{arm}.json") for arm in ("two","project","matched_teacher","wrong","teacher")}
    base = arms["two"]
    replay = load("transition-physics-tworooms.json")
    for arm, title in (("two","普通两步"),("project","投影到日志方向"),("matched_teacher","等长度真实帧方向"),("wrong","等长度错配方向"),("teacher","全部真实帧修正")):
        item = arms[arm]
        assert item["plans"] == replay["groups"] and all(item[k] == base[k] for k in ("train","test","plans"))
        assert item["branch"]["ids"] == base["branch"]["ids"] and not set(item["train"]) & set(item["branch"]["ids"])
        succ, error = [choose(item["scores"]["cost"], np.asarray(replay[k]))[0] for k in ("success","error")]
        b = item["branch"]
        cold.append([title, f"{succ.sum():g}/57",f"{error.mean():.3f}", f"{np.mean(b['regret']):.3f}",
                     fmt(improvement(np.asarray(b["regret"]), np.asarray(base["branch"]["regret"]))),
                     f"{100*(1-sum(b['effect_error'])/sum(b['effect_energy'])):.1f}"])
    doc = [
        "# LeWM · 能否从两条各自只做过一个动作的日志，学到换动作的后果？",
        "## 结论",
        f"把真实中间帧给出的动作差修正投影到两条日志支持的方向后，四个原环境的真实交叉重放误差分别下降 14.13%、4.94%、0.52%、26.27%。TwoRoom 独立起点复验下降 22.58%。这些数值衡量拿到两条事实终点以后能修正多少。训练时只用原日志，三种子预测头微调均未在四个任务上获得比普通两步更低的平均动作差误差。TwoRoom 从像素随机初始化 48 步，投影与普通两步的五步物理成功数分别为 {cold[1][1]} 和 {cold[0][1]}。下文给出等长度错配、独立回放及单倍率对照。",
        "直接用训练日志拟合最后一层后，TwoRoom 两组留出起点的动作差误差相对部署模型分别降低 10.00% 和 10.26%，相对单一倍率分别降低 8.05% 和 8.43%。其余三个任务相对部署模型的误差降幅均不足 0.1%。目前有局部修正有效和单任务可迁移的证据，跨任务训练收益尚未建立。",
        "## 训练方法",
        "每条日志记录一段历史、末次动作和真实终点。从不同轨迹选历史编码最接近的一对。甲在历史 $i$ 执行 $a$ 到达 $y_i$，乙在历史 $j$ 执行 $b$ 到达 $y_j$。让同一个预测器交换两人的最后动作，得到四个预测 $F_{ia},F_{ib},F_{ja},F_{jb}$。历史包含预测器自己写出的中间帧。训练仍只看原日志中实际发生的两个终点。",
        r"把模型的对角差分成两个可直接计算的量。换动作的平均效应为 $D=[(F_{ib}-F_{ia})+(F_{jb}-F_{ja})]/2$。换历史的平均效应为 $S=[(F_{ja}-F_{ia})+(F_{jb}-F_{ib})]/2$。对任意预测器都有 $F_{jb}-F_{ia}=D+S$，包括历史和动作发生交互的情形。这是两条替换顺序取平均的代数恒等式。",
        r"在事实预测损失旁加入 $\|D-\mathrm{sg}(y_j-y_i-S)\|^2$。它和直接拟合两条事实终点差的损失数值相同，区别只发生在反向传播。每段历史内两条动作的输出得到等量反向的修正，对所有动作共享的输出偏移梯度为零。对照组分别允许整个对角差更新、仅沿历史差更新，或把残差错配给另一对样本。各辅助组匹配预测头权重的辅助梯度范数。",
        "## 理论的边界可以用数据量出来",
        r"用星号表示模拟器真值。目标相对真实动作差的偏差精确等于 $S^*-S$。若历史差估计准确，两条日志就能给出真实平均动作差；若日志误差主要来自历史，模型反而会把误差记到动作头上。历史编码相近不能保证该项很小。理论明确指出了方法可能失效的位置。",
        "用四个原生模拟器补齐训练时看不到的两个交叉结果。每个任务挑出 24 对互不共享起点的留出历史，在每个起点分别执行甲、乙的原动作。先核对重放的事实终点，再计算推定修正与真实所需修正的夹角，以及将该信号完整施加于动作差后能降低多少误差。这里的完整修正是代数诊断，并非训练后的模型收益。区间以完整历史对为单位配对重抽。",
        table(["任务","独立历史对","方向余弦中位数","完整修正后的动作差误差降幅%","局部下降方向占比%"], physics),
        "## 四任务小训练",
        "每个任务 112 条原训练轨迹，3 个种子，各 48 个 AdamW 更新。普通单步与两步项都保留。为单独检验梯度信号，所有方法共享从部署模型缓存的训练中间状态，训练原预测头最后一层。评测时每个更新后的模型自行算出中间状态，在相同历史上预测 6 个原模拟器实测的动作结果。动作差误差先在每个起点内去均值，再计算平方误差。规划指标为面对一个真实动作终点，从其余五个动作选一个所多付的物理距离。正值表示相对该列对照降低误差。三个种子先取均值，再按 48 个起点配对重抽 5000 次，区间不包含训练种子间不确定性。各方法使用相同更新次数，未匹配端到端墙钟时间。TwoRoom 另有 48 个无交叠起点作复验。",
        table(["任务","相对普通两步的动作差误差降幅%","相对直接拟合事实差%","相对仅更新历史差%","相对错配残差%","相对普通两步的物理选择损失降幅%"], training),
        "## 最终检验的规则",
        r"设 $r=(y_j-y_i)-(F_{jb}-F_{ia})$，$v=D_{真实中间帧}-D_{预测中间帧}$。前者由实测终点给出，后者量出换回真实中间帧会让模型怎样修改动作差。选与 $v$ 最接近、且沿日志所支持方向的修正：$c=\arg\min_{c\in\{t r:t\geq0\}}\|c-v\|^2=\max(0,\langle v,u\rangle)u$，其中 $u=r/\|r\|$，零残差取零。用 $\mathrm{sg}(D+c)$ 作目标，整个目标停止梯度。新训练项是动作差与该目标的均方误差，系数取 1。两种信号正交或相反时修正为零。公式没有自由阈值，未增加可训练参数。投影最小化的是与真实帧参照的距离；它能否逼近真实动作差是可独立检验的假设。",
        r"令 $d^*=D^*-D$，投影长度为 $t$。误差相对零修正的减少量严格等于 $2t\langle u,d^*\rangle-t^2$。所以对 $t>0$，方向正确还不够，幅度必须小于真实修正沿该方向分量的两倍。等长度真实帧方向和等长度错配方向保持每对修正的长度不变，只换方向。四项首次回放参与了规则的提出；另在 TwoRoom 的 24 对独立历史上按同一公式复验。直接打分会使用两条已经观察到的事实终点，规划时必须靠训练把修正学进去。",
        table(["任务","投影对零修正的误差降幅%","对全部真实帧修正%","对等长度真实帧方向%","对等长度错配方向%"], checked),
        "再用三种子微调实验检验训练结果。每组均用权重 1 的辅助项，保留修正本身的幅度。对两步基线逐种子逐起点核验与上一组一致。",
        table(["任务","对普通两步的动作差误差降幅%","对全部真实帧修正%","对等长度真实帧方向%","对等长度错配方向%","对两步的物理选择损失降幅%"], projection),
        "补一个独立的可学习性诊断。固定已部署模型，把原预测头的权重修正直接用岭回归拟合到投影标签，保留原偏置。验证轨迹与拟合轨迹的两侧都无交叠，五个正则强度按验证目标误差选择，物理回放完全不参与选择。再用 112 条轨迹的所有训练对求解并测试。这里对比原部署模型；验证解释率以预测零修正为基准，是选正则强度的样本内验证值。",
        "另设单一倍率对照，用相同训练目标拟合原头全部动作差的最佳公共倍率，并保持事实训练特征的平均输出不变。",
        table(["任务","日志验证标签解释率%","正则强度","对原模型的动作差误差降幅%","对等长度真实帧方向%","对单一倍率%","对原模型的物理选择损失降幅%"], transfer),
        "最后在 TwoRoom 随机初始化原视觉编码器、预测器和投影头，64 条轨迹、批大小 8、种子 941、48 次更新。每批把历史最接近的两个样本依次配成 4 对。模拟器新分支只用于评测。五步物理成功和误差来自 57 个留出起点，六分支选择来自另外 48 个起点。动作差解释率以本模型编码的真实分支变动为分母，极低时应结合跨模型可比的物理指标阅读。",
        table(["训练信号","五步物理成功","五步物理误差","分支选择损失","对两步的选择损失降幅%","动作差解释率%"], cold),
        "## 与已有工作及原提案的关系",
        "PairNet 已提出在相近个体间匹配实际结果差。Do-JEPA 在同一模拟器状态执行多条动作，使用真实效果差训练 LeWM。旧提案又已用真实中间帧上的模型动作差教预测中间帧。这里新增的可检验主张，是把两条普通轨迹上可观测的事实误差分配到同历史的动作差上，再用真实交叉重放独立检验这次分配。符合 ICLR skill 的第二类模式“把任务关系写进模型”。绝对首创性与优于 SADL 的判断都需要更强证据。[PairNet](https://proceedings.mlr.press/v235/nagalapatti24a.html) · [Do-JEPA](https://arxiv.org/abs/2609.37378) · [原提案](LeWM-训练洞见提案.md)",
        "实验使用独立脚本调用原模型。生产训练与评测入口保持原样，完整预算端到端训练和原版闭环规划尚待验证。[训练代码](training-study/crossed_logs.py) · [像素实验](training-study/motion_pixels.py) · [原生模拟器交叉重放](training-study/choice_branches.py) · [配对统计](training-study/crossed_report.py)",
    ]
    (HERE.parent / "LeWM-两条真实轨迹的动作交换实验.md").write_text("\n\n".join(doc) + "\n", encoding="utf-8")


if __name__ == "__main__":
    torch.set_num_threads(2)
    report()
