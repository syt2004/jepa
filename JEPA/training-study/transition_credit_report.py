"""Summarize all fixed arms over equal seeds; compare paired rollout errors by trajectory."""
import json
import numpy as np
from update_report import HERE, SEEDS, TASKS, improvement


def read(name):
    return json.loads((HERE/name).read_bytes())


def estimate(x,y):
    return improvement(np.asarray(x),np.asarray(y))


def fmt(v):
    return f"{v[0]:+.2f} [{v[1]:+.2f}, {v[2]:+.2f}]"


def make_table(header,rows):
    return "\n".join("| "+" | ".join(row)+" |" for row in (header,["---"]*len(header),*rows))


def physical_report():
    comparisons,ablation,counts = [],[],[]
    for task,name in TASKS.items():
        trial = read(f"transition-choice-warm-{task}.json")
        one = read(f"transition-choice-one-warm-{task}.json")
        assert one["test"]==trial["test"] and one["train"]==trial["train"]
        physical = read(f"transition-physics-{task}.json")
        archived = read(f"transition-credit-warm-{task}.json")
        ids = physical["groups"]
        assert not set(ids).intersection(trial["train"]+trial["test"]["A"]+trial["test"]["B"])
        errors = np.array(physical["error"])
        success = np.array(physical["success"]).astype(float)
        assert errors.shape==success.shape==(len(ids),6)
        def selection(choice):
            assert choice["groups"]==ids
            cost = np.array(choice["cost"])
            assert np.isfinite(cost).all() and cost.shape==errors.shape
            return cost.argmin(1)
        index = np.arange(len(ids))
        choices = {"native":selection(trial["native"])[None]}
        assert set(map(int,one["runs"]["one"]))==set(SEEDS)
        choices["one"] = np.array([selection(one["runs"]["one"][str(s)]["choice"]) for s in SEEDS])
        for arm in ("split","mirror","two","parallel"):
            records = trial["runs"][arm]
            assert set(map(int,records))==set(SEEDS)
            choices[arm] = np.array([selection(records[str(s)]["choice"]) for s in SEEDS])
            if arm!="parallel":
                for s in SEEDS:
                    for panel in ("A","B"):
                        np.testing.assert_allclose(records[str(s)]["mse"][panel],archived["runs"][arm][str(s)]["mse"][panel],
                                                   rtol=2e-4,atol=3e-6)
        def mse(arm,panel):
            return np.array([trial["runs"][arm][str(s)]["mse"][panel] for s in SEEDS]).mean(1)
        for panel in ("A","B"):
            ablation.append([name,panel,fmt(estimate(mse("split",panel),mse("parallel",panel)))])
        def absolute_pp(x):
            boot=np.random.default_rng(39789).multinomial(len(x),np.full(len(x),1/len(x)),5000)
            return [100*x.mean(),*np.quantile(100*(boot@x)/len(x),[.025,.975])]
        obtained = {k:success[index,ix].mean(0) for k,ix in choices.items()}
        loss = {k:errors[index,ix].mean(0) for k,ix in choices.items()}
        for arm in ("one","two","parallel","mirror","native"):
            comparisons.append([name,arm,fmt(absolute_pp(obtained["split"]-obtained[arm])),
                                fmt(estimate(loss["split"],loss[arm]))])
        counts.append([name,str(len(ids)),str(int(np.ptp(success,axis=1).sum())),
                       str(sum(ok for ok,err in physical["logged"])),
                       f"{100*success.mean():.1f}",*[f"{100*obtained[k].mean():.1f}" for k in ("native","one","two","parallel","split")]])
    return [
        "## 删除正交方向与物理回放",
        "镜像翻转可能主动损害模型。进一步保留同一样本的纵向分配，给写入端 $u_{\\parallel}$、读取端 $q-u_{\\parallel}$，比较保留正确正交方向是否优于直接删除它。下表为部署模型微调后相对删除对照的五步 MSE 降幅（%）。",
        make_table(["任务","组","真实分配相对删除正交方向"],ablation),
        "物理检验采用原任务另外一批起点与目标帧，排除与训练及 A、B 样本组重叠的轨迹与 PushT 演示来源。每个起点的六条候选动作序列均由同一条日志动作与随机抽取的六条训练轨迹动作分别各取一半组成。候选生成不读取物理结果。用各模型五步预测终点到目标编码的平方距离选一条，在原任务模拟器回放。模型各自从相同种子重新训练，重复训练所得 A、B 逐轨迹 MSE 已与前次结果数值核对。这里测的是固定候选集的闭环外选择能力，未重跑官方在线规划器。",
        make_table(["任务","起点数","六条中既有成功也有失败","日志回放成功数","随机选成功率%","原模型%","继续一步%","普通两步%","删除正交%","真实分配%"],counts),
        "成功率比较采用配对百分点差，物理终点误差比较采用原任务单位的相对降幅，正值有利。每组先对训练种子平均，再按独立起点配对重采样。候选全数成功或全数失败的起点仍计入。",
        make_table(["任务","参照","成功率差（百分点）","终点误差降幅（%）"],comparisons)
    ]


def burn_report():
    rows, checkpoints = [],[]
    for task,name in TASKS.items():
        p=read(f"transition-credit-burn-{task}.json")
        assert all("117" in p["runs"][k] for k in ("one","two","split","mirror","parallel"))
        assert p["train"]==read(f"transition-credit-cold-{task}.json")["train"]
        checks=p["burn"]["117"]["diagnostic"]
        checkpoints.append([name,*[f"{v[1]*100:+.1f}" for v in checks]])
        for panel in ("A","B"):
            m={k:np.array(v["117"]["mse"][panel]).mean(0) for k,v in p["runs"].items()}
            rows.append([name,panel,*[fmt(estimate(m["split"],m[k])) for k in ("one","two","parallel","mirror")]])
    return ["## 从随机动力学开始，先共享训练再分支",
            "仅种子 117。各任务先在同一批 112 条轨迹用观测前缀做 256 步单步训练。随后复制完整的模型参数、归一化缓存和 AdamW 状态，分支训练 32 步。所有分支都从相同权重出发并使用相同小批次。固定切换步数与观测前缀的预测能力无关。",
            "先在固定训练窗口上测量用真实中间帧替换预测中间帧时，后继 MSE 相对下降多少（%）。这些数值只描述监测窗口。",
            make_table(["任务","起始","32 步","128 步","256 步"],checkpoints),
            "下表为从相同预训练状态分支后的五步误差降幅。只有一个训练种子，区间只描述评估轨迹抽样。",
            make_table(["任务","组","相对继续一步","相对普通两步","相对删除正交","相对镜像"],rows)]


def main():
    geometry, rows, limits, seeds, timing, warm_reference, crossed = [],{"cold":[],"warm":[]},[],[],[],[],[]
    for task,name in TASKS.items():
        diag = read(f"orthogonal-credit-{task}.json")
        for start in rows:
            pack = read(f"transition-credit-{start}-{task}.json")
            original = read(f"separation-{start}-{task}.json")
            assert pack["train"]==diag["train"]==original["train_ids"] and len(set(pack["train"]))==112
            arms = ["two","half","split","mirror"]+(["writer","reader"] if start=="cold" else [])
            for arm in arms:
                assert set(map(int,pack["runs"][arm]))==set(SEEDS)
            for split in ("A","B"):
                ids = pack["test"][split]
                assert ids==diag["eval"][split]["ids"] and len(set(ids))==48 and not set(ids)&set(pack["train"])
                dat = {arm:np.array([pack["runs"][arm][str(s)]["mse"][split] for s in SEEDS]) for arm in arms}
                assert all(d.shape==(3,5,48) and np.isfinite(d).all() for d in dat.values())
                mats = {k:v.mean(1) for k,v in dat.items()}
                effect = lambda k:fmt(estimate(mats["split"],mats[k]))
                rows[start].append([name,split,effect("mirror"),effect("half"),effect("two")])
                seedwise = 100*(1-mats["split"].mean(1)/mats["mirror"].mean(1))
                seeds.append([name,start,split,*[f"{v:+.2f}" for v in seedwise]])
                if start=="cold":
                    limits.append([name,split,effect("writer"),effect("reader")])
                    diagrows = {k:np.array(v).mean(0) for k,v in diag["eval"][split]["mse"].items()}
                    geometry.append([name,split,f"{100*diag['transverse_fraction']:.1f}",
                                     fmt(estimate(diagrows["origin"],diagrows["origin_reversed"])),
                                     fmt(estimate(diagrows["origin"],diagrows["native"]))])
                    changes=diag["eval"][split]["crossed"]
                    for source,label in (("writer","写入"),("reader","读取")):
                        crossed.append([name,split,label,*[fmt(estimate(changes[f"source_{source}_{k}"],changes["native"]))
                                                         for k in ("writer","reader","both")]])
                elif split=="A":
                    def reference(key):
                        return np.array([r[key] for r in original["results"]["one"]]).mean(1)
                    assert [r["seed"] for r in original["results"]["one"]]==SEEDS
                    warm_reference.append([name,fmt(estimate(mats["split"],reference("initial"))),
                                            fmt(estimate(mats["split"],reference("mse")))])
            timing.append([name,start,*[f"{np.median([pack['runs'][arm][str(s)]['seconds'] for s in SEEDS]):.1f}" for arm in ("split","two","half","mirror")]])
    common = ["任务","组","相对镜像分配","相对各分一半","相对普通两步"]
    doc = [
        "# LeWM 训练实验 · 一个后继误差应当由哪一步改正？",
        "对部署模型微调时，四项任务在两组轨迹上都明显偏好真实方向。对随机初始化的动力学进行同等训练时，四项任务都出现反向结果。原权重和继续单步训练也是强对照：部署权重微调后，前者在 Reacher、PushT、Cube 的 A 组五步误差更低，后者在 PushT、Cube、TwoRoom 的 A 组更低。因此镜像实验支持训练信号的方向会产生影响，但本轮没有得出普适优于常规训练的算法。",
        "## 可反驳的主张",
        "在普通两步训练中，写出中间状态和读取中间状态的两次调用都会收到全部的后继误差。用真实中间帧替换预测中间帧，能测量终点误差中随这次替换而消失的部分。候选规则把这部分信号沿写入路径回传，把剩余信号沿读取路径回传。它预言在总误差、分支信号长度及二者夹角都相同的条件下，真实分配应当稳定优于镜像分配。两种分配共同超过普通两步，并不足以支持这个预言。",
        "## 方法与精确对照",
        "记中间帧的预测为 $p$，真实编码为 $z$，真实后继编码为 $y$。保持其他前缀和动作相同，令 $q=F(p)-y$。把它拆成 $u=F(p)-F(z)$、$v=F(z)-y$，逐样本有 $u+v=q$。令 $J_w$ 表示终点输出沿预测中间状态回到共享参数的雅可比，$J_r$ 表示把该状态固定后对读取调用参数的雅可比。略去平方损失的常数，普通两步更新使用 $(J_w+J_r)^Tq$，候选更新使用 $J_w^Tu+J_r^Tv$，两者均保留原有的单步损失。分支更新是局部指定的梯度规则，恒等式本身不保证它能降低真实风险。",
        "令 $u_{\\parallel}$ 为 $u$ 在 $q$ 上的正交投影，$c=u-u_{\\parallel}$。镜像对照只将 $c$ 翻转，分给写入端 $u'=u_{\\parallel}-c$，读取端 $q-u'$。两分支的信号长度、相互内积及向量之和均与候选相同。两个更新之差恰为 $2(J_w-J_r)^Tc$，不含标量分配能表达的方向。若 $q=0$，取投影为零。相等性针对同一参数点的输出空间，训练过程中两组模型会分化。",
        "## 固定步数训练",
        "每个任务使用 112 条原任务轨迹。固定视觉编码，对动作编码器、动力学预测器和预测头联合更新。每组均做 32 个 AdamW 更新，每次 16 个四帧窗口，配对三个训练种子。A、B 各 48 条训练外轨迹，评价从单帧真实观测出发的五步平均潜变量 MSE。PushT 的 A、B 共享演示来源，其他任务两组轨迹不同。这些评估面板在先前工作中已使用。",
        "表格是相对误差降幅（%），正值表示候选更好。每条轨迹先平均五步和三个种子，再按轨迹配对重采样 5000 次。区间描述固定训练样本和固定种子下的评估轨迹不确定性。附表单列逐种子结果。普通两步训练 A 组的初始预测及最终逐轨迹 MSE 均与项目此前独立留存的结果做过数值核对。",
        "### 动力学随机初始化",make_table(common,rows["cold"]),
        "### 从部署权重联合微调",make_table(common,rows["warm"]),
        "A 组另与原部署权重和相同 32 次单步更新比较。单步结果来自使用相同初始化、小批次和评估轨迹的配套实验，区分微调本身的收益与改变误差归属的增益。",
        make_table(["任务","相对原权重","相对继续单步训练"],warm_reference),
        "### 冷启动的两个极端分配",make_table(["任务","组","相对仅写入端","相对仅读取端"],limits),
        "## 在同一部署权重上单独改变正交分量",
        "用 112 条训练轨迹计算 $(J_w-J_r)^Tc$ 对原输出头的梯度，在同一部署权重上分别沿下降和上升方向各走一步。两者对训练前缀的一步预测改变量 RMS 均固定为原中间帧残差 RMS 的 1%。只在留出轨迹上计算五步 MSE。能量占比为训练集 $\\sum\\|c\\|^2/\\sum\\|u\\|^2$。本实验隔离单次改变的效果，不能替代完整训练。",
        make_table(["任务","组","正交能量占比（%）","下降相对反向（%）","下降相对原权重（%）"],geometry),
        "## 同一组参数改动实际改变哪一步",
        "单独用写入梯度 $J_w^Tu$ 或读取梯度 $J_r^Tv$ 在 112 条训练轨迹上确定输出头改动方向。分别将大小固定到训练前缀的同一改动幅度（原残差 RMS 的 1%）。对从未参与拟合的轨迹，将同一个改动仅用在写中间帧、仅读中间帧、或两次都用。下表报告两步真实终点 MSE 相对原权重的降幅（%），可直接区分计算梯度的位置与该组共享参数在推理时产生影响的位置。该干预针对部署模型的最后线性层与一次小步更新。",
        make_table(["任务","组","梯度来源","仅写入时使用","仅读取时使用","前后都使用"],crossed),
        "## 逐种子稳定性与计算量",
        make_table(["任务","初始化","组","117：真对镜像","941：真对镜像","2027：真对镜像"],seeds),
        "下表为固定 32 步训练用时中位数（秒），不计评估和数据载入。多个进程并行运行，时间受资源竞争影响。各组更新步数相同，真实分配额外运行一次干净前缀读取并计算一次向量雅可比积，推理使用原模型。",
        make_table(["任务","初始化","真实分配","普通两步","各一半","镜像"],timing),
        *burn_report(), *physical_report(),
        "## 文献对照",
        "SADL 定位了投影之后的正则无法纠正编码器表示塌缩的具体原因，并以多个随机种子的塌缩率与控制表现验证干预。这里的对象是同一动力学模型两次调用共享参数时，后继残差怎样指导这两次调用。两项主张涉及不同训练机制。现有实验不足以支持本方法优于 SADL 的判断。[SADL 原文](https://arxiv.org/abs/2611.21596)",
        "Cheung 与 He 发现，在 JEPA 模型上继续训练可吸收原本归因于辅助目标的预测收益，单步误差改善也可能无法提高规划成功率。本实验因此单列继续训练基线、固定动作候选的物理结果与小样本局限。[原文](https://arxiv.org/abs/2610.19375)",
        "代码和逐轨迹数值分别见[训练实现](training-study/transition_credit.py)、[等幅干预](training-study/orthogonal_credit.py)、[物理回放](training-study/transition_plans.py)及[报告生成器](training-study/transition_credit_report.py)。端到端视觉重训、官方在线规划器及 SADL 同协议比较仍待检验。",
    ]
    (HERE.parent/"LeWM-两步误差归属实验.md").write_text("\n\n".join(doc)+"\n",encoding="utf-8")


if __name__=="__main__":
    main()
