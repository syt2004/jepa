"""Paired, episode-clustered results for the decision-boundary experiments."""
import json
import numpy as np
from update_report import HERE,SEEDS,TASKS,improvement
from itertools import combinations


def load(name):
    return json.loads((HERE/name).read_bytes())


def fmt(result):
    x,l,h=result
    return f"{x:+.2f} [{l:+.2f}, {h:+.2f}]"


def ratio(numerator,denominator):
    a,b=np.asarray(numerator),np.asarray(denominator)
    assert a.shape==b.shape and a.ndim==1
    n=len(a)
    w=np.random.default_rng(894210).multinomial(n,np.full(n,1/n),5000)
    den=w@b
    sampled=(w@a)[den>0]/den[den>0]
    return 100*np.array([a.sum()/b.sum(),*np.quantile(sampled,[.025,.975])])


def table(header,rows):
    return "\n".join("| "+" | ".join(row)+" |" for row in (header,["---"]*len(header),*rows))


def physical(task,records):
    d=load(f"transition-physics-{task}.json")
    choices=np.stack([np.asarray(r["plans"]["cost"]).argmin(1) for r in records])
    assert all(r["plans"]["groups"]==d["groups"] for r in records)
    idx=np.arange(len(d["groups"]))
    return {k:np.asarray(d[k])[idx,choices].mean(0) for k in ("success","error")}


def challengers():
    generated,learned,image,stress=[],[],[],[]
    severe=[]
    for task,name in TASKS.items():
        ordinary=load(f"choice-boundary-{task}.json")
        one=[ordinary["arms"]["one"][str(s)] for s in SEEDS]
        two=[ordinary["arms"]["two"][str(s)] for s in SEEDS]
        for adaptive,filename in ((False,"choice-challenge"),(True,"choice-backtrack")):
            test=load(f"{filename}-{task}.json")
            assert test["ids"]==ordinary["ids"]["B"]
            cells=[]
            for arm in ("opposed","steepest","mispaired","random"):
                r=test["arms"][arm]
                flip=np.asarray(r["student_prefers_alt"])&r["teacher_prefers_logged"]
                displacement=np.asarray(r["physical_displacement"])
                cells.append(f"{flip.sum()}/48 · {np.mean(flip*displacement):.3f}")
                if adaptive and arm in ("opposed","steepest"):
                    scale=np.asarray(r["radius"])[flip]
                    severe.append([name,"解析分歧" if arm=="opposed" else "下降方向",str(int(flip.sum())),
                                   f"{np.median(scale):.5f}",f"{np.median(displacement[flip]):.3f}",
                                   str(int((displacement[flip]>=1).sum()))])
            generated.append([name,"回溯" if adaptive else "固定",*cells])
            method=load(f"{'choice-searched' if adaptive else 'choice-local'}-{task}.json")
            assert method["train"]==ordinary["train"] and method["ids"]==ordinary["ids"]
            records={arm:[runs[str(s)] for s in SEEDS] for arm,runs in method["arms"].items()}
            current=records["opposed"]
            denom=np.asarray(current[0]["branches"]["eligible"])
            def hits(seq):
                return np.mean([v["branches"]["imagined"] for v in seq],0)
            plan=physical(task,current)
            before=physical(task,two)
            act=100*np.mean([r["active_per_batch"] for r in current])/16
            learned.append([name,"回溯" if adaptive else "固定",f"{act:.1f}",
                            *[fmt(ratio(hits(current)-hits(arm),denom)) for arm in (one,two,records["steepest"],records["mispaired"])],
                            fmt(ratio(plan["success"]-before["success"],np.ones(len(before["success"])))),
                            fmt(improvement(plan["error"],before["error"]))])
        with np.load(HERE/f"choice-branches-{task}.npz") as f:
            dist=f["dist"]
            ids=f["ids"]
        with np.load(HERE/f"choice-image2-{task}.npz") as f:
            np.testing.assert_array_equal(f["ids"],ids)
            metrics=f["metrics"].transpose(1,0,2,3)
        i,j,g=np.array([(i,j,g) for i,j in combinations(range(6),2) for g in range(6) if g not in (i,j)]).T
        gap=dist[:,i,g]-dist[:,j,g]
        valid=np.abs(gap)>.01
        native=load(f"choice-horizon2-{task}.json")
        np.testing.assert_equal(native["eligible"],valid.sum(1))
        total=np.array(native["scores"]["real_endpoints"]["hit"])
        pix=[]
        for m in metrics:
            # Treat floating-point equality at numerical precision as a tie.
            a,b=m[:,i,g],m[:,j,g]
            md=a-b
            md[np.abs(md)<=1e-12*np.maximum(1,np.maximum(a,b))]=0
            pix.append((((1+np.sign(gap)*np.sign(md))*.5)*valid).sum(1))
        image.append([name,*[f"{100*h.sum()/valid.sum():.2f}" for h in (total,*pix)],
                      fmt(ratio(pix[1]-total,valid.sum(1)))])
        traced=load(f"choice-targeted-{task}.json")
        searched=load(f"choice-searched-{task}.json")
        for arm in ("one","opposed","steepest"):
            other=ordinary if arm=="one" else searched
            for s in SEEDS:
                for ds in ("A","B"):
                    np.testing.assert_allclose(traced["arms"][arm][str(s)]["mse"][ds],other["arms"][arm][str(s)]["mse"][ds],
                                               rtol=3e-4,atol=2e-6)
        limits=load(f"choice-backtrack-{task}.json")["arms"]["opposed"]
        real=np.asarray(limits["physical_displacement"])
        active=np.asarray(limits["radius"])>0
        def wrong(arm):
            runs=([traced["native"]] if arm=="native" else [traced["arms"][arm][str(s)] for s in SEEDS])
            return np.mean([np.array(r["stress"]["search_opposed"])<0 for r in runs],axis=0)
        a,b=wrong("opposed"),wrong("one")
        stress.append([name,str(int(active.sum())),*[f"{100*(wrong(arm)*active).sum()/active.sum():.1f}"
                                                for arm in ("native","one","steepest","opposed")],
                       fmt(ratio((b-a)*active,active)),fmt(ratio((b-a)*real,np.ones(len(real)))/100)])
    return ["## 固定主方案：直接构造会导致相反选择的动作",
            "在已达到的目标 $y$ 上求两次读取的目标代价对同一条已执行动作的梯度。把真实中间帧的梯度、预测中间帧的梯度分别归一化为 $u,v$。在标准化动作坐标内，沿 $(u-v)/\\|u-v\\|$ 移动会使两个线性近似给出相反的评价。对非零梯度且 $u\\ne v$，该方向严格最大化 $\\min(u^Td,-v^Td)$（$\\|d\\|\\le1$）；最优值为 $\\|u-v\\|/2$。上界由两项的均值给出，取该方向时两项相等。这个结论只针对一阶近似，边界裁剪和动作曲率可能破坏实际翻转。",
            "固定方案按训练动作标准差取 RMS 半径 1/4，从大到小每次除以四，最多试五档，并裁剪到训练动作逐坐标范围内。只接受第一次经真实前向计算确认的翻转，然后训练上一节的有符号距离违规损失。无可确认翻转的样本不贡献辅助梯度。备选动作及半径在反向传播中视为常数，无额外推理网络。每次构造需获取两条动作梯度并在训练时计算候选，比较采用相同更新次数，未匹配耗时。",
            "模拟器检验采用独立的 48 条留出轨迹。下表每格分别给出确认翻转的起点数，以及只在确认翻转时选替代动作所增加的平均物理误差（原任务容差单位，分母为全部 48 个起点）。四种策略分别为解析方向、单纯沿预测代价下降、把解析方向错配给其他轨迹、随机方向。",
            table(["任务","半径","解析方向","只沿下降方向","轨迹错配","随机方向"],generated),
            "四个任务共得到 178 个解析方向翻转。实际执行这些替代动作后，逐例测量相对已达目标的终点距离，178 个均小于一个任务容差单位。Reacher 上简单下降方向只找到 21 个翻转，其中 7 个的实际终点至少偏离一个容差单位。这里的容差只用于统一终点距离的量纲，该实验未运行在线规划器。",
            table(["任务","构造方法","翻转数","翻转时半径中位数","真实终点距离中位数（容差单位）","达到一个容差单位的例数"],severe),
            "翻转率与物理重要性要分开解释。若真实后继对动作在局部是 Lipschitz 连续的，同起点的两个动作相差 $\\epsilon$ 时，实际终点位移至多为 $O(\\epsilon)$，到已达到目标的平方误差至多为 $O(\\epsilon^2)$。模型代价的一阶导数却足以在任意小半径给出相反符号。单条日志能证明实际动作达到了目标，也能提供弱偏好；仅凭这项事实不能给另一动作的物理误差设定正的下界。接触等不光滑区域需要单独检验。",
            "训练后三个种子的留出排序比较见下表。排序列与成功率列以百分点计，误差列为相对降幅。固定半径组是决定是否需要回溯的对照。物理排序测量第三个真实分支目标上的泛化，五步计划成功率来自另一批独立起点。",
            table(["任务","半径","触发率%","排序对单步","排序对两步","排序对下降","排序对错配","五步成功率对两步","物理终点误差对两步%"],learned),
            "针对方法本身的检验：固定原部署模型在留出轨迹上找到的解析回溯动作，重新训练后再让模型在该动作与真实达成目标的日志动作之间选择。下表错误率仅统计原模型已经确认翻转的样本。重复训练的五步预测逐轨迹对照先前实验记录。该检验允许任何训练消除针对原权重构造的翻转，故决定归因的是相对普通单步、同预算下降方向训练的差异。",
            table(["任务","例数","原模型错%","单步错%","下降训练错%","解析训练错%","解析较单步少错（百分点）","相对单步减少物理误差（容差单位）"],stress),
            "## 用独立的图像度量核对目标几何",
            "使用相同已执行分支的真实终点图像，跳过动力学预测。比较部署编码器的平方距离、原始 RGB 平方距离，以及把 RGB 差值各非零频率能量按离散负拉普拉斯特征值倒数加权的距离。后者减轻高频纹理的影响。额外回放核对了底层任务物理距离。该检验只定位真实终点之间的距离是否保留任务排序。",
            table(["任务","真实终点编码%","RGB%","逆拉普拉斯 RGB%","后者减真实终点编码（百分点）"],image)]


def report():
    oracle,depths,methods,controls,planning,pix,activation=[],[],[],[],[],[],[]
    for task,name in TASKS.items():
        primary=load(f"choice-boundary-{task}.json")
        grounded=load(f"choice-grounded-{task}.json")
        extra=load(f"choice-oracle-{task}.json")
        assert len(set(primary["train"]))==112 and primary["train"]==grounded["train"]
        assert primary["ids"]==grounded["ids"] and primary["ids"]["B"]==extra["ids"]
        assert not set(extra["ids"])&set(primary["train"])
        r=extra["rows"]
        eligible=np.asarray(r["eligible"])
        for k in ("eligible","observed","imagined","agreement"):
            np.testing.assert_allclose(r[k],primary["native"]["branches"][k])
        rate=lambda vec:100*np.sum(vec)/eligible.sum()
        corrected,spoiled=(np.array(r[k]) for k in ("corrected","spoiled"))
        np.testing.assert_allclose(corrected-spoiled,np.subtract(r["observed"],r["imagined"]))
        oracle.append([name,str(int((eligible>0).sum())),str(int(eligible.sum())),
                       f"{rate(r['imagined']):.2f}",f"{rate(r['agreement']):.2f}",
                       f"{rate(corrected):.2f}",f"{rate(spoiled):.2f}",fmt(ratio(corrected-spoiled,eligible))])
        for depth in (2,4):
            d=load(f"choice-horizon{depth}-{task}.json")
            assert d["ids"]==extra["ids"]
            m=d["scores"]
            denom=np.asarray(d["eligible"])
            def accuracy(k):
                return f"{100*sum(m[k]['hit'])/denom.sum():.2f}"
            if depth==2:
                np.testing.assert_allclose(m["1"]["hit"],r["imagined"],atol=.5)
            depths.append([name,str(depth),str(int(denom.sum())),accuracy("0"),accuracy(str(depth)),
                           accuracy("repair_last"),accuracy("repair_earlier"),accuracy("real_endpoints"),
                           fmt(ratio(np.subtract(m["0"]["hit"],m[str(depth)]["hit"]),denom))])
        arms={**primary["arms"],**grounded["arms"]}
        assert len(arms)==9 and all(set(map(int,v))==set(SEEDS) for v in arms.values())
        samples=lambda k:[arms[k][str(s)] for s in SEEDS]
        def hits(k):
            return np.mean([v["branches"]["imagined"] for v in samples(k)],0)
        def diff(k,l):
            return fmt(ratio(hits(k)-hits(l),eligible))
        for key,title in (("boundary","距离保持"),("crossing","越界纠正")):
            one,two=samples("one"),samples("two")
            logged=samples(key)
            def means(records,split):
                return np.mean([np.asarray(v["mse"][split]).mean(0) for v in records],0)
            methods.append([name,title,diff(key,"one"),diff(key,"two"),
                            fmt(improvement(means(logged,"A"),means(one,"A"))),
                            fmt(improvement(means(logged,"B"),means(one,"B")))])
            take=physical(task,logged)
            columns=[]
            for base in (one,two):
                before=physical(task,base)
                columns.extend([fmt(ratio(take["success"]-before["success"],np.ones(len(before["success"])))),
                                fmt(improvement(take["error"],before["error"]))])
            planning.append([name,title,*columns])
        controls.append([name,*[diff("boundary",c) for c in ("shuffled","margin","endpoint")],
                         diff("crossing","any_violation"),diff("crossing","wrong_gate")])
        batches=np.array([r["active_per_batch"] for r in samples("crossing")])
        activation.append([name,f"{100*batches.mean()/16:.2f}",f"{100*(batches==0).mean():.2f}"])
    cold=load("choice-pixels-tworooms-117-48.json")
    assert len(set(cold["plans"]+cold["train"]+cold["test"]))==len(cold["plans"])+96
    assert len(cold["runs"])==4
    for key in ("opposed","steepest"):
        augmented=load(f"choice-pixels-{key}-tworooms-117-48.json")
        assert all(augmented[k]==cold[k] for k in ("train","test","plans"))
        cold["runs"][key]=augmented["runs"][key]
    def outcomes(v):
        return physical("tworooms",[{"plans":{"groups":cold["plans"],"cost":v["cost"]}}])
    base=cold["runs"]["one"]
    for arm,zh in (("one","单步"),("two","普通两步"),("crossing","日志备选越界"),("any_violation","全部违规"),
                   ("opposed","解析分歧方向与回溯"),("steepest","下降方向与回溯")):
        v=cold["runs"][arm]
        o=outcomes(v)
        assert v["encoder_change"]>0
        before=outcomes(base)
        pix.append([zh,f"{sum(v['mse'])/sum(v['copy']):.3f}",f"{v['rank']:.2f}",
                    f"{100*o['success'].mean():.2f}",fmt(ratio(o["success"]-before["success"],np.ones(len(o["success"])))),
                    fmt(improvement(o["error"],before["error"])),
                    f"{100*np.mean(v['active_per_batch'])/8:.2f}" if v["active_per_batch"] else "—"])
    doc=[
        "# LeWM 训练实验 · 中间状态需要保留哪些动作选择？",
        "**结论。** 实际执行过的动作给出一个免费的监督信号：它到达了日志里的下一帧。我们据此构造一个动作，让模型在读到真实中间帧时偏好日志动作，在读到自己预测的中间帧时选错，然后只修正导致翻转的那次预测。四项任务中分别有 48、47、45、38 个留出起点能在 48 次试验中找到这类动作。然而，三个训练种子平均后，对独立目标的物理动作排序比普通两步训练分别低 0.42、0.22、0.09、0.22 个百分点。TwoRoom 从像素随机初始化训练 48 步，候选方法和下降方向对照各成功 12/57，普通两步成功 14/57。保留这一方法作为受控实验，现有收益不足以支持扩大训练规模。",
        "**为什么有这么多翻转仍然不够。** 两个动作可以落在模型分界面的两侧，同时把真实物体送到几乎相同的位置。符号让我们确认了错误的存在；要判断这次误差值不值得修，还需要知道执行错动作会损失多少。原先的等 MSE 干预支持不同方向有不同后果。这次实验进一步检验了用动作偏好翻转挑选训练方向的实际效果。",
        "## 问题与候选算法",
        "从同一中间状态继续执行动作 $a,b$，LeWM 将两个预测终点记为 $u,v$，用终点到目标图像编码 $g$ 的平方距离决定选哪一个。两输入的预测误差即使相同，它们也可能把 $g$ 放到这两个动作分界面的不同侧。用真实中间帧替换预测中间帧，可以在前缀、动作、目标均受控时直接检验这种翻转是否损害物理动作选择。",
        "对 $u\\ne v$，定义有符号距离 $d(g)=(v-u)^T((u+v)/2-g)/\\|v-u\\|$。平方距离之差恰为 $2\\|v-u\\|d(g)$，故 $d(g)>0$ 时动作 $a$ 更接近目标。若预测端与观测端的距离差小于观测端的绝对距离，就能保证动作选择相同。实现以 $10^{-8}$ 作除法下限，完全重合的终点记为平局。",
        "固定候选只纠正有日志证据的越界。训练窗口取实际下一帧编码为目标，$a$ 为实际执行的动作，$b$ 来自另一条轨迹。确定性回放中 $a$ 到它自身实现的目标代价为零，其他动作可能并列。真实中间帧的读取结果偏好 $a$、预测中间帧的读取结果偏好 $b$ 时，向写出中间状态的一步回传 $[{-d_{预测}(g)}]_+^2$。这是把该目标移回正确半空间所需的最小平方位移。它不证明模型参数也有同样大小的最优修正。原始单步损失始终保留。",
        "同时检验较宽的目标“距离保持”：用 112 条训练轨迹末帧作目标，匹配预测与观测中间状态的有符号距离。对照包括打乱观测端距离、保留未归一化的原始代价差、匹配两个动作的终点。越界规则另与所有违规均回传以及错配门控比较。辅助梯度按小批次在中间状态处匹配原始单步梯度的范数，只改变训练。",
        "## 原模拟器中的直接检验",
        "每个任务 48 条训练外轨迹，按日志动作从相同初始化执行两段共享前缀（每段 5 个底层动作），然后分别执行六条后续动作。第一条是实际日志动作，另外五条从训练数据抽取。逐分支复核共享前缀的渲染像素一致。对每对候选，从其余四个真实分支取目标，用原任务的物理距离判定谁更近；每个起点最多 60 个判断。差距不超过 0.01 个原任务容差单位的物理平局不打分。相等的预测代价计半分。纠正与破坏分别表示换入真实中间帧后新增的对与错，二者之差给出净收益。区间按整个起点重抽。",
        table(["任务","有效起点","判断数","预测中间帧正确率%","两读取排序一致%","纠正（百分点）","破坏（百分点）","真实替换净收益（百分点）"],oracle),
        "再分别从 2 段、4 段共享前缀开头连续滚动到分叉处。在每一组内固定后续六个动作和目标，只改变中间状态来源。仅修最后一帧保留之前的自回归误差，仅修更早历史保留最后一帧的预测值。最后把六条候选的真实终点图像送进部署编码器，单独量出其平方距离与任务物理排序的符合程度。两种分叉时刻的物理场景不同，不宜用它们之间的差直接估算每一步的因果效应。",
        table(["任务","前缀段数","判断数","全观测%","全预测%","仅修最后帧%","仅修更早历史%","真实终点图像%","全观测减全预测（百分点）"],depths),
        "## 原数据上的训练",
        "四项任务各取 112 条训练轨迹，三个训练种子、同初始部署权重、相同 48 次 AdamW 更新，只训练最后一个线性层，视觉编码固定。动作排序使用以上两段前缀场景，预测最后一帧中间状态。五步 MSE 分别在 A、B 两组各 48 条留出轨迹上计算。PushT 两组是相同演示来源的不同渲染。下表按轨迹先平均种子，再配对重抽 5000 次；排序看百分点差，五步 MSE 看相对降幅（%），均为正值有利。固定种子下的区间没有校正多次探索。",
        table(["任务","方法","物理排序对单步","物理排序对两步","五步 MSE 对单步 A","五步 MSE 对单步 B"],methods),
        table(["任务","距离保持对打乱","对原始代价差","对终点匹配","越界对所有违规","越界对错配门控"],controls),
        table(["任务","符合越界条件的训练样本%","无越界样本的小批次%"],activation),
        "独立起点上进行另一个动作选择检验。在以前已回放的六条五步计划中，选择潜变量终点最接近目标的一条，并读取其真实物理终点。Reacher、PushT、Cube、TwoRoom 各有 57、22、57、57 个起点。候选集合已经在此前项目中使用。Reacher 和 PushT 同时有成功和失败候选的起点分别只有 5 和 1 个。",
        table(["任务","方法","成功率对单步（百分点）","终点误差对单步%","成功率对两步（百分点）","终点误差对两步%"],planning),
        *challengers(),
        "## TwoRoom 像素端到端冷启动",
        "在同一原始档案中读取 64 条训练、32 条验证轨迹和 57 个物理选动作起点，三者互不重叠。使用原分辨率、12 层 ViT、6 层预测器、两侧投影和动作编码器，全部随机初始化；保留可回传目标的单步损失及权重 0.09 的 SIGReg。每个方案同一种子 117，从相同初始化训练 48 步，每批 8 个四帧窗口。重编码验证和选动作图像，并在训练前用部署编码器抽查档案帧位置。每个方案均校验视觉编码器参数确实更新。该实验是 CPU 小样本检验，未复现原论文完整训练预算。",
        "像素训练同时检验普通日志备选、解析分歧方向与回溯、下降方向与回溯。不同模型学出的潜变量尺度会变化，故列出五步 MSE 与复制起始编码的 MSE 之比，以及验证集编码有效秩。物理成功率和终点误差使用同一组已回放候选，无需跨模型对齐潜变量。该集合均匀随机选动作的成功率为 26.0%。",
        table(["方案","MSE / 复制","有效秩","成功率%","对单步成功率（百分点）","对单步终点误差%","触发样本%"],pix),
        "## 相关工作与复核",
        "按本项目 ICLR skill 的第二类模式，把任务关系写入训练约束。这里被约束的是同一个目标下真实中间帧与预测中间帧对两条动作的排序。把解析方向错配给别的轨迹，以及直接沿预测端下降，检验专门构造这一关系的收益。GAMPS 已从策略梯度估计推导过动力学模型损失；本实验的具体主张是以已达目标为锚点构造两种中间状态之间的动作偏好冲突。其价值取决于它找到的错误是否值得纠正。[本地创新模式](iclr-research-patterns/SKILL.md) · [GAMPS 原文](https://ojs.aaai.org/index.php/AAAI/article/view/5791)",
        "以规划决策为依据学习模型已有价值等价原理。此处检验的是 LeWM 原有平方距离规划器的动作分界面，以及单条真实轨迹究竟能给哪些翻转提供监督。TD-JEPA 则从轨迹时序学习规划代价。没有证据把本实验排在 SADL 之上。[价值等价原理](https://papers.nips.cc/paper/2020/hash/3bb585ea00014b0e3ebe4c6dd165a358-Abstract.html) · [TD-JEPA](https://arxiv.org/abs/2607.25337)",
        "复核入口包括[原模拟器分叉](training-study/choice_branches.py)、[前缀替换](training-study/choice_depth.py)、[预测头训练](training-study/choice_boundary.py)、[像素端到端训练](training-study/choice_pixels.py)和[统计汇总](training-study/choice_report.py)。",
    ]
    (HERE.parent/"LeWM-动作分界面训练实验.md").write_text("\n\n".join(doc)+"\n",encoding="utf-8")


if __name__=="__main__":
    report()
