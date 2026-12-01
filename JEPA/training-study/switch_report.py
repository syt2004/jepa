"""Split finite decision changes, and compare matched training on held-out real forks."""
import numpy as np
from update_report import HERE, TASKS, SEEDS, improvement, label, load


def swap(task,confirm=False):
    suffix=("confirm-" if confirm else "")+task
    prev=load(f"postponed-pair-{suffix}.json")
    tag="motion-follow-confirm" if confirm else "aligned-follow" if task=="reacher" else "motion-follow"
    with np.load(HERE/f"{tag}-{task}.npz") as d:
        np.testing.assert_array_equal(prev["ids"],d["ids"])
        dist=d["dist"]
    rows=[]
    for j,r in enumerate(prev["rows"],1):
        g=[i for i in range(dist.shape[-1]) if i not in (0,j)]
        a,b=dist[:,0,g],dist[:,j,g]
        opts=r["options"]
        offsets=[np.asarray(opts[k]["gap"])[:,None] for k in ("minus","plus")]
        margins=[np.asarray(opts[k]["all_gaps"]) for k in ("minus","plus")]
        def loss(i,k):
            sign=np.sign(offsets[i]+(margins[k]-offsets[k])) if i!=k else np.sign(margins[k])
            return ((a+b+(a-b)*sign)/2-np.minimum(a,b)).mean(1)
        l0,la,lg,l1=loss(0,0),loss(1,0),loss(0,1),loss(1,1)
        for old,actual in [(l0,opts["minus"]["unseen"]),(l1,opts["plus"]["unseen"])]:
            np.testing.assert_allclose(old,actual,rtol=1e-6,atol=1e-7)
        # Average the two possible orders of swapping the intercept and goal dependence.
        action=((l0-la)+(lg-l1))/2
        goal=((l0-lg)+(la-l1))/2
        np.testing.assert_allclose(action+goal,l0-l1,atol=1e-9)
        rows.append((l0,action,goal))
    base,bias,slope=np.mean(rows,axis=0)
    return [label(improvement(base-x,base)) for x in (bias,slope,bias+slope)]


def main():
    for task,name in TASKS.items():
        print(name,swap(task))
        data=load(f"switch-training-{task}.json")
        previous=load(f"postponed-choice-{task}.json")
        for name in data["ids"]:
            if name=="confirmation":
                print("Cube confirmation mechanism",swap(task,True))
                previous=load("postponed-choice-confirm-cube.json")
            def values(arm,metric):
                return np.asarray([data["splits"][str(s)]["arms"][arm][name][metric] for s in SEEDS])
            for s in SEEDS:
                row=data["splits"][str(s)]
                ref=previous["splits"][str(s)]
                assert row["train"]==ref["fit"] and row["cal"]==ref["cal"]
                np.testing.assert_allclose(row["arms"]["ordinary"][name]["regret"],ref["arms"]["ordinary"]["follow"]["regret"],rtol=1e-5,atol=1e-7)
            print(task,name,"retained",round(data["median_retained_norm"],3))
            for metric in ("regret","assignment"):
                print(metric,[(k,label(improvement(values("later_only",metric),values(k,metric)))) for k in ("ordinary","shuffled","unconstrained","factual","repeat_middle")])


def table(headers, rows):
    return "\n".join("| "+" | ".join(map(str,r))+" |" for r in [headers,["---"]*len(headers),*rows])


def write_study(seeds):
    split, direct, match, clockrows=[],[],[],[]
    for t,name in TASKS.items():
        first=load(f"switch-training-{t}.json")
        second=load(f"trajectory-assignment-{t}.json")
        clock=load(f"assignment-clock-{t}.json")
        assert first["ids"]==second["ids"]
        for s in SEEDS:
            assert first["splits"][str(s)]["cal"]==second["splits"][str(s)]["cal"]==clock[str(s)]["cal"]
        geo=second["geometry"]
        hits=lambda k:100*np.mean([v["observations"][k]["all_satisfied"]/v["observations"][k]["total"] for v in clock.values()])
        clockrows.append([name,geo["windows"],geo["cycle_stronger"],geo["pair_satisfied_cycle_violated"],*[f"{hits(k):.1f}%" for k in ("native","mean_action","clock")]])
        for n in first["ids"]:
            title=name if n=="primary" else name+" 另外48个起点"
            def gain(data,mode,control,metric):
                arr=lambda k:np.asarray([q["arms"][k][n][metric] for q in data["splits"].values()])
                return label(improvement(arr(mode),arr(control)))
            split.append([title,*swap(t,n!="primary")])
            direct.append([title,*[gain(first,"later_only",k,"regret") for k in ("ordinary","shuffled")],gain(first,"later_only","ordinary","assignment")])
            match.append([title,*[gain(second,"permutation",k,"regret") for k in ("ordinary","pair","shuffled","increment")]])
    phys=load("transition-physics-cube.json")
    pix={}
    layout=None
    for mode in ("ordinary","pair","permutation","shuffled"):
        results=[load(f"assignment-pixels-cube-{s}-24-{mode}.json") for s in seeds]
        follow,five,counts=[],[],[]
        for s,r in zip(seeds,results):
            assert r["mode"]==mode and r["seed"]==s and r["steps"]==24 and r["encoder_change"]>0
            assert r["plans"]==phys["groups"] and not set(r["train"]) & set(r["follow"]["ids"]+r["plans"])
            shape=(r["train"],r["follow"]["ids"],r["plans"])
            if layout is None:
                layout=shape
            assert layout==shape
            c=np.asarray(r["scores"]["cost"])
            selected=c==c.min(1,keepdims=True)
            five.append((selected*phys["error"]).sum(1)/selected.sum(1))
            follow.append(r["follow"]["regret"])
            counts.append(np.sum(r["counts"],0))
        pix[mode]=[np.array(a) for a in (follow,five,counts)]
    pixelrows=[]
    for mode,data in pix.items():
        n=len(seeds)*24*8
        costs=[label(improvement(x,y)) for x,y in zip(data[:2],pix["ordinary"][:2])]
        pixelrows.append([mode,*costs,*[f"{v}/{n}" for v in data[2].sum(0)]])
    body=[
        "# LeWM 的动作偏好与真实轨迹配对训练",
        "## 一条明确的候选主线",
        "同一起点沿日志动作滚动三步，三段动作前缀分别到达三张已知图像。一段日志因此能提供一道有确切答案的规划题：把三个前缀分别配给三个目标，使总终点代价最小。真实配对总代价为零。停在某个前缀表示截短规划时域，并不要求环境执行空动作。它产生的是不同时域的监督；能否帮助在相同时域选不同动作，要用物理分支另测。",
        "设 zᵢ 为第 i 帧的真实图像编码，pᵢ 为从同一初始帧自由滚动 i 步的预测。令 Cπ(P,Z) 为三对 pᵢ、zπ(i) 之间的平均坐标平方距离。训练保留原本的真实历史预测损失与三步自由预测损失，只加一项 maxπ [C恒等(P,Z) − Cπ(P,Z) + ½ Cπ(Z,Z)]。包含恒等排列，所以最小值为零。目标帧在此项中停止梯度。每个样本只枚举六种排列，用同一次前向的三个输出，推理和网络参数均不增加。",
        "若三个预测都平移相同向量，每一种错误配对与正确配对的代价差严格不变。逐项展开平方后，只剩预测位置与真实目标差的内积，所有目标差加和为零。因而训练只纠正会破坏端点对应的误差。回到真实预测 P=Z 时，每个非恒等项正好等于 −½ Cπ(Z,Z)。这两条性质都在运行时核对。该目标不保证模拟器的动作选择改善。",
        "## 先排除更简单的解释",
        "对上一轮两种等中间误差的干预，将每个目标的动作代价差拆成在日志目标上的代价差和换目标引起的增量。交换两部分、在真实物理分支上重新选动作，把两种交换顺序下的边际变化取平均。两列之和等于总变化。表中为相对负号干预的损失降幅，按起点配对自举的 95% 区间，正数表示改善。",
        table(["任务","固定目标偏好的贡献","随目标改变的贡献","总变化"],split),
        "另做一项训练对照：把真实中间帧的残差投到一个方向。沿这个方向共同移动两个候选预测时，当下的平方距离代价差完全不变，继续一步后对日志终点的代价差一阶不变，对另一个目标的代价差局部变化最大。另一个目标取日志中的分叉前一帧。普通多步预测、打乱目标变化的对照使用同一组训练和校准轨迹。投影保证的是局部干预性质，更新共享参数后其他样本的代价差仍可改变。",
        table(["任务","物理误选损失对普通训练","物理误选损失对错配目标","两动作两目标的物理分配损失对普通训练"],direct),
        "## 轨迹配对能提供多少新增监督",
        "四任务各 112 条原始轨迹，每条取三个重叠窗口。第 3 列是加入三元循环排列后最严重违反程度高于任一两帧交换的窗口数，第 4 列是两帧交换全部通过但三元约束失败的窗口数。后三列为每次划分的 32 条校准轨迹上，满足所有约束的窗口比例，先按划分计算再平均。平均动作是将标准化动作替换为零；只看时间的基线从训练集估计各时刻的平均位移。后两者均不读取实际执行的动作。",
        table(["任务","窗口","三元更强","仅三元检出","部署模型通过率","输入平均动作通过率","只看时间通过率"],clockrows),
        "真实训练使用同一部署模型的最后输出层，固定编码及用于拟合的滚动特征。每个种子按轨迹分成 80 条拟合和 32 条校准，64 次 AdamW 更新，校准集只选择更新幅度。测试时使用更新后的模型重新滚动。普通基线逐帧拟合相同的三个预测；pair 只允许交换两帧；shuffled 交换不同轨迹的三个目标但保留时间顺序；increment 额外回归去掉共同均值的三帧误差。每个主测试面板有 48 个训练外起点；Cube 另有 48 个与主面板分离的起点。动作代价来自模拟器，目标自身对应的动作从菜单排除。",
        table(["任务","物理误选损失对普通","对两帧交换","对错配目标","对中心化误差回归"],match),
        "## Cube 原始像素从头训练",
        f"随机初始化原生架构，64 条原始图像轨迹，批量 8，固定 24 次更新，种子 {', '.join(map(str,seeds))}。各条件使用相同初值、采样及优化器，全网参与更新。全部条件使用真实历史预测、三步自由预测和原有 SIGReg。共同后续动作评测有 {len(layout[1])} 个训练外起点；五步动作计划有 {len(layout[2])} 个。后面三列为训练窗口计数，窗口可重复。shuffled 的计数是用错配目标算的。百分比为对普通训练的物理损失降幅及按测试起点配对自举的描述性区间；区间不覆盖训练随机性、任务选择或多重比较。",
        table(["训练条件","后续动作误选","五步终点物理误差","约束激活","三元更强","仅三元检出"],pixelrows),
        "## 原创性和证据边界",
        "将既有结构化间隔用于同一日志里动作前缀与实际目标的一一分配，是本轮检验的具体设计。结构化最大间隔、以及视频帧间时间对应学习已有明确先例。实验主要看三元约束能否找到简单成对约束漏掉、且影响相同时域动作选择的错误。训练窗口的三元独有违反只见于 Reacher 的 3 例；其余三任务为零。当前证据不足以把该机制列为 LeWM 各任务的共同方法贡献。[结构化最大间隔](https://icml.cc/Conferences/2004/proceedings/papers/76.pdf) · [时间对应学习](https://openaccess.thecvf.com/content_CVPR_2019/html/Dwibedi_Temporal_Cycle-Consistency_Learning_CVPR_2019_paper.html)",
        "用 ICLR skill 的第二类模式把关系写入训练，再按第一类模式打乱关系、删除三元约束并检查物理结果。主面板在本项目过去的探索中用过。以上是小预算研究脚本结果，原项目训练与评测入口未修改，正式全量训练尚待有充分证据的候选。",
        "[机制拆分与结果生成](training-study/switch_report.py) · [方向训练](training-study/switch_training.py) · [轨迹配对](training-study/trajectory_assignment.py) · [时间对照](training-study/assignment_clock.py) · [像素端到端训练](training-study/assignment_pixels.py)",
    ]
    (HERE.parent/"LeWM-动作偏好与轨迹配对训练.md").write_text("\n\n".join(body)+"\n",encoding="utf-8")


if __name__=="__main__":
    main()
    import sys
    if len(sys.argv)>1:
        write_study(list(map(int,sys.argv[1:])))
