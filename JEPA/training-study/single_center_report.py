"""Rebuild the Chinese single-log, shared-displacement study from per-start counts."""
import json
from pathlib import Path

import numpy as np


HERE=Path(__file__).resolve().parent


def load(name):
    return json.loads((HERE/name).read_bytes())


def rate(rows):
    return 100*np.mean([sum(r["correct"])/sum(r["trials"]) for r in rows])


def diff(rows, baseline):
    n=np.asarray(rows[0]["trials"])
    for r in rows+baseline:
        np.testing.assert_array_equal(r["trials"],n)
    delta=np.mean([np.subtract(r["correct"],b["correct"]) for r,b in zip(rows,baseline,strict=True)],0)
    draws=np.random.default_rng(8012).multinomial(len(n),np.full(len(n),1/len(n)),5000)
    den=draws@n
    lo,hi=np.quantile(100*(draws@delta)[den>0]/den[den>0],[.025,.975])
    return f"{100*delta.sum()/n.sum():+.2f} [{lo:+.2f}, {hi:+.2f}]"


def table(header,rows):
    return "\n".join(["| "+" | ".join(map(str,row))+" |" for row in [header,["---"]*len(header),*rows]])


def report():
    single=load("single-center-pusht.json")
    audit=load("reset-switch-audit-pusht.json")["arms"]
    native=load("menu-center-logged.json")["oracle"]["logged"]
    oracle=lambda data,k: {"trials":data["trials"],"correct":data[k]}
    geom=[]
    for name, row in [
        ("原模型", audit["native"]["capacity"]), ("只换共同位置",audit["mean"]["capacity"]),
        ("只换动作之间的差",audit["difference"]["capacity"]),("换成真实终点",audit["end"]["capacity"]),
        ("只用同起点另外四条轨迹估共同偏移",oracle(native,"disjoint")),
        ("换用其他起点的四条轨迹",oracle(native,"wrong_start"))]:
        geom.append([name,f"{rate([row]):.2f}%",diff([row],[audit["native"]["capacity"]])])
    fits=[]
    for panel,label in [("original","原留出动作"),("new_plans","另外抽取的动作")]:
        def arm(k):
            return [v["arms"][k][panel] for v in single["splits"].values()]
        for k,model in [("native","原模型"),("ordinary","逐动作回归"),("average_ordinary","逐动作回归后取平均"),
                        ("raw","用单个真实终点直接教中心"),("wrong","减去另一动作的预测"),
                        ("single","用实测动作残差教中心"),("projected","仅监督会移动动作分界面的分量"),
                        ("kernel_single","用核回归学习共同偏移"),("kernel_ordinary","逐动作核回归"),
                        ("kernel_average","逐动作核回归后取平均"),("kernel_all_labels","核回归训练使用全部真实终点"),
                        ("achieved","用起点和目标图像预测目标端偏移"),("goal_only","只看目标图像"),
                        ("wrong_test_goal","使用另一目标的偏移"),("wrong_training_goal","打乱训练日志中的目标图像"),
                        ("shuffled_directions","打乱训练起点与动作方向的对应"),("all_labels","训练时使用全部真实终点")]:
            fits.append([label,model,f"{rate(arm(k)):.2f}%",diff(arm(k),arm("ordinary"))])
    cross=[]
    for task,name in [("reacher","Reacher"),("pusht","PushT"),("cube","Cube"),("tworooms","TwoRoom")]:
        x=load(f"long-menu-center-{task}.json")
        r=x["oracle"]
        def fmt(k):
            return f"{rate([oracle(r,k)]):.2f}%"
        shifts=[v["arms"]["single"] for v in x["splits"].values()]
        ordinary=[v["arms"]["ordinary"] for v in x["splits"].values()]
        cross.append([name,len(x["ids"]),sum(r["trials"]),fmt("base"),fmt("same_menu"),fmt("disjoint"),
                      fmt("wrong_start"),f"{rate(shifts):.2f}%",diff(shifts,ordinary)])
    pixels=[]
    for mode,name in [("ordinary","普通多步"),("raw","直接教中心"),("wrong","错配动作"),("single","实测动作残差")]:
        r=load(f"single-center-pixels-117-{mode}.json")["scores"]
        pixels.append([name,*[f"{rate([r[k]]):.2f}%" for k in ("native","adjusted","oracle","images")]])
    var=single["variance"]
    bank=load("stored-center-pusht.json")
    bank_rows=[]
    for key,desc in [("native","原模型"),("one","一个实测动作的残差"),("visual","八个实测动作的平均残差"),
                     ("known_pose","按真实姿态编号匹配八条日志"),("nearest_action","按动作相似度选最近一条残差"),
                     ("action_weighted","按动作相似度加权八条残差"),("unaligned","直接换成八个实测终点的均值"),
                     ("retrieved_endpoints","按同样的动作权重直接插值真实终点"),
                     ("shuffled_actions","打乱参考动作与残差后按动作相似度加权"),
                     ("incorrect","强制检索不同起点"),("unseen","从日志库排除所有测试姿态"),
                     ("action_weighted_unseen","排除所有测试姿态后按动作相似度加权")]:
        rec=list(bank["one"].values()) if key=="one" else [bank["arms"][key]]
        bank_rows.append([desc,f"{rate(rec):.2f}%",diff(rec,[bank["arms"]["native"]]*len(rec))])
    reductions=[100*(1-np.mean(var[k]["corrected"])/np.mean(var[k]["raw"])) for k in ("original","new_plans")]
    trans=load("transport-center-pusht.json")
    transport_rows=[]
    for tag,title in (("original","原留出动作"),("new_plans","另抽动作")):
        rows=trans[tag]
        for count in (1,8):
            keys=[key for key in rows["splits"] if key.split("_")[0]==str(count) and key.endswith("_8")]
            arms={k:[rows["splits"][key][k] for key in keys] for k in ("direct","transport","wrong_probe")}
            transport_rows.append([title,count,*[f"{rate(arms[k]):.2f}%" for k in arms],
                                   diff(arms["transport"],arms["direct"])])
    out=f"""# LeWM 怎样用一条真实轨迹教会一组动作预测共同定位

**本轮判断。** 在 PushT 中，用历史轨迹校正世界模型对新动作的预测，能在已记录的起点上把双目标选择正确率从 40.23% 提到 69.92%。直接用同一批真实终点插值只有 32.36%。去掉日志库中所有测试姿态后，相同的动作加权方法为 40.74%。从训练姿态拟合的共享线性校正，在另一批动作上只比普通逐动作回归高 0.04 个百分点。按相同预测长度复核四项任务，理想共同平移也未显示一致收益。现有证据支持在重复起点复用实测预测误差，尚不足以确定一条适合所有 LeWM 任务的训练算法。

## 研究问题

给定相同起点、两条候选动作和两个会使最优动作互换的目标，模型能否随目标切换动作？在 PushT 真实日志中，保留模型对动作差异的预测、只校准一组预测的共同位置，就能修复大量误选。由此可以提出一个训练问题：一条已执行动作的误差，能教会模型把其他备选动作放在更准确的位置吗？

这沿用先前观察到的早期误差方向会影响后续预测这一事实，进一步追问哪些终端误差能跨动作复用。终端干预能定位足以改变动作选择的误差成分；它单独无法识别该成分究竟由哪一步产生。

## 一次干预把两种误差拆开

185 个 PushT 初始姿态各取八条真实轨迹，使用同一张起点图像预测每条轨迹 25 个原子动作后的终点。100 个姿态训练，25 个校准，60 个测试。两个候选动作和两张目标图像分别来自四条不同轨迹，且物理距离给出的最优选择随目标反转，两次优势都大于 0.01 个任务距离单位。只有两次都选对才计成功，预测并列按等概率处理。6,162 次判断共享 60 个起点。表内区间以起点配对重采样 5,000 次，单位为百分点。

{table(["替换哪部分预测","两个目标都选对","相对原模型与 95% 区间"],geom)}

这里的理想干预使用测试时的真实终点。留四条参考轨迹的实验排除了这一对判断中的两个动作和两个目标；换用其他姿态的记录检验偏移对起点的依赖。由于相同物理姿态的起始图像可能有细微差别，统一用第一张图像生成候选预测。换回每条轨迹自己的起始图像时原模型为 41.07%。

## 单条日志的训练规则

令 $p_j$ 为候选动作 $j$ 的预测终点，$y_j$ 为对应真实图像的编码，$\\bar p$ 为所有候选预测的均值。只揭示实行动作 $I$ 的终点，给每个候选预测加上同一个可学习向量 $c$。它以起点及候选特征均值为输入。训练标签是 $y_I-p_I$。推理时输出 $p_j+c$，用原有平方距离评估目标。若向量垂直于所有动作差，改动后每对动作的代价差都保持原值。因此也检验了一个更有针对性的目标：

$$\\mathcal L=\\frac1K\\sum_j\\Big[(p_j-\\bar p)^\\top(c-\\mathrm{{sg}}(y_I-p_I))\\Big]^2.$$

这里候选方向也停止梯度。模型只为会移动动作选择分界面的分量负责。打乱不同起点的候选方向、保持目标残差和头部容量相同，是对这一设计的直接反证。冻结模型时，分别按两个目标使用带正则的线性回归；校准集选择正则及统一缩放，禁止使用物理测试标签。像素端到端小实验测试全向量目标。

**成立条件。** 若条件于起点和候选集合后等概率揭示一个 $I$，把模型视为固定，$\\bar p+y_I-p_I$ 就是候选真实均值的无偏估计。它的条件方差等于动作间残差 $y_I-p_I$ 的方差。方差能否下降取决于模型学到了多少动作间差异。在 PushT 原留出动作和另抽的动作上，逐维方差取平均后分别下降 {reductions[0]:.1f}%、{reductions[1]:.1f}%。一对动作的平方距离差在共同平移后恰好增加 $2(p_j-p_i)^\\top c$（按维度平均时再除以维数）。它解释了为什么保持动作差也能修正排序。方差推导本身没有给出排名成功率的下界。

## 从原始日志学习后的结果

每个训练姿态只揭示一个均匀抽出的终点，其他候选只给动作，三个随机种子重抽可见动作。所有可部署方法接受同一批标签。另抽的动作取自 32 个留出姿态，与第一批动作没有轨迹重合，但这 32 个姿态属于原有 60 个测试姿态。下表先在同一起点平均三次抽签结果，再对起点配对重采样，区间没有覆盖任意训练集重抽的变异。

{table(["动作集合","训练方法","两个目标都选对","相对逐动作回归与 95% 区间"],fits)}

核回归使用训练、校准和测试均分开的相同姿态划分。另一个信息对照在已执行的训练动作上，由起点和实际达成的终点图像回归该动作的预测残差；测试时把这个残差从目标图像编码中扣除，再照常计算目标距离。这测量提供目标图像能否帮助定位偏移。它依赖指定目标，不具有上面单标签均值估计的无偏保证。

## 在训练日志中见过同一起点时，能否直接修好新动作

这一项改变了训练与测试的划分方式。仍使用单独抽取的 32 组新动作，但允许离线日志库包含同一初始姿态的另外八条完整轨迹。这八条轨迹的动作与测试轨迹没有重合。部署时仅用起始图像编码检索最近的历史起点，把历史上的平均预测残差加到这一组新动作的预测终点。检索在 185 个参考姿态中匹配，32 次有 {sum(bank["matched"])} 次找回正确姿态，查询时不提供真实编号和新动作的结果。每次只揭示一条参考轨迹的试验平均三个抽签种子。

对于动作加权校正，记当前候选为 $a$、参考动作为 $b$，更新为 $p'(a)=p(a)+\\sum_b w(a,b)[y(b)-p(b)]$。权重是归一化动作序列之间负平方距离的 softmax，温度取当前查询候选与参考动作两两平方距离的平均。把所有权重设成相同就得到共同平移。直接插值真实终点的对照保留同样的日志、检索和权重，预测 $\\sum_b w(a,b)y(b)$。这两种结果的差异衡量保留世界模型对新动作的预测值有多重要。

{table(["离线日志的用法","两个目标都选对","相对原模型与 95% 区间"],bank_rows)}

这检验了已记录起点上的新动作泛化。只有在日志中确实有足够相近的起点时，才能把这里的收益用于部署判断。排除全部 32 个测试姿态后的结果给出同一检索算法在新起点上的直接对照。[离线日志检索实现](training-study/stored_center.py)

进一步测试能否把旧起点的校正迁移到新起点。给模型在两处起点输入完全相同的备选动作，从旧起点的预测中算出每对动作在校正后代价差改变了多少，把这个改变量施加到新起点的动作比较。若两个起点的动作差和误差仅相差同一个正交变换，内积不变，此迁移对代价差精确成立。检验使用前述 100 个训练姿态，逐查询平均最近八个参考起点，训练完全排除测试姿态。“错配”把探测动作产生的代价修正错配给其他动作。原始 JSON 也保留仅用最近一个起点的完整结果。[跨起点迁移实验](training-study/transport_center.py)

{table(["动作集合","每个参考起点的标签数","直接搬运误差","搬运动作代价差","错配探测动作","代价差迁移相对直接搬运与 95% 区间"],transport_rows)}

## 相同预测长度下的跨任务复核

四个任务统一为五次模型预测、25 个原子动作。每个起点用原模拟器回放六条预定动作序列；这些动作由日志动作与其他日志中的控制取平均生成，和上面的八条自然日志属于不同候选分布。每条回放到记录目标的物理距离均与独立存档逐项核对。目标取自另一条实际回放的终点图像。使用同起点其余两条轨迹进行理想校正。Reacher 使用单独标定的渲染外观修正，并排除标定姿态。不同任务的物理距离沿用项目原定义。数据和模拟器终态只用于诊断与测试。

学习对照取本任务 112 条普通训练日志。每个起点只有一条已执行动作，从相近训练起点借五条未执行的动作序列形成候选。训练和校准各自成组，和测试起点分离。每个划分用 80 条训练、32 条校准。行为策略在这些人造候选上的抽样概率未知，均匀揭示标签的理论不直接适用。表中“学得偏移”采用全向量训练目标。

{table(["任务","起点","反转判断","原模型","真实共同位置","其余两条估计","错误起点估计","学得偏移","相对逐动作回归与 95% 区间"],cross)}

## 像素随机初始化

PushT 另取 112 个姿态、每姿态六条原始轨迹。64 个训练姿态每个仅揭示一条视频，16 个姿态预留，32 个测试姿态。使用相同随机种子 117、相同次序和每批八个姿态，从像素随机初始化训练整个模型 24 次更新。除普通多步预测对照，三种方法均增设一个零初始化线性头并回归各自的标签。表内“真实中心”只替换共同位置，“真实终点”换入完整真实图像编码，两项都只作诊断。

{table(["训练方法","关闭修正头","打开修正头","真实中心","真实终点"],pixels)}

## 判断与复现

PushT 自然分支上的理想替换说明，共同位置的误差可以大幅改变动作选择。单标签训练能显著降低估计中心的标签方差。是否必须专门学习这一分量，取决于它相对逐动作回归的增益，以及从像素训练后能否带来可重复的规划改善。24 次更新的实验处在指标地板，不能预测充分训练后的结果。以上均为离线目标切换测试；正式闭环成功率、全量从头重训与顶会水平尚无实证结论。

统计上的残差校正与预测辅助推断有关；本文研究问题是同一起点的候选动作共同漂移如何改变目标切换，以及一条日志能否约束这一漂移。SCALE 研究状态几何监督下的潜空间距离校准，AnisoWM 研究用于规划的表示各向异性。这些工作构成比较背景，不能推出本训练法首次提出或优于它们。[Prediction-Powered Inference](https://arxiv.org/abs/2301.09633) · [SCALE](https://arxiv.org/abs/2608.16287) · [AnisoWM](https://arxiv.org/abs/2609.37441)

本轮实验沿用已部署模型和原数据集，研究脚本独立于官方训练和评测入口。重建数据、干预、拟合和结果表见 [真实分支提取](training-study/logged_forks.py)、[留出干预](training-study/menu_center.py)、[单标签实验](training-study/single_center.py)、[动作方向训练](training-study/menu_projection.py)、[四任务回放](training-study/long_menu_center.py)、[随机初始化实验](training-study/single_center_pixels.py) 和 [本报告生成器](training-study/single_center_report.py)。前序对照见 [目标切换与动作修正实验](LeWM-真实目标切换与动作修正.md)。
"""
    (HERE.parent/"LeWM-单条日志学习候选动作的共同偏移.md").write_text(out,encoding="utf8")


if __name__=="__main__":
    report()
