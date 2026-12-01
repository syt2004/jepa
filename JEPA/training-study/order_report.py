"""Summarize native order interventions and training tests with episode-paired uncertainty."""
import json
import numpy as np
from choice_report import HERE,TASKS,SEEDS,fmt,improvement,table,ratio
from motion_train import choose


def load(name):
    return json.loads((HERE/name).read_bytes())


def change(a,b):
    return fmt(improvement(np.asarray(a),np.asarray(b)))


def values(a,arm,path):
    def get(r):
        for k in path:
            r=r[k]
        return r
    return np.asarray([get(a[arm][str(s)]) for s in SEEDS])


def report():
    replay,oracle,learn,control,cut,cutlearn,kernels,cold=[],[],[],[],[],[],[],[]
    for task,name in TASKS.items():
        teacher=load(f"order-teacher-{task}.json")
        head=load(f"order-head-{task}.json")
        indirect=load(f"order-fit-{task}.json")
        shift=load(f"cut-fit-{task}.json")
        assert teacher["train"]==head["train"]==indirect["train"]==shift["train"]
        assert len(set(teacher["train"]))==112
        alltest=sum(teacher["test"].values(),[])
        assert len(alltest)==len(set(alltest)) and not set(alltest)&set(teacher["train"])
        for tag,t in teacher["oracle"].items():
            with np.load(HERE/f"order-{tag}-{task}.npz") as f:
                assert list(f["ids"])==teacher["test"][tag]
                gap=f["distance"]
                energy=np.square(f["end"][:,0].astype(float)-f["end"][:,1]).sum(1)
            label=name+{"primary":"","repeat":" 复验","external":" 复验"}[tag]
            g=t["gain"]
            replay.append([label,str(len(gap)),f"{np.median(gap):.3f}",str(np.count_nonzero(gap>1)),
                *[change(g["raw"][k],g["native"][k]) for k in ("endpoint","center","order")],
                f"{100*(1-sum(g['native']['order'])/sum(energy)):.1f}"])
            alpha,beta=teacher["coefficients"]["reverse"]
            single=teacher["coefficients"]["single"][0]
            oracle.append([label,f"{single:.2f}",f"{alpha:.2f} / {beta:.2f}",f"{t['best'][0]:.2f} / {t['best'][1]:.2f}",
                change(g["reverse"]["order"],g["single"]["order"]),change(g["reverse"]["order"],g["random"]["order"]),
                change(g["reverse"]["endpoint"],g["raw"]["endpoint"])])
            ta=teacher["arms"]
            score=lambda arm,k:values(ta,arm,("order",tag,k))
            learn.append([label,change(score("reverse","order"),score("two","order")),
                         change(score("reverse","order"),score("single","order")),
                         change(score("reverse","order"),score("random","order")),
                         change(score("reverse","mse"),score("two","mse"))])
            if tag not in head["test"]:
                continue
            assert head["test"][tag]==shift["test"][tag]==indirect["ids"][tag]==teacher["test"][tag]
            ha=head["arms"]
            hs=lambda arm:values(ha,arm,("order",tag,"order"))
            control.append([label,*[change(hs("odd"),hs(b)) for b in ("two","factual","raw","wrong")],
                            change(values(ha,"odd",("general","plan_error")),values(ha,"two",("general","plan_error"))) if tag=="primary" else "—"])
            o=indirect["arms"]
            ks=lambda arm:o[arm]["order"][tag]["scores"]["rollout"]["order"]
            kernels.append([label,*[change(ks(arm),ks("native")) for arm in ("odd","full","unadjusted","shuffled","direct")]])
            sa=shift["arms"]
            cs=lambda arm:values(sa,arm,("order",tag,"order"))
            cutlearn.append([label,*[change(cs("cut"),cs(b)) for b in ("three","scaled","average","wrong")],
                            change(values(sa,"cut",("general","imagined","effect_error")),values(sa,"three",("general","imagined","effect_error"))) if tag=="primary" else "—"])
        s=shift["cut_audit"]
        percent=lambda numerator,denominator:fmt(ratio(np.array(numerator),np.array(denominator)))
        cut.append([name,percent(s["gap"],s["native"]),*[percent(s["directions"][k],s["native"]) for k in ("cut","average","wrong","motion")]])
    phys=load("transition-physics-tworooms.json")
    runs={k:load(f"motion-pixel-tworooms-941-48-order-{k}.json") for k in ("two","odd","factual","raw","wrong")}
    base=runs["two"]
    for k,name in (("two","普通两步"),("odd","扣除公共残差后监督顺序"),("factual","同残差监督事实终点"),("raw","完整残差监督顺序"),("wrong","错配残差监督顺序")):
        v=runs[k]
        assert all(base[s]==v[s] for s in ("train","test","plans")) and v["plans"]==phys["groups"]
        assert v["order"]["ids"]==base["order"]["ids"] and not set(v["order"]["ids"]) & set(v["train"])
        succ,err=[choose(v["scores"]["cost"],np.array(phys[j]))[0] for j in ("success","error")]
        o=v["order"]
        cold.append([name,f"{succ.sum():g}/57",f"{err.mean():.3f}",f"{np.mean(o['rollout']['distance']):.3f}",
                     change(o["rollout"]["distance"],base["order"]["rollout"]["distance"]),
                     f"{100*(1-sum(o['rollout']['error'])/sum(o['energy'])):.1f}"])
    doc=[
        "# LeWM · 正确的中间图像，能否教会模型正确的动作顺序？",
        "**Reacher 渲染复核。** 本文表格保留原重渲染条件。匹配档案图像的固定亮度与颜色差异后，真中间帧仍使顺序误差上升，主样本为 30.85%，独立复验为 22.48%。复验中排除了参与外观校准的 5 个起点。[配对复核与原始数据](LeWM-固定动作与起点条件训练实验.md)",
        "在 Reacher 上，给模型正确的中间图像让两个终点各自更准，却让两个动作顺序的预测差更不准。两组独立起点重复得到这个结果。PushT 呈现相反的顺序效应。用日志估计公共位置与动作差应接受的不同修正后，小训练仍未稳定优于一个共同系数。关于这个差错究竟来自方向、幅度还是状态残差，见[后续机制和训练检验](LeWM-预测残差与后续动作实验.md)。",
        "## 真实回放",
        "从同一模拟器状态执行相同前缀，再分别执行日志中的两个动作块 AB 和 BA。每块包含五个原始动作，块内顺序不变。将 AB 的十个动作改为分批提交，核对物理终态和图像编码相同。这个零差异是回放实现的校验。另一个真正改变因果过程的干预是交换 A 和 B。",
        "部署模型先自己预测中间帧，再预测两条轨迹的终点。随后只将中间帧换成各分支真实图像的编码，保留模型权重、动作及其余历史。表中正值表示换帧后误差下降。物理间距以各任务容差为单位。顺序解释率是原预测对两真实终点差的解释率。所有 95% 区间按完整起点配对重抽 5000 次，三种子训练先在同一起点取均值；不包含训练种子间的不确定性，未校正多重比较。",
        table(["任务","起点","AB 和 BA 物理间距中位数","间距超一容差数","终点 MSE 降幅%","两终点均值误差降幅%","动作顺序误差降幅%","原顺序解释率%"],replay),
        "## 要学的量",
        r"用 $p_A,p_B$ 记两种顺序的终点预测，真实值为 $y_A,y_B$。平均终点平方误差严格等于 $\|[(p_A-y_A)+(p_B-y_B)]/2\|^2+\|[(p_A-y_A)-(p_B-y_B)]/2\|^2$。第一项影响两个候选的共同位置，第二项影响换顺序时终点移动多少。两个指标可以向相反方向变化。",
        "候选训练规则使用日志的真实中间图像构造监督。对一条事实轨迹，记两步滚动终点为 p，换回真中间帧所得终点为 q。令 d=q−p，e=y−p。用不同轨迹中初始编码相近、两个动作块近似倒序的样本配对。对 d 与 e 的配对均值和配对差，各用无截距最小二乘估计一个系数 α、β。对每个成员，用 p 加上 α 倍公共修正和 β 倍偏离配对均值的修正作教师目标。拟合教师系数时按轨迹四折交叉拟合，训练与推理均不需要模拟器生成的新标签，推理沿原模型。",
        "配对搜索使用初始编码及两个动作的归一化平方距离。本方法依赖相似历史的倒序轨迹能近似补全另一种顺序。对照用随机异轨迹配对、同一个标量、完整真帧修正、普通两步训练。另用已实测的 AB 与 BA 计算该面板上最佳两系数，只作诊断。这个面板最佳值用到了两个真实未来。",
        table(["任务","日志单系数","日志拟合 α / β","真实配对事后 α / β","顺序误差对单系数降幅%","对随机配对降幅%","终点误差对完整真帧修正降幅%"],oracle),
        "每任务 112 条原轨迹、3 个种子，每个种子同批次、48 次更新，微调部署预测头最后一层。训练时缓存原预测器产生的中间状态；评测时让训练后的模型自行滚动。辅助目标每样本只使用两条真实轨迹，各成员有自己的事实终点。以下直接比较训练后的模型。",
        table(["任务","顺序误差对普通两步降幅%","对单系数%","对随机配对%","终点 MSE 对普通两步%"],learn),
        "## 推理前可以计算的两种替代信号",
        "首先直接用两个可计算的顺序终点之差学习。每次让预测器做 AB 与 BA，使用事实 AB 的残差作为方向。拟议对照按初始状态和无序动作对的相似度，以同批其他日志的残差均值估计公共误差，再用剩余部分监督顺序差。同一事实终点的普通两步监督始终保留。拟合辅助项时，直接更新事实终点与更新两分支的端点梯度范数匹配。该估计依赖数据对两种顺序的覆盖，交换动作不会凭空产生真实 BA 标签。",
        table(["任务","顺序误差相对普通两步降幅%","相对同残差更新事实终点%","相对完整残差%","相对错配残差%","五步物理终点误差对两步%"],control),
        "另用核岭回归作为独立读出实验。对交换两个动作取不变和变号两部分，以实际两步终点残差拟合。验证轨迹选择正则强度，物理回放不参与选择。比较只部署变号部分、全部部署、单独拟合变号部分、错配残差、直接预测两块终点。直接预测器只看第一帧和两块动作，容量和历史不同。反对称核有现成理论。[Pahikkala 等](https://arxiv.org/abs/1506.05950)",
        table(["任务","变号部分对部署基线的顺序误差降幅%","全部修正%","单独拟合变号部分%","错配%","两块直接预测%"],kernels),
        "第二个信号来自移动模型切点。用四帧窗口中的三段动作 ABC，比较先直接预测 AB、再递推 C，与先递推 A、再直接预测 BC。一个动作块用部署预测器的单帧模式，两块用同一个状态与有序动作对核预测位移，正则强度固定为 0.1。两条路径起点、原始动作和真实终点均相同，但模型与历史容量不同，因此这里只测这套短时与长时模型产生的切点差。原 LeWM 的三步预测使用其正常增长的历史窗口。",
        r"令两个切点给出的终点之差为 $w$，正常三步预测残差为 $e$。能沿切点方向修正的误差能量为 $\langle e,w/\|w\|\rangle^2$。训练时用该项增加正常三步终点损失的对应分量。二步预测器按原训练轨迹四折交叉拟合，生成某条训练样本的方向时排除其整条轨迹。下表为 48 条留出轨迹的误差能量比，高数值只证明事后可校正量足够大。",
        table(["任务","切点差能量 / 原三步误差%","沿切点差可修正%","沿两切点均值至原预测可修正%","错配切点方向%","真实位移方向%"],cut),
        table(["任务","训练后顺序误差对普通三步降幅%","对逐样本同范数加权%","对两切点均值方向%","对错配方向%","六动作差误差对三步%"],cutlearn),
        "## 像素端到端小实验",
        "TwoRoom 原视觉编码器、预测器、投影头及动作编码器全部随机初始化，保留 SIGReg。种子 941，64 条训练轨迹，每批 8、48 次更新。本节检验直接训练动作顺序差的规则。57 个起点各有 6 条已回放五步计划；另一批 48 个独立起点各有 AB、BA 两条真实终点图像。依次将两个真实终点作目标，从两个候选里选择并读取物理距离。解释率采用每个模型自身的视觉编码，所以跨模型以物理结果为准。",
        table(["方法","五步成功","五步物理误差","顺序选择的物理距离","该距离对两步降幅%","本模型顺序解释率%"],cold),
        "按 ICLR skill 的第一类模式，仅替换中间图像，区分公共位置与动作顺序。第二类模式用于训练时显式区分这两项。时间切分约束和多步预测都有先例，具体可检验的主张是这些信号能否改善 LeWM 的真实动作选择。[Deep-OSG](https://arxiv.org/abs/2302.03358) · [PlaNet](https://proceedings.mlr.press/v97/hafner19a.html)",
        "[真实交换回放](training-study/choice_branches.py) · [配对教师训练](training-study/order_teacher.py) · [动作顺序损失](training-study/order_loss.py) · [切点实验](training-study/cut_train.py) · [像素复验](training-study/motion_pixels.py) · [统计脚本](training-study/order_report.py)",
    ]
    (HERE.parent/"LeWM-真实中间帧与动作顺序实验.md").write_text("\n\n".join(doc)+"\n",encoding="utf-8")


if __name__=="__main__":
    report()
