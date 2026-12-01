"""Rebuild the signed command discrepancy experiment from individual start-level counts."""
from pathlib import Path

import numpy as np

from protected_report import load
from single_center_report import diff,rate,table
from coordinate_handoff_summary import relative


HERE=Path(__file__).resolve().parent
TASKS=[('tworooms','TwoRoom'),('pusht','PushT'),('reacher','Reacher'),('cube','Cube')]


def report():
    intervention,trained,conditional,secondary,extra,donors=[],[],[],[],[],[]
    for task,label in TASKS:
        f=load('action-units-'+task)
        assert len(set(f['train']))==112 and len(set(f['test']))==48
        assert set(f['train']).isdisjoint(f['test'])
        base=f['original']
        oracle=f['oracle']['toward']
        intervention.append([label,relative([oracle['middle']],[base['middle']]),diff([oracle],[base]),
                             diff([oracle],[f['oracle']['away']]),diff([oracle],[f['oracle']['foreign']])])
        donor=load('command-donor-'+task)
        assert donor['test']==f['test']
        b=donor['arms']
        donors.append([label,f"{rate([b['raw']]):.2f}",diff([b['same']],[b['raw']]),
                       diff([b['same']],[b['wrong']]),diff([b['same']],[b['same_latent']]),
                       diff([b['own']],[b['raw']])])
        def arms(pack,key):
            assert set(pack['seeds'])=={'117','941','2027'}
            return [r[key] for r in pack['seeds'].values()]
        direct,plain=arms(f,'inverse'),arms(f,'ordinary')
        trained.append([label,f'{rate(plain):.2f}',f'{rate(direct):.2f}',diff(direct,plain),
                        diff(direct,arms(f,'equal')),diff(direct,arms(f,'flipped')),diff(direct,arms(f,'foreign')),
                        relative([r['normalized'] for r in direct],[r['normalized'] for r in plain])])
        if task in ('pusht','cube'):
            g=load('action-units-confirm-'+task)
            assert set(g['external']).isdisjoint(set(f['test'])|set(f['train']))
            direct,plain=arms(g,'inverse'),arms(g,'ordinary')
            extra.append([label,len(g['external']),f'{rate(plain):.2f}',f'{rate(direct):.2f}',diff(direct,plain),
                          diff(direct,arms(g,'equal'))])
        for tag,out in [('',secondary),('-visual',conditional)]:
            g=load('signed-command'+tag+'-'+task)
            assert g['train']==f['train'] and g['test']==f['test']
            def ctrl(k):
                return [r['selected'] for r in arms(g,k)]
            ours=ctrl('signed_units')
            out.append([label,relative([r['amplitude_error'] for r in ours],[g['base']['amplitude_error']]*3),
                        diff(ours,[g['base']]*3),diff(ours,ctrl('blind_units')),diff(ours,ctrl('absolute_units')),
                        diff(ours,ctrl('wrong_units')),diff(ours,ctrl('signed_two'))])
    cold=[load(f'unit-pixels-pusht-{s}') for s in (117,941,2027)]
    for r in cold:
        assert r['switch']==768 and r['total']==1024 and len(r['train'])==64
        assert len(set(r['train']+r['extra_test']+r['test']))==112
        assert r['test']==cold[0]['test'] and r['extra_test']==cold[0]['extra_test']
    pixels=[]
    for extra_set in (False,True):
        def metric(mode,k='rollout'):
            group=[r['arms'][mode] for r in cold]
            return [(v['extra'] if extra_set else v)[k] for v in group]
        for mode,label in [('ordinary','普通两步'),('inverse','按等效动作量'),('equal','方向等权'),('flipped','倒序权重'),('foreign','错配方向与权重')]:
            rows=metric(mode)
            pixels.append([16 if extra_set else 32,label,' / '.join(f'{rate([r]):.2f}' for r in rows),
                           f'{rate(rows):.2f}',diff(rows,metric('ordinary')),diff(rows,metric('equal')),
                           diff(rows,metric(mode,'shuffle')),f"{rate(metric(mode,'images')):.2f}"])
    intro=r"""# LeWM 的中间预测，相当于把已执行动作估错了多少？

**判断。** 有真值时，沿前向模型自身的动作方向调整修正量，PushT 与 Cube 的下一步动作选择分别提高 2.94 和 7.16 个百分点。只透露同一起点另一动作的实测中间帧，PushT 仍提高 2.40 个百分点，Cube 的点估计变为 −1.63 个百分点、区间跨零。至少在这两个任务上，知道哪类误差重要，并没有给出同一种可用的估计方法。把动作尺度直接写入训练损失后，四个任务均未稳定超过普通两步监督。PushT 从头训练的 32 个主测试姿态下降 3.98 个百分点，另 16 个姿态的点估计反向且区间跨零。就目前的证据，这种损失不宜升级为正式训练方案。

**研究问题。** 给定真实后继帧，把 LeWM 的预测向它移近，原则上可以任意修改潜变量。这里加一个物理上更容易解释的限制：只允许在原预测器内部微调刚执行的动作，再由同一个预测器重新生成中间状态。送给下一步预测器的历史动作记录始终保持为实际执行值。这个试验能区分三个问题：这种修正是否足以改变动作选择，训练能否学到数量，学到的数量能否超过普通两步训练。

## 一条训练规则

令 \(p=f(h,a)\) 是动作块 \(a\) 的预测，\(z\) 是真实后继帧的编码，\(e=z-p\)。对动作坐标做中心差分得 \(B=\partial f/\partial a\)。在局部线性假设下，想让预测尽可能接近真实后继，所需的最小范数动作改变量为 \(\delta^*=B^+e\)。若 \(B=U\Sigma V^\top\)，某一单位潜变量误差沿第 \(i\) 个输出方向出现时，所对应的动作误差为 \(u_i^\top e/\sigma_i\)。这一结论是最小二乘恒等式。它没有把模型内部的等效动作解释为环境实际执行的另一个动作。

在原有一步和两步监督上加一项，要求模型缩小在动作坐标中衡量的中间误差。

\[
L_{a}=\frac{\sum_{i\in S}(u_i^\top e)^2/\sigma_i^2}{\sum_{i\in S}1/\sigma_i^2}.
\]

集合 \(S\) 保留 99% 的平方奇异值之和。分母使每个样本各方向权重之和为一，所以训练量是归一化指标，有别于未归一化的物理动作误差。动作坐标在原数据上标准化，中心差分半径 0.125。计算几何的分支停止梯度。每个训练样本需额外查询 \(2d\) 个扰动动作，\(d\) 是一个展平动作块的维数；部署图和参数量无需改变。几何量为零时，这项监督也为零。检验的设计遵循“把任务关系写进训练约束”：在原模型、原样本和训练预算相同的条件下，依次只改变权重、对应关系或监督是否启用。

## 实测真值能做到多少

每个任务使用 48 个与训练日志分离的真实起点，每起点有六条动作分支和统一的下一动作。仅此诊断用真实后继计算 \(\delta^*\)，将其标准化均方根限制为 0.5，然后通过非线性原模型重新前向。主指标要求一对候选动作对另外两个真实目标均作出正确且相反的选择。下表报告中间潜变量 MSE 降幅，以及配对正确率差。区间按完整物理起点重抽 5,000 次。错配对照换用另一起点相应分支的修正量；反号对照保留本样本修正长度。

"""
    doc=intro+table(['任务','中间 MSE 降幅 (%)','真值修正减原模型 (pp)','减反号 (pp)','减错配 (pp)'],intervention)
    doc+="""

## 修改训练目标，直接检验原网络能否学到幅度

每任务 112 条日志，每条给出两个不跨轨迹的五帧窗口。用部署模型固定的几何微调原预测头最后一层，每臂三个种子、96 次更新、每批 24 条日志。普通两步组关闭附加项。方向等权组只去掉奇异值权重；倒序组在同一个可控空间内反转权重；错配组使用同一批次其他起点的方向和权重。它们共用数据、初始化、批次和更新数。最后一列直接测量训练针对的归一化误差，在留出分支上用相同原始预测器的几何衡量所有组。

"""
    doc+=table(['任务','普通两步 (%)','动作量训练 (%)','减普通 (pp)','减等权 (pp)','减倒序 (pp)','减错配 (pp)','归一化误差降幅 (%)'],trained)
    doc+="""

下表把同一训练规则和超参数用于第二组起点。Cube 仍是两步六分支；PushT 使用另外 25 个原数据重置姿态，每个姿态八条已记录的五步动作序列，从各自的起点图滚动五步并比较真实目标。两项复核均排除用于本轮预测头训练和主测试的起点。不同区间对应不同物理协议，分别解读。

"""
    doc+=table(['任务','额外起点','普通两步 (%)','动作量训练 (%)','减普通 (pp)','减等权 (pp)'],extra)
    doc+="""

## 只凭预测时可见信息，能否估计真值修正量？

为定位失败发生在哪一步，另冻结原模型，把每条训练轨迹的等效动作量作为监督。用当前与前一动作、当前视觉编码、前两帧的视觉位移，以及前一段已经观察到的带符号等效误差，回归下一段的修正量。使用训练起点的 48 个径向基中心和线性读出。80 条日志拟合，32 条另留日志按真实中间和下一帧的联合误差选择修正强度，只允许 0、0.25、0.5、1。测试期间不读取待预测的中间帧。对照分别去掉历史误差、仅给绝对值、打乱其所属起点，或用同容量读出直接最小化局部线性的一步与两步潜变量误差。该诊断以三帧观察历史为输入。

幅度误差在可识别的状态方向上比较，即比较预测的动作修正和真值动作修正经同一个局部导数映射回潜变量后的差。第一列相对完全不修正时的误差，正值表示改善。其余列为双目标动作正确率差。

"""
    columns=['任务','幅度误差降幅 (%)','减无修正 (pp)','减无历史误差 (pp)','减无符号历史 (pp)','减错配历史 (pp)','减同容量两步 (pp)']
    doc+=table(columns,conditional)
    doc+='\n\n只用动作记录与已观测误差的线性版本，列定义相同。\n\n'+table(columns,secondary)
    doc+="""

再给估计器一条更强的信息：额外透露同一起点另一条动作分支的真实中间帧，用它的等效动作误差来修正其余分支。轮流把六条分支中的一条作为校准样本，并从候选动作和评测目标中同时排除这条分支。另一起点的校准量、同一起点直接移植潜变量误差再换算为当前动作量，以及每个候选自己的真值修正，分别作对照。重复角色在起点内合并，区间以起点为独立单位。这项诊断使用原始规划接口通常得不到的额外真实观测。

"""
    doc+=table(['任务','原模型 (%)','同起点另一动作减原模型 (pp)','减错配起点 (pp)','减移植潜变量误差 (pp)','候选自身真值减原模型 (pp)'],donors)
    doc+="""

## 从原始像素随机初始化

使用 PushT 原数据中的 64 个训练姿态、每姿态六条实际轨迹。使用 LeWM 的紧凑架构，图像为 64×64，潜变量为 48 维，视觉编码器、动作编码器、预测器和投影头全部随机初始化。所有对照共享 768 次基础训练及优化器状态，然后用各自的训练项继续 256 步。每个更新批次和探针数量相同，动作几何按当前网络重算，附加项在真实后继目标处停止梯度。普通组也计算同样的动作探针。32 个主测试姿态之外，同步评估 16 个与拟合和主测试分离的姿态。种子依次为 117、941、2027。五步动作预测还与同起点打乱动作标签的预测比较；真实图像列直接使用各分支真实终点编码。

"""
    doc+=table(['起点数','训练','各种子正确率 (%)','平均 (%)','减普通 (pp)','减等权 (pp)','减打乱动作 (pp)','真实图像 (%)'],pixels)
    doc+="\n\n主测试集的下降主要集中在种子 2027，普通组 13.20%，动作量训练 1.27%。普通组与打乱动作组的差值区间跨零，说明紧凑模型从单帧滚动五步的动作辨别信号较弱。起点区间不能替代跨更多独立训练种子的复验。\n"
    doc+="""

**原创性与证据范围。** 已有工作研究了从连续潜变量恢复动作，亦有方法训练单独的逆动力学模型。这里检验的是用同一前向预测器的局部几何度量“这次状态预测错相当于多少动作”，以及这种具体尺度对后续选择是否有独立价值。伪逆的数学本身已有先例。主面板在过去的研究迭代中多次被使用，本报告区间条件于当前的种子、模型与动作菜单；论文规模训练、正式闭环成功率和与 SADL 的同条件比较都未覆盖。[Learning Intrinsic Dynamics in Latent World Models](https://arxiv.org/abs/2610.21612) · [Sensorimotor World Models](https://petr-ivashkov.github.io/sensorimotor-world-model.github.io/)

[动作量监督及真实分支干预](training-study/action_units.py) · [可观测历史的幅度估计](training-study/signed_command_memory.py) · [独立校准分支检验](training-study/command_donor.py) · [从头训练](training-study/protected_pixels.py) · [从逐起点记录重建结果](training-study/action_units_report.py)
"""
    return doc


if __name__=='__main__':
    path=HERE.parent/'LeWM-用等效动作衡量中间预测误差.md'
    path.write_text(report(),encoding='utf8')
    print(path)
