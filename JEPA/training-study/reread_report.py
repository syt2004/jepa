"""Recompute per-start physical decisions and paired intervals from local experiment outputs."""
import json
from pathlib import Path

import numpy as np

from coordinate_handoff_summary import relative
from single_center_report import diff,rate,table


HERE=Path(__file__).resolve().parent


def load(name):
    return json.loads((HERE/(name+'.json')).read_bytes())


def report():
    oracle,choices,readout,distill,expanded,original,plans,amplitude,information=[],[],[],[],[],[],[],[],[]
    for task,label in [('tworooms','TwoRoom'),('pusht','PushT'),('reacher','Reacher'),('cube','Cube')]:
        initial=load(f'visual-reread-{task}')
        if 'fork' in initial['tests']:
            def pilot(mode):
                return [r[mode]['tests']['corrected']['fork'] for r in initial['seeds'].values()]
            original.append([label,len(initial['tests']['fork']),diff(pilot('image'),pilot('cls')),
                             diff(pilot('image'),pilot('global')),diff(pilot('image'),pilot('swap'))])
        if 'plan' in initial['tests']:
            def distance(mode,kind):
                return [r[mode]['tests'][kind]['plan']['distance'] for r in initial['seeds'].values()]
            plans.append([label,len(initial['tests']['plan']),
                          relative(distance('image','corrected'),distance('image','original')),
                          relative(distance('image','corrected'),distance('cls','corrected'))])
        d=load(f'visual-reread-confirm-{task}')
        def scores(mode,arm):
            return [s[mode]['tests'][arm]['fork'] for s in d['seeds'].values()]
        def metric(mode,arm,k):
            return [r[k] for r in scores(mode,arm)]
        den=metric('image','original','mse')
        oracle.append([label,len(d['tests']['fork']),sum(scores('image','original')[0]['trials']),
                       *[relative(metric(m,'oracle_span','mse'),den) for m in ('image','swap')],
                       relative(metric('image','oracle_span','mse'),metric('swap','oracle_span','mse')),
                       relative(metric('image','oracle_full','mse'),den),
                       diff(scores('image','oracle_span'),scores('image','original'))])
        choices.append([label,relative(metric('image','corrected','mse'),den),
                        *[diff(scores('image','corrected'),scores(m,'corrected')) for m in ('direct','cls','swap')]])
        q=load(f'visual-reread-measure-{task}')
        assert q['tests']==d['tests'] and q['train']==d['train']
        def measured(mode):
            return [r[mode]['tests']['corrected']['fork'] for r in q['seeds'].values()]
        readout.append([label,*[diff(measured('paired'),measured(m)) for m in ('unpaired','generic','no_read','wrong_write')]])
        t=load(f'reread-distill-{task}')
        assert t['groups']==d['tests']['fork'] and set(t['groups']).isdisjoint(t['train'])
        def fitted(mode):
            return [r[mode] for r in t['seeds'].values()]
        distill.append([label, *[f'{rate(fitted(m)):.2f}' for m in ('two','image')],
                        diff(fitted('image'),fitted('two')),diff(fitted('image'),fitted('swap')),
                        relative([r['mse'] for r in fitted('image')],[r['mse'] for r in fitted('two')])])
        cond=load(f'reread-information-{task}')
        assert cond['groups']==t['groups']
        def condrows(key):
            return [v[key]['test'] for v in cond['seeds'].values()]
        irows,prows=condrows('image'),condrows('pooled')
        information.append([label,relative([r['middle'] for r in irows],[r['middle'] for r in prows]),
                            relative([r['mse'] for r in irows],[r['mse'] for r in prows]),
                            diff(irows,prows),diff(irows,condrows('foreign'))])
    for task,label in [('pusht','PushT'),('reacher','Reacher')]:
        t=load(f'reread-logged-{task}')
        assert len(t['seeds'])==3 and set(t['train']).isdisjoint(t['cal']+t['test'])
        def trial(mode,key):
            return [r[mode][key] for r in t['seeds'].values()]
        expanded.append([label,len(t['train'])*(6 if task=='pusht' else 1),len(t['physical']) if 'physical' in t else len(t['test']),
                         '/'.join(str(v['image']['step']) for v in t['seeds'].values()),
                         diff(trial('image','physical'),trial('direct','physical')),
                         diff(trial('image','physical'),trial('image','switched')),
                         diff(trial('image','physical'),trial('foreign','physical')),
                         relative([np.array(v)[:,1] for v in trial('image','factual')],
                                  [np.array(v)[:,1] for v in trial('direct','factual')])])
        checked=load(f'reread-logged-scale-{task}')['seeds']['117']
        own,other=checked['image'],checked['direct']
        amplitude.append([label,own['step'],own['strength'],other['step'],other['strength'],
                          diff([own['physical']],[other['physical']]),
                          diff([own['fixed']],[own['fixed_swapped']])])
    doc=r"""# LeWM 能否从原图补回中间状态丢失的信息

**实验判断。** 原图能提供与该场景匹配的误差方向。最清楚的是 Reacher：给定真实中间误差，沿本图的八个方向修正后，终点误差下降 44.99%；换用另一张图的八个方向只下降约 12%。实际上从已有输入预测修正量时，本图对全局残差方向在 Reacher 的动作选择优势为 0.06 个百分点，区间跨零。四任务的配对比较均未建立独立的规划收益。现有证据支持继续研究有符号误差能否预测，不能支持把重读原图列为定稿算法。

**问题。** 上一轮已经确认，真实值能修正部分敏感方向，另一个读出器很难猜准这些值。这次固定原预测器和目标距离，只改变模型可从最近一张真实图像取回的信息，再检验最终物理动作选择。候选机制是，两个图像的全局表示即使相似，改变注意力查询时也可能读出不同的局部内容。

**算法。** 用 \(R_I(q)\) 表示最后一个 ViT 块在图像 \(I\) 上以查询 \(q\) 汇聚图像块、再通过原投影头得到的状态。给原中间预测 \(p\) 加上 \(R_I(q+\delta)-R_I(q)\)，其中 \(\delta\) 从当前状态和动作学习。原查询对应的输出与 LeWM 的原编码逐批核验。动作候选共享同一张真实起点图像，预测下一步和给目标计分均使用 LeWM 原来的函数。

对一头注意力 \(v(q)=\sum_j\alpha_j(q)v_j\)，局部变化满足 \(\partial v/\partial q=\mathrm{Cov}_{\alpha}(v_j,k_j)/\sqrt{d}\)。原读出保留一个加权均值；不同查询的响应还依赖同一图像中键和值的协方差。因此，检验额外视觉信息的直接办法是让原状态、动作、目标保持一致，只交换产生查询响应的图像。

**理论判据。** 令 \(e=z_{\mathrm{实测}}-p\)，\(Z=E(I)\)，两组同样可见的动作和历史记为 \(A\)。在平方损失、有限二阶矩和任意可测预测函数下，条件期望的正交分解给出

\[
\min_g\mathbb E\|e-g(Z,A)\|^2-\min_h\mathbb E\|e-h(I,A)\|^2
=\mathbb E\|\mathbb E[e\mid I,A]-\mathbb E[e\mid Z,A]\|^2.
\]

即使一张图给出的子空间包含很大的真实误差，如果同一图像和动作下修正方向的正负不可预测，实践中仍可能没有收益。两者对应不同的量：理想投影测误差在该空间里的能量，部署模型需要预测给定现有信息后的有符号均值。该恒等式针对误差均方值；物理动作排序的改善须另行实测。以下有限样本对照不能估计所有可测预测器的最优值。

## 已知真实中间状态时，原图能提供哪些修正方向

四任务各自先在原训练集取 64 条六帧日志。以八个固定随机查询方向作对称差分，经完整编码器末端得到每张图自己的八个响应方向。在另外一组未参加本次拟合的起点，模拟器先执行同一段前缀，再分叉执行八个控制。只在训练以外的诊断中，将真实中间误差正交投影到这八个方向，再推进下一步。错图组使用另一测试起点的子空间。完整真值组直接输入整个真实中间状态。下表是终点潜变量 MSE 相对原模型的降幅，最后一列是两目标动作选择的正确率变化。

"""
    doc+=table(['任务','起点','合格比较','本图八维，降幅 (%)','错图八维，降幅 (%)','本图八维对错图八维降幅 (%)','完整中间真值，降幅 (%)','本图八维对原模型 (百分点)'],oracle)
    doc+=r"""

## 只从训练日志和起点作实际预测

每个种子取 48 条轨迹拟合，16 条选择岭强度，允许零修正。用下一步预测器的对称差分拟合中间误差和终点误差的联合局部最小二乘，每次测试都运行原非线性预测器。对照使用从训练残差学出的全局八维子空间、由全局表示线性预估的本图方向、或交换原图。对照和处理使用相同的动作、轨迹、参数化系数及校准规则。三个种子共享测试起点，先做配对平均，再以起点为单位重抽 5,000 次；区间只刻画固定动作库、这些种子和已测试起点的波动。正确率差均为百分点。

"""
    doc+=table(['任务','本图对原模型 MSE 降幅 (%)','正确率对全局残差子空间','正确率对全局表示推测本图','正确率对交换图像'],choices)
    doc+="""

另一项检验把原预测位移投影到同一张图的八个正交坐标，再用这些读数和原状态、动作学习修正系数。下表对比只交换读取坐标、读写均用全局残差坐标、读取用全局而写入仍用本图、只交换写入坐标。各组参数量相同。

"""
    doc+=table(['任务','本图读写对错图读取','对全局读写','对全局读取','对错图写入'],readout)
    doc+="""

另用核岭回归直接预测完整的 192 维有符号中间误差，允许输出落在八个视觉方向之外。基础核使用原状态、原预测位移、动作三种距离，均按训练样本的中位平方距离定标。增广模型允许再按本图查询响应的相似程度选择邻近训练轨迹，保留完全退回基础核的选项。所有正则与混合强度在同一校准分组选择。这样可以检验原图特征对条件均值是否提供样本外增益。如表中未观察到收益，结论只适用于该信息摘要和估计器。

"""
    doc+=table(['任务','本图对基础核，中间 MSE 降幅 (%)','终点 MSE 降幅 (%)','正确率对基础核 (百分点)','正确率对错图核 (百分点)'],information)
    doc+="""

原任务面板也保留在下表。前三个双目标面板与上述统一八动作面板在候选和预测长度上有差异。五步计划按选中计划与记录目标的实际物理距离计分。

"""
    doc+=table(['任务','原面板起点','本图对全局表示推测本图','本图对平均视觉方向','本图对交换图像'],original)
    doc+='\n\n'+table(['任务','五步起点','选中计划终距对原模型降幅 (%)','终距对全局表示推测本图降幅 (%)'],plans)
    doc+="""

## 扩大训练集，放开整个查询向量

PushT 采用 64 个训练姿态，每姿态六条不同原始视频，16 个姿态校准、32 个姿态测试。Reacher 从原始压缩档案抽取 448 条不同训练轨迹、64 条校准轨迹、64 条事实留出轨迹，物理测试另用一组模拟器分支。每个处理从零初始化同形状的线性层，输入为原状态、原预测位移和动作。测试完整的 192 维查询，直接输出修正的对照按初始扰动响应均方根匹配尺度。三种随机种子各训练 192 次更新，按校准集的一步与两步误差之和选择 0、48、96 或 192 步。冻结部署模型，这项试验只训练新读出。测试时交换图像只改变本次重读的键值与该块残差，不动原预测或系数。另有从训练起就交换图像的相同模型。

"""
    doc+=table(['任务','原训练轨迹','物理测试起点','本图选中步数','本图对直接修正','同一模型对测试时换图','本图对错图训练','事实终点 MSE 对直接修正降幅 (%)'],expanded)
    doc+="""

若选中第零步，测试时换图也会自动得到零差。为检验被关闭的查询是否依然学到了图像信息，另以种子 117 比较固定训练至第 192 步的同一模型，强制全量使用修正，再交换测试原图。另在该种子的四个非零检查点上校准修正强度，候选为 0、1/32、1/8、1/2、1。两种训练法使用相同选择规则。最后一列的换图比较始终使用非零训练检查点及强度 1，与校准选择独立。

"""
    doc+=table(['任务','本图步数','本图强度','直接修正步数','直接修正强度','校准后本图减直接 (百分点)','固定非零查询，本图减换图 (百分点)'],amplitude)
    doc+=r"""

## 只在训练时使用图像方向

训练原动力学最后一层，保留普通下一步与两步监督，将中间状态误差 \(e\) 的梯度改为它在本图子空间上投影的方向，并将长度恢复至 \(\|e\|\)。每个非零样本与普通训练对中间预测施加同样长度的梯度。推理只运行原模型。每任务 64 条训练日志，三种子、每组 96 次配对更新。错图组执行同样的计算并将子空间交换给另一起点。下表为与前述统一物理面板相同的起点和动作。

"""
    doc+=table(['任务','普通两步正确率 (%)','本图训练正确率 (%)','本图减普通 (百分点)','本图减错图 (百分点)','本图对普通终点 MSE 降幅 (%)'],distill)
    doc+="""

## 结论边界

使用真实中间帧的结果只说明原图所定义的方向能容纳多少有用修正。可部署方法还必须从预测时已有的信息判断修正的符号和大小。各试验复用了项目的部分任务面板，均为离线动作选择，正式闭环成功率、整网从头训练以及相对于 SADL 的优势仍缺少验证。

DINO-WM 已直接用图像块特征做视觉规划，CAPE 已研究从初始观察和候选动作并行预测潜在轨迹。这里被单独检验的是一个更具体的问题：沿原编码器对当前图像的查询响应修正中间预测，交换产生响应的图像后，效果是否随之消失。文献关联用于设对照，本次结果也不足以证明首创。[DINO-WM](https://arxiv.org/abs/2411.04983) · [CAPE](https://arxiv.org/abs/2606.07304)

## 复现

在项目根目录使用 le-wm 环境。依次运行以下命令，将 TASK 替换成 tworooms、pusht、reacher 或 cube。最后两种完整查询试验只使用 pusht 和 reacher。中间编码按需从原始数据重建。

```text
python training-study/visual_reread.py TASK
python training-study/visual_reread.py TASK --confirm
python training-study/visual_reread.py TASK --measure
python training-study/reread_distill.py TASK
python training-study/reread_information.py TASK
python training-study/reread_logged.py TASK
python training-study/reread_logged.py TASK --scale
python training-study/reread_report.py
```

[视觉重读和配对训练](training-study/visual_reread.py) · [更大样本完整查询](training-study/reread_logged.py) · [只修改训练梯度](training-study/reread_distill.py) · [原模拟器物理分支](training-study/action_frame_coordinates.py)
"""
    return doc


if __name__=='__main__':
    path=HERE.parent/'LeWM-从原图修正中间预测.md'
    path.write_text(report(),encoding='utf8')
    print(path)
