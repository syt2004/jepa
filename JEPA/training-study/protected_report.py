"""Rebuild this study's four-task and from-scratch results from per-pose measurements."""
import json
from pathlib import Path

import numpy as np

from single_center_report import diff,rate,table
from coordinate_handoff_summary import relative


HERE=Path(__file__).resolve().parent


def load(name):
    return json.loads((HERE/(name+'.json')).read_bytes())


def percent(a,b):
    return f'{100*np.sum(a)/np.sum(b):.2f}'


def transfer_report():
    tasks=[('tworooms','TwoRoom'),('pusht','PushT'),('reacher','Reacher'),('cube','Cube')]
    warm,exact=[],[]
    for key,title in tasks:
        trial=load('command-direct-'+key)
        q=load('command-transfer-'+key)
        assert trial['test']==q['test'] and len(set(trial['test']))==48
        rows=list(trial['seeds'].values())
        assert len(rows)==len(q['seeds'])==3
        base,cmd,state=([r[m] for r in rows] for m in ('two','command','state'))
        warm.append([title,f'{rate(base):.2f}',f'{rate(cmd):.2f}',diff(cmd,base),diff(cmd,state),
                     relative([r['fixed_propagated'] for r in cmd],[r['fixed_propagated'] for r in base])])
        old=list(q['seeds'].values())
        edit=[r['arms']['command'] for r in old]
        exact.append([title,f"{max(v['train_stats']['matched_rms'] for v in edit):.1e}",
                      f"{np.mean([v['train_stats']['fit_fraction'] for v in edit])*100:.2f}",
                      diff([v['full'] for v in edit],[r['base'] for r in old]),
                      ' / '.join(str(v['cal_scale']) for v in edit)])
    cold=[load(f'command-pixels-pusht-{seed}') for seed in (117,941,2027)]
    assert all(r['test']==cold[0]['test'] and set(r['train']).isdisjoint(r['test']) for r in cold)
    def scores(mode,measure='rollout'):
        return [v['arms'][mode][measure] for v in cold]
    pixels=[]
    for key,title in [('matched_two','普通两步'),('command','按动作监督'),('state','按状态监督')]:
        rows=scores(key)
        pixels.append([title,' / '.join(f'{rate([r]):.2f}' for r in rows),f'{rate(rows):.2f}',
                       diff(rows,scores('matched_two')),diff(rows,scores('state')),
                       diff(rows,scores(key,'shuffle')),f"{rate(scores(key,'images')):.2f}"])
    doc=r"""# LeWM 的上一动作与中间预测冲突时，下一步应该相信谁？

**实验判断。** 四个任务上，和动作位移重合的预测误差都值得关注。把它交由已知的动作记录来消解，仍缺少方法收益。PushT 从头训练的三个种子中，按动作监督相对普通两步分别降低、降低、提高了五步物理选择正确率。配对平均差为 −0.21 个百分点，95% 起点重抽区间为 [−0.72, +0.27]。原论文规模训练和正式闭环规划成功率尚待验证。当前结果不支持将此方法确立为论文主线。

**方法假设。** 在模型生成的轨迹中，前一动作通过两条路径影响下一步预测。预测器既可以直接读取动作记录，也可以读取这个动作造成的中间状态变化。动作记录是已知输入，中间状态却带有模型自己的误差。如果训练让第二步过于依赖后一条路径，那么当预测误差恰好像一次动作时，第二步会把它当成真正发生的位移。四个任务的动作子空间承载了约 32%–39% 的中间预测误差能量，具体几何对照见附录。

**理论边界。** 固定较早的历史和下一动作，让中间预测为 \(m=f(a)\)，下一步输出为 \(G(a)=H(f(a),a)\)。在可微点，\(G'=H_m f'+H_a\)。仅观察配对曲线时，这两个分量无法分别确定。例如，用任意矩阵 \(K\) 把读取规则改为 \(H_K(m,a)=H(m,a)+K[m-f(a)]\)，配对曲线上所有输出完全相同；若输入中间状态多出误差 \(e\)，输出就多出 \(Ke\)。这个等式解释的是生成轨迹上的歧义。真实中间帧仍可提供额外监督；等式本身也没有说总该相信动作。接触、打滑等情况会让动作意图和实际运动分离。

**一项训练改动。** 从一条原日志取已执行动作 \(a\)、编码后的真实中间帧 \(z\)，以及模型误差 \(e=f(a)-z\)。在标准化动作坐标上用中心差分估计 \(B=\partial f/\partial a\)，用保留 99% 平方奇异值能量的截断伪逆取 \(\delta=B^+e\)，并把动作扰动的均方根限制到 0.5。令 \(a_\pm=a\pm\delta\)，构造 \(m_\pm=z+f(a_\pm)-f(a)\)。用同一个历史和下一动作，计算四个输出 \(Y_{ij}=H(m_i,a_j)\)。在普通一步、两步训练上加一项

\[
L_{\mathrm{cross}}=\tfrac12\left(\|Y_{+-}-\mathrm{sg}(Y_{--})\|^2+\|Y_{-+}-\mathrm{sg}(Y_{++})\|^2\right).
\]

范数按潜变量维度取均值，sg 表示停止梯度。当输入发生冲突，让学生跟随动作匹配的老师。反向对照只交换两个监督目标，让学生跟随中间状态。两个方向的合成样本、参数量、查询数、更新次数相同。合成组合没有真实物理标签，因此决定性检验是独立实测终点上的动作选择。训练不加网络参数，推理沿用原始接口；动作维数为 \(d\) 时，中心差分每样本还需 \(2d\) 次短预测，适合小试验，正式训练的成本仍须测量。

## 部署模型，四任务配对直接训练

每任务 112 条原日志、48 个留出起点、每个起点六个实测动作分支。固定预训练编码器和预测骨干，微调预测头最后一层。所有组用相同 96 次更新、每批 24 条日志、三个种子。四种组合基于原始部署模型固定，配对目标由当前预测头产生。主指标要求同一对候选动作对两个不同物理目标都作出正确且相反的选择。百分点差值在同一批测试起点上配对重抽，区间条件于三个训练种子和本批候选动作。

"""
    doc+=table(['任务','普通两步 (%)','按动作监督 (%)','动作减普通 (pp)','动作减反向对照 (pp)','固定传播误差相对普通降幅 (%)'],warm)
    doc+="""

## PushT 紧凑模型，从原始像素开始训练

64 个训练姿态、每姿态 6 条原始轨迹，另留 32 个测试姿态评估五步动作选择。203,390 个参数全部随机初始化，共享 192 次普通更新，再分组各训练 192 次。三种训练均执行相同的动作探针和四个组合查询，普通两步组将附加损失系数置零。辅助项更新读取分支，真实一、两步损失及 SIGReg 训练整网。各组随训练重新计算动作及中间状态的扰动。错配动作列按同一起点打乱动作与预测的对应；真实图像列直接输入六个实际终点的编码。二者用来判断五步动作预测和目标表示各自的辨别能力。

"""
    doc+=table(['训练','种子 117 / 941 / 2027 (%)','均值 (%)','减普通 (pp)','减按状态监督 (pp)','减错配动作 (pp)','真实图像 (%)'],pixels)
    doc+="\n\n普通组在五步动作预测上与错配动作的差值区间跨零，所以本次短训练对方法效果的裁决能力有限。以上留出起点与各组拟合分离，研究迭代过程中曾多次使用相同评测面板；区间没有校正跨轮选题和反复比较。\n"
    doc+="""

## 为什么精确保持训练输出也不能保证泛化

另用 80 条日志训练普通两步预测头，再让最后一层的权重变化落入配对动作、真实状态、生成状态对应训练特征的零空间，拟合错配样本的目标。下表给出双精度解析权重增量在固定训练特征上的最大配对输出 RMS，错配目标拟合比例，以及单位步长在留出物理起点的正确率变化。32 条另留训练日志按真实预测误差在 0、0.03125、0.125、0.5、1 中选择步长。所有任务和种子选中零。配对特征上的等式允许很大的权重变化，无法约束未见起点；单位步长的结果说明这种解析实现严重过拟合。

"""
    doc+=table(['任务','训练配对 RMS','错配目标拟合 (%)','单位步长减普通 (pp)','三个种子的校准步长'],exact)
    doc+="""

CoCo 已研究动作反事实一致性，具体使用逆动作、零动作和空间镜像。这里检验的是同一个过去动作经过中间预测和动作记录两条路径时，给哪一条路径分配训练监督才能减少误差传播。两种方法提出的约束不同，文献比较不足以确立首创性。[CoCo 原文 §3](https://arxiv.org/html/2608.04653v1)

[四任务直接训练](training-study/protected_response.py) · [PushT 像素训练](training-study/protected_pixels.py) · [配对保持的解析检验](training-study/command_transfer.py)

---

"""
    return doc


def report():
    geometry,physical,intervention,stability=[],[],[],[]
    for task,label in [('tworooms','TwoRoom'),('pusht','PushT'),('reacher','Reacher'),('cube','Cube')]:
        s=load(f'protected-response-{task}')
        o=load(f'protected-oracle-{task}')
        assert s['test']==o['ids'] and set(s['train']).isdisjoint(s['test'])
        assert len(s['seeds'])==3
        geometry.append([label,len(s['test']),f"{np.mean(s['rank']):.1f}",
                         percent(s['projected'],s['error']),percent(s['captured'],s['real_energy']),
                         percent(s['wrong_captured'],s['real_energy'])])
        def rows(mode):
            return [v[mode] for v in s['seeds'].values()]
        pr=rows('protected')
        for mode in ('two','whole','foreign','inside'):
            assert all(v['trials']==s['native']['trials'] for v in rows(mode))
        physical.append([label,sum(s['native']['trials']),*[f'{rate(rows(k)):.2f}' for k in ('two','protected')],
                         *[diff(pr,rows(k)) for k in ('two','whole','foreign','inside')]])
        def metric(mode,k):
            return [r[k] for r in rows(mode)]
        stability.append([label,*[relative(metric('protected',k),metric('two',k))
                                  for k in ('mse','fixed_propagated','response_mse','teacher_response_mse')]])
        obs=o['scores']
        intervention.append([label,*[relative([obs[k]['mse']],[obs['raw']['mse']])
                                    for k in ('normal','tangent','true')],
                             diff([obs['normal']],[obs['raw']]),
                             diff([obs['tangent']],[obs['raw']]),
                             diff([obs['true']],[obs['raw']]),
                             diff([obs['equal_normal']],[obs['equal_tangent']]),
                             f"{np.mean(o['normal_gain'])/np.mean(o['tangent_gain']):.2f}"])
    runs=[load(f'protected-pixels-pusht-{seed}') for seed in (117,941,2027)]
    assert all(r['test']==runs[0]['test'] and set(r['train']).isdisjoint(r['test']) for r in runs)
    def cold(mode,k):
        return [r['arms'][mode][k] for r in runs]
    pixels=[]
    for mode,label in [('two','普通两步'),('whole','整个误差方向'),('protected','动作空间以外'),('foreign','错配动作空间')]:
        row=cold(mode,'rollout')
        pixels.append([label,f'{rate(row):.2f}',diff(row,cold('two','rollout')),
                       diff(row,cold(mode,'shuffle')),f"{rate(cold(mode,'images')):.2f}",
                       f"{np.mean(cold(mode,'rank')):.2f}"])
    doc=r"""# LeWM 是否应当只对部分中间误差保持稳定

**训练命题。** 中间状态混入预测偏差时，单纯让下一步对所有偏差迟钝，可能同时削弱前一动作留下的真实差异。这个机制会作出两个预测：从前一动作估计的局部方向在留出起点应能解释真实动作变化；在同样的扰动长度和训练预算下，避开这些方向应比对整个误差做稳健训练更有利于动作选择。

## 唯一的算法改动

1. 在一条真实视频上，得到真实中间状态 \(z\)、模型预测 \(p\)、上一步动作 \(a\) 和后续动作 \(b\)。
2. 对每个已标准化的上一步控制坐标做 \(\pm0.125\) 的中心差分，估计 \(\partial p/\partial a\)。取解释其 99% 平方奇异值之和的最小子空间，令 \(P\) 为状态空间内的正交投影。动作变化是模型内的数值探针，训练不用额外环境交互。
3. 令 \(e=p-z\)，\(d=\|e\|(I-P)e/\|(I-P)e\|\)，若投影为零则取零。保留真实单步与普通两步训练，再最小化

\[
\left\|\frac{F(z+d,b)-F(z-d,b)}{2}\right\|^2 .
\]

式中略去相同的历史上下文。生成扰动的分支停止梯度，推理继续使用原预测器。对仿射 \(F\) 这个量恰好等于 \(\|J_Fd\|^2\)，对光滑函数在小扰动下为一阶近似。正负配对消除了常数和二阶偶项。正交构造只保证所施加的输入扰动避开选中的方向；共享网络参数仍可改变其动作响应，须在真实分支上实测。

## 动作方向是否有物理依据

训练端每任务 112 条原始六帧日志，每条截三个四帧窗口。测试端 48 个不同起点，每起点执行六种前一动作，再统一执行相同的后续动作。Reacher 使用已有的外观对齐回放。下表后三列依次给出动作空间解释的训练误差能量比例、本图动作空间解释的实测分支位移能量比例，以及把方向换给另一起点后的比例。输入测量的参考位置为每个测试起点的第一条实际命令，位移由其余命令给出。

"""
    doc+=table(['任务','测试起点','训练平均秩','中间预测误差 (%)','真实动作位移 (%)','错配位移 (%)'],geometry)
    doc+=r"""

## 用真实中间值分别校正两部分

对每条测试分支在它自己的原动作处估计动作子空间。只把误差的正交分量或平行分量换成真值，再执行共同的下一动作。这项操作使用了测试中间帧，仅用于定位误差。前三列为终点潜变量 MSE 相对原模型的降幅。另将两分量校正长度缩至两者中较小者再比较，以排除长度差。方向增益比用正负对称小扰动的输出变化量测定，取平均平方增益的比值。动作选择要求两个候选对另外两个真实目标作出相反且都正确的选择。

"""
    doc+=table(['任务','只纠正正交分量 (%)','只纠正平行分量 (%)','全真值 (%)','正交校正对原模型 (pp)','平行校正对原模型 (pp)','全真值对原模型 (pp)','等长正交减平行 (pp)','正交对平行方向增益比'],intervention)
    doc+="""

## 训练后是否改善物理选择

部署模型小试验只开放原预测头的最后一层，普通两步对照保留相同的一步监督。对称损失组分别使用整个误差、动作空间以外的分量、另一起点的动作空间以外的分量，或动作空间以内的分量。每个样本的扰动范数均匹配原误差范数。在冻结的初始模型上计算扰动和对称特征，优化期间保持固定；下一步滚动损失使用正在更新的预测器。每个训练臂配对三个种子、96 次更新、每批 24 条不同日志。表中差值为百分点，按独立测试起点配对重抽 5,000 次，区间只描述给定训练种子和动作集合的波动。

"""
    doc+=table(['任务','合格比较','普通两步 (%)','保护动作方向 (%)','减普通两步 (pp)','减整个误差 (pp)','减错配空间 (pp)','减平行方向 (pp)'],physical)
    doc+="""

下面四列是相对普通两步对照的误差降幅。固定传播误差把完全相同的原模型中间预测输入各训练模型，并与读取真实中间帧的输出相比较。动作响应误差在同一起点内对六个分支去均值，再与真实终点的动作差异比较。最右列直接输入真实中间帧，单独检查下一步预测器对真实动作差异的保真度。

"""
    doc+=table(['任务','终点 MSE (%)','固定传播误差 (%)','动作响应误差 (%)','真中间帧动作响应误差 (%)'],stability)
    doc+=f"""

## PushT 从像素随机初始化

使用原始 PushT 的 64 个训练姿态、每姿态六条日志，共 384 条；独立 32 个测试姿态、每姿态六条五步候选。编码器、动作编码器、潜变量预测器和两个投影头全部随机初始化。为使 CPU 小试验有足够的更新次数，使用 LeWM 同类模块的紧凑配置，图像 64×64、视觉 Transformer 两层、潜变量 48 维、SIGReg 128 个投影，共 {runs[0]['params']:,} 个参数。每个种子共用前 192 次普通训练及优化器状态，再各自训练 192 次。所有处理使用同一批次、相同的查询计算，区别只在施加的训练项。动作子空间随当前模型按批重算。该试验是紧凑模型端到端从头训练；原论文规模和闭环控制未在本轮测试。

对照将同一模型的六个候选预测循环错配给其他动作；“真实图像”直接使用各原始终点图像编码检查该表示对物理目标的分辨能力。所有物理正确率共用相同的合格比较及分母。

"""
    doc+=table(['训练方式','五步正确率 (%)','减普通两步 (pp)','减错配动作 (pp)','真实图像 (%)','终点表示有效秩'],pixels)
    doc+="""

已有 Tangent Prop 用指定方向训练不变性，GNS 通过训练噪声缓解滚动误差。这里的可检验差异是由模型自身的连续动作映射决定哪些预测误差方向应从稳健性监督中排除。实验不能证明首创或顶会录用水平。[Tangent Prop](https://proceedings.nips.cc/paper_files/paper/1991/hash/65658fde58ab3c2b6e5132a39fae7cb9-Abstract.html) · [GNS](https://proceedings.mlr.press/v119/sanchez-gonzalez20a.html)

[部署模型训练与物理方向检验](training-study/protected_response.py) · [中间状态真值干预](training-study/protected_oracle.py) · [原始像素从头训练](training-study/protected_pixels.py)
"""
    return transfer_report()+doc.replace('# LeWM 是否应当只对部分中间误差保持稳定','## 附录：训练动机与方向筛选实验').replace('## 唯一的算法改动','### 方向筛选对照的构造')


if __name__=='__main__':
    p=HERE.parent/'LeWM-区分动作变化与预测扰动.md'
    p.write_text(report(),encoding='utf8')
    print(p)
