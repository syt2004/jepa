"""Start-level paired estimates, conditional on these training seeds and action menus."""
import json
from pathlib import Path

import numpy as np

from single_center_report import diff, rate, table


HERE = Path(__file__).resolve().parent


def relative(a, b):
    aa, bb = (np.asarray(t).mean(0) for t in (a,b))
    draws = np.random.default_rng(14703).multinomial(len(aa), np.full(len(aa),1/len(aa)), 5000)
    ci = np.quantile(100*(1-(draws@aa)/(draws@bb)), [.025,.975])
    return f'{100*(1-aa.sum()/bb.sum()):+.2f} [{ci[0]:+.2f}, {ci[1]:+.2f}]'


def summary():
    decisions, transfer, oracle, supports, sensitivity, writers = [], [], [], [], [], []
    routing = []
    for task,label in [('tworooms','TwoRoom'),('pusht','PushT'),('reacher','Reacher'),('cube','Cube')]:
        def load(stem):
            return json.loads((HERE/f'coordinate-handoff-{stem}{task}.json').read_bytes())
        main, ctl, diag = load(''), load('controls-'), load('oracle-')
        assert main['steps']==ctl['steps']==diag['steps']==96
        assert main['train']==ctl['train']==diag['train'] and main['native']==ctl['native']
        def rows(m,tag):
            if m=='native':
                return [main[m][tag]]*len(main['seeds'])
            data = main if m in ('add','replace') else ctl
            return [v[m][tag] for v in data['seeds'].values()]
        for tag in ('shared','natural','external'):
            if tag not in main['test']:
                continue
            get = lambda m: rows(m, tag)
            decisions.append([label,tag,len(main['test'][tag]),sum(get('add')[0]['trials']),
                              *[f'{rate(get(m)):.2f}' for m in ('native','add','replace')],
                              *[diff(get('replace'),get(m)) for m in ('add','free','fixed')]])
        def metric(m,k):
            return [v[k] for v in rows(m,'observed')]
        transfer.append([label, *[relative(metric('replace','end'), metric(m,'end'))
                                   for m in ('native','add','free','fixed')],
                         relative(metric('replace','middle'),metric('add','middle'))])
        for which in ('fresh','holdout'):
            obs = [s['replace'][which] for s in diag['seeds'].values()]
            def col(k):
                return [v[k] for v in obs]
            if which=='fresh':
                np.testing.assert_allclose(col('learned'),metric('replace','end'),atol=2e-6,rtol=2e-5)
            oracle.append([label,which,len(set(obs[0]['ids'])),
                           f"{100*np.sum(col('span_error'))/np.sum(col('total_error')):.2f}",
                           f"{np.mean(col('span_response'))/np.mean(col('outside_response')):.2f}",
                           relative(col('equal_span'),col('equal_outside')),
                           relative(col('exact_span'),col('native')),relative(col('learned'),col('native'))])
        sets = [set(next(iter(diag['seeds'].values()))['replace'][which]['ids']) for which in ('fresh','holdout')]
        supports.append(f'{label} {len(sets[0] & sets[1])}')
        sv = load('sensitive-')
        assert sv['train']==main['train'] and sv['native']==main['native']
        carry, ridge = load('carry-'),load('ridge-')
        assert carry['native']==ridge['native']==main['native']
        def err(source,mode,analytic):
            result = [s[mode]['test'] if analytic else s[mode] for s in source['seeds'].values()]
            return [r['observed']['end'] for r in result]
        denom = metric('native','end')
        writers.append([label,relative(err(sv,'sensitive',False),denom),
                        relative(err(carry,'add',False),denom),relative(err(ridge,'sensitive',True),denom),
                        relative(err(ridge,'add',True),denom)])
        routed = load('route-')
        assert routed['native']==main['native']
        random_weights = [v['misassigned']['weights'] for v in routed['seeds'].values()]
        np.testing.assert_allclose(np.sort(random_weights,axis=1),
                  np.sort([v['per_axis']['weights'] for v in routed['seeds'].values()],axis=1))
        def arms(k):
            return [v[k]['test']['shared'] for v in routed['seeds'].values()]
        routing.append([label,relative(err(routed,'per_axis',True),denom),
                        relative(err(routed,'per_axis',True),err(routed,'shared',True)),
                        diff(arms('per_axis'),arms('shared')),diff(arms('per_axis'),arms('misassigned')),
                        diff(arms('per_axis'),rows('add','shared'))])
        for which in ('fresh','holdout'):
            obs = [s['diagnosis'][which] for s in sv['seeds'].values()]
            def col(k):
                return [v[k] for v in obs]
            sensitivity.append([label,which,
                        f"{np.mean(col('span_response'))/np.mean(col('outside_response')):.2f}",
                        relative(col('exact_span'),col('native')),relative(col('learned'),col('native')),
                        diff([v['sensitive']['shared'] for v in sv['seeds'].values()],rows('add','shared')) if which=='fresh' else '同上'])
    return (table(['任务','动作组','起点','合格比较','LeWM (%)','普通修正 (%)','重写 (%)','重写减普通 (pp)','重写减自由增益 (pp)','重写减固定随机方向 (pp)'], decisions),
            table(['任务','相对 LeWM','相对普通修正','相对自由增益','相对固定方向','中间帧相对普通修正'],transfer),
            table(['任务','留出集','起点','八维占中间误差 (%)','子空间内外的方向增益比','等长校正的误差降幅，子空间内对外 (%)','真实八维对原模型 (%)','学得八维对原模型 (%)'],oracle),
            '、'.join(supports),
            table(['任务','留出集','子空间内外方向增益比','填入真值的终点 MSE 降幅 (%)','学得替换值的终点 MSE 降幅 (%)','共享动作正确率对普通修正 (pp)'],sensitivity),
            table(['任务','两步训练重写','两步训练保留原值再修正','岭回归重写','岭回归保留原值再修正'],writers),
            table(['任务','下一步 MSE 对原模型降幅 (%)','下一步 MSE 对共用系数降幅 (%)','目标选择对共用系数 (pp)','目标选择对错配系数 (pp)','目标选择对普通两步残差 (pp)'],routing))


def write_report():
    decisions, transfer, oracle, overlap, sensitivity, writers, routing = summary()
    intro = r"""# LeWM 中间状态的坐标重写实验

原观察是，同样大小的中间预测误差沿不同方向传播，后一步受到的影响不同。本实验研究一个训练问题：如果给模型单独重写少数坐标的能力，它能否学到对下一步最有用的修正？判据是重写优于同容量的普通两步残差修正，并改善原距离下的物理目标选择。

**四个任务给出了同一个区分。** 在第一组留出轨迹上，把训练时选出的八个高敏感方向填成真值，下一步误差下降 6.45% 至 25.15%。把同一组坐标交给另训的线性预测函数，下一步误差显著上升。保留原预测值、只学残差后，损失大幅收窄。由此可以检验一条更具体的训练原则：一个方向应该获得多少修正，取决于模型能否预测与真实误差同向的修正量，以及做错时会放大多少。

## 训练规则

设 \(x\) 是最近的已知状态，\(p\) 是 LeWM 提出的中间状态，\(a\) 是从 \(x\) 到中间状态的一段动作。学习八个正交方向 \(Q\) 和一个线性预测函数 \(b(x,a)\)。交给下一步预测器的状态为

\[
R(p)=p+Q\big[b(x,a)-Q^\top(p-x)\big].
\]

在 \(Q\) 张成的空间里，模型使用从 \(x,a\) 单独预测的位移。其余 184 个方向完全继承 \(p\)。对固定 \(x,a\)，有 \(R(R(p))=R(p)\)，且任意所选方向上的扰动 \(Qv\) 都满足 \(R(p+Qv)=R(p)\)。这个性质既能阻断旧误差，也可能擦掉旧预测中有价值的信息。

用同一条四帧日志训练，中间帧和下一帧各计算一次均方误差。普通对照为 \(p+Qb(x,a)\)，输入、参数量、训练批次、损失、优化器均配对。自由增益对照允许每个原预测坐标保留任意比例，初值与重写完全相同，仅多八个标量。随机方向对照把 \(Q\) 固定在相同初始值，只训练预测函数。全部以部署模型提取状态，冻结原编码器和下一步预测器，只介入一次中间状态，最终分数均使用原欧氏距离。

## 主结果

每个任务 112 条训练日志，每条取三个重叠窗口。三个种子分别训练 96 次更新，每批来自 24 条不同日志。秩统一取八，属于事先选定的低成本试验设置。表中为百分比误差下降 \(100(1-\mathrm{MSE}_{重写}/\mathrm{MSE}_{对照})\)，正数表示重写更好。方括号为三种子先配对平均、再按测试起点重抽 5,000 次的 95% 区间。区间只描述给定这些种子、样本和动作的变动。

"""
    why = r"""

## 实测误差为何仍会传到下一步

在留出轨迹上，取原预测和真实中间状态之差。分别取其子空间内外分量，缩放至两者中较小的长度，再用原预测器推进一步。这能衡量等长修正对终点误差的实际影响。两方向原有误差不同，单凭这个比较不能识别放大倍数。因此另对原中间状态沿每个方向加、减同样的小扰动，用输出之差除以输入之差，估计方向增益的平方。表中增益比是两个方向各自的平均平方增益之比；小于一表示下一步对该组八维内的实测误差方向反应更弱。

“真实八维”在测试时填入真实中间状态在所选方向的值，只用来定位原因。“学得八维”在相同位置使用训练所得的预测值。两列都以相同的原模型为基准。

"""
    fixed = r"""

## 直接指定下一步最敏感的方向

对每个任务仅使用训练窗口，计算原下一步预测器对中间状态的雅可比 \(J\)。每个窗口用八个独立的随机符号向量估计 \(J^\top J\)，跨窗口平均后取前八个特征向量。固定这一组方向，重新训练同样的坐标预测函数。这一步额外使用输入梯度。表中真值重写与学得重写共用完全相同的方向和下游模型，因此可分辨选对方向与写对数值。训练阶段没有使用任何测试物理标签。

"""
    choices = """

## 能否改善动作选择

在同一物理起点给定一对候选动作，再取另外两条动作的实际终点作为两个目标。当最好的候选随目标反转，且两次物理距离优势均大于 0.01 时，要求模型把两个目标都选对。shared 使用跨起点共享的候选动作，natural 使用局部候选，external 使用另备动作面板。正确率之差以百分点计。同一起点产生的多个比较在统计中成组重抽。测试度量的是离线目标选择，正式闭环成功率仍待测量。

"""
    end = r"""

## 原创性与证据边界

八个独立系数相对共用一个系数，在四个任务上的目标选择差分别为 −0.04、−0.01、−0.01、−0.04 个百分点，配对区间均包含零。相对普通两步残差，PushT 低 0.95 个百分点，其余三个任务的区间包含零。上述结果支持“写准高敏感方向有价值”，尚未证明单独配置这些方向的写入系数具有训练优势。探索复用了项目此前的任务面板；小试验只训练中间状态修正，没有做整网从头训练。

动力学感知投影和幂等网络均有先例。本实验的特定命题是，能否把 LeWM 中间状态里少数坐标的写入权交给一个独立预测器，从而切断会被下一步放大的误差。两步残差与自由增益对照检验了强制重写的独立价值。以本次四任务结果，当前实现不宜投入全量重训。SADL 的论文给出了跨种子、跨任务的训练稳定性和控制实证，目前没有同等强度的证据支持本方法。 [动力学感知投影](https://arxiv.org/abs/2307.15288) · [幂等生成网络](https://arxiv.org/abs/2311.01462) · [LeWM](https://arxiv.org/abs/2603.19312) · [SADL](https://arxiv.org/abs/2611.21596)

[实验实现](training-study/coordinate_handoff.py) · [按起点配对统计及报告生成](training-study/coordinate_handoff_summary.py)
"""
    estimator = """

为排除八维读出从零开始、96 次更新不足的解释，又用同一组方向做了两个控制。一个保留原坐标，只预测有符号的修正量。另一个在 80 条日志上以奇异值分解求出中间帧线性岭回归的解，在余下 32 条日志上按下一步误差选择正则强度。敏感子空间用全部 112 条训练日志估计，各组测试起点与其分离。表内均为 fresh 组下一步 MSE 相对原模型的降幅（%）。这组结果只约束给定的线性写入器、输入和样本量，不能推出这些方向从历史中不可预测。

"""
    gate = r"""

## 用训练轨迹决定每个方向该写多少

对前述岭回归重写值与原预测之差，记第 \(j\) 个方向上的候选修正为 \(d_j\)。在 32 条校准日志上，沿该方向做正负干预，记录下一步预测器的带符号响应 \(b_j=[F(p+d_j)-F(p-d_j)]/2\)。令 \(B=[b_1,\dots,b_8]\)，\(r=y-F(p)\)。一次有界最小二乘给出全任务共用的八个权重：

\[
w=\arg\min_{0\le w_j\le1}\sum_i\|r_i-B_iw\|^2.
\]

对线性下一步预测器，上式就是终点平方误差。单方向的最优系数为 \(\operatorname{clip}_{[0,1]}(\sum b^\top r/\sum\|b\|^2)\)。即使分母很大，如果修正和真实终点残差没有一致的方向，重写仍应接近零。对 LeWM 的非线性预测器，上式是割线近似；测试时使用完整预测器。部署只需应用 \(p+\sum_j w_jd_j\)，目标距离和预测接口保持一致。八个系数在训练侧估计，测试时不用真实帧、雅可比或正负干预。

最强对照以同一批数据拟合一个共用系数，能够整体减弱修正或退回原模型。另将学得的八个系数循环错配一个位置，保留完全相同的数值与总量。此项属于看到前述结果后追加的探索性比较，各组使用相同测试面板。

"""
    doc = (intro+transfer+why+oracle+'\n\n两组留出日志的起点交集数分别为 '+overlap+
           '。PushT 两组取自同一批起点，不能作为独立起点复现。'+fixed+sensitivity+estimator+writers+gate+routing+choices+decisions+end)
    path = HERE.parent/'LeWM-中间状态坐标重写实验.md'
    path.write_text(doc,encoding='utf8')
    print(doc)


if __name__=='__main__':
    write_report()
