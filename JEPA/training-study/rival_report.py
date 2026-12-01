"""Reproduce the attainable sign ceiling and the factual-rival training experiments."""
import numpy as np
from shared_goal_report import HERE,SEEDS,TASKS,diff,load,rate,table


def pct(row):
    return f"{rate([row]):.2f}" if sum(row['trials']) else '无比较'


def audit():
    ceiling,labels,calibration=[],[],[]
    for task,label in TASKS.items():
        cal=load(f'rival-calibration-{task}.json')
        for j,(stem,data) in enumerate(load(f'rival-interval-audit-{task}.json').items()):
            name=label+('（逐起点动作）' if j==0 else '（固定动作库）')
            split=data['held_goals']
            ceiling.append([name,data['k'],*[pct(data[k]) for k in ('ordinary','mse','shared_best','each_best')],
                            diff([data['each_best']],[data['shared_best']]),diff([split['all']],[split['shared']])])
            rules=data['rival']
            change=rules['change_agreed']
            labels.append([name,pct(rules['agreed']),int(sum(change['trials'])),pct(change),pct(rules['change_abstained']),
                           pct(data['attribution']['both_true']),pct(data['attribution']['covered']),
                           diff([rules['changed_rule']],[rules['native_rule']])])
            rows=cal['panels'][stem]
            assert rows['test']==data['ids'] and set(cal['train']).isdisjoint(data['ids'])
            arms=rows['arms']
            np.testing.assert_array_equal(arms['raw']['changed']['correct'],change['correct'])
            cp=arms['75']
            calibration.append([name,*[pct(arms[k]['coverage']) for k in ('raw','50','75','90')],
                                pct(cp['accept']),pct(cp['changed']),diff([cp['total']],[cp['native']]),
                                diff([arms['true']['total']],[arms['true']['native']])])
    return (table(['环境与候选动作','动作数','原模型 %','按真实后继 MSE 选方向 %','最优共用方向 %','最优逐动作方向 %',
                   '逐动作额外上限 / pp','换未见目标后逐动作比共用 / pp'],ceiling),
            table(['环境','全部接受标签正确 %','会改变原判断的比较数','这些改判正确 %','区间内若改判正确 %',
                   '同批改判用两个真实编码正确 %','同批真实对手代价落在区间内 %','在全部比较上改判的净收益 / pp'],labels),
            table(['环境','原区间覆盖 %','50% 校准后覆盖 %','75% 校准后覆盖 %','90% 校准后覆盖 %','75% 接受率 %',
                   '75% 改判正确 %','75% 净收益 / pp','用两真实终点的净收益 / pp'],calibration))


def head(task):
    base=load(f'time-exchange-{task}.json')
    scores={'ordinary':[base['seeds'][str(s)]['two'] for s in SEEDS]}
    for stem in ('interval','local','calibrated','matched'):
        d=load(f'rival-{stem}-head-{task}.json')
        assert base['test']==d['test'] and base['train']==d['train']
        np.testing.assert_array_equal(base['native']['correct'],d['native']['correct'])
        for k in d['seeds'][str(SEEDS[0])]:
            scores[k]=[d['seeds'][str(s)][k] for s in SEEDS]
    return scores


def pixels(task,sl=slice(16,None)):
    out={}
    for mode in ('ordinary','interval','point','wrong','double','calibrated','foreign_width'):
        out[mode]=[]
        for s in SEEDS:
            if task=='pusht':
                key='ordinary' if mode=='ordinary' else 'rival_'+mode
                filename=f'predictable-motion-spatial-384-{s}-{key}.json'
                baseline=f'predictable-motion-spatial-384-{s}-ordinary.json'
            else:
                baseline=f'shared-goal-pixels-{task}-{s}-ordinary.json'
                filename=baseline if mode=='ordinary' else f'rival-interval-pixels-{task}-{s}-{mode}.json'
            f=load(filename)
            ref=load(baseline)
            assert all(f[k]==ref[k] for k in ('train','test','steps','seed'))
            assert set(f['test']).isdisjoint(f['train'])
            out[mode].append({k:v[sl] for k,v in f['results']['5']['rollout'].items()} if task=='pusht' else f['scores']['rollout'])
    return out


def training_table(data):
    rows=[]
    for name,v in data:
        m=v['calibrated']
        rows.append([name,f"{rate(v['ordinary']):.2f}",f'{rate(m):.2f}',diff(m,v['ordinary']),diff(m,v['foreign_width']),
                     diff(m,v['interval']),diff(v['interval'],v['ordinary']),diff(v['interval'],v['wrong']),
                     diff(v['interval'],v['point']),diff(v['interval'],v['double'])])
    return table(['环境','普通 %','校准区间 %','校准比普通 / pp','校准比错配宽度 / pp','校准比原区间 / pp',
                  '原区间比普通 / pp','原区间比错配排序 / pp','原区间比单点 / pp','原区间比双倍 MSE / pp'],rows)


def build():
    s,l,c=audit()
    heads=[(label,head(t)) for t,label in TASKS.items()]
    scratch=[(label,pixels(t)) for t,label in TASKS.items()]
    scratch.append(('PushT 预留 16 起点',pixels('pusht',slice(0,16))))
    seeds=table(['环境','种子 117 / pp','种子 941 / pp','种子 2027 / pp'],
                [[name,*[f'{rate([m])-rate([b]):+.2f}' for m,b in zip(v['calibrated'],v['ordinary'])]]
                 for name,v in scratch])
    timing=load('rival-timing.json')
    runtimes=table(['训练步骤','CPU 时间中位数 / ms','相对普通两步的配对中位数'],
                   [[name,f'{1000*np.median(timing[k]):.1f}',
                     f"{np.median(np.asarray(timing[k])/timing['ordinary']):.2f}×"]
                    for k,name in [('ordinary','普通两步'),('interval','原区间'),('calibrated','校准区间')]])
    local=table(['环境','同起点目标比普通 / pp','同起点目标比错配排序 / pp','梯度放大后比普通 / pp','放大后比同强度错配 / pp'],
                [[name,diff(v['local_interval'],v['ordinary']),diff(v['local_interval'],v['local_wrong']),
                  diff(v['matched_interval'],v['ordinary']),diff(v['matched_interval'],v['matched_wrong'])] for name,v in heads])
    grad=[]
    for task,name in TASKS.items():
        data=load(f'rival-gradient-{task}.json')['held']
        row=[name]
        for k in ('interval','calibrated'):
            d=data[k]
            active=np.array(d['active'],dtype=bool)
            cos=np.array(d['cosine'])[active]
            row.extend([f'{100*active.mean():.1f}',f"{np.linalg.norm(d['strength'])/np.linalg.norm(d['base']):.3f}",
                        f'{np.median(cos):.2f}' if len(cos) else '无'])
        grad.append(row)
    return """# 中间状态的修正方向能给 LeWM 的动作选择带来多少收益？

**结论。** 对四个部署任务，逐动作最优符号相对共用符号的优势，在换一组未参加选符号的目标后都没有稳定保留。在 Cube 上，借助已执行动作的真实后继确实能纠正部分物理排序，但训练这条排序规则后，紧凑模型相对普通两步训练的三种子收益只有 +0.36 个百分点，起点配对 95% 区间为 [−1.98,+2.70]。Reacher、PushT、TwoRoom 的对应点估计分别为 −0.16、−0.76、−2.27 个百分点。现有结果支持保留关于误差传播的观察，淘汰按这两个候选挑方向和按竞争区间训练作为跨任务主算法。

## 先算一种修正到底有多大空间

历史略长与略短时，LeWM 对中间状态给出不同预测。沿二者差向量，取到真实中间编码距离严格相同的两个候选。对每条后续动作，只能使用这两个候选之一。逐起点枚举所有二元组合（6 个动作共 64 种，9 个动作共 512 种），用实测物理距离挑选最高的双目标动作选择成绩。对照允许每个起点也看完整物理答案，但所有动作共用一个方向。二者之差是这里逐动作选择方向的额外上限；该上限只对这两种候选和指定面板成立。这些候选的中心使用了真实中间编码。

原模型列用普通预测。真实后继 MSE 列为每条动作选择更接近它真实后继编码的那个候选。最优方向两列允许在同一面板上选方向和计分，因此另做按目标划分的检验：在每个起点用部分目标选方向，再在其他目标上计分。四个固定随机划分，每次交换训练目标与测试目标，所有并列最优方案等权平均。两组重复使用相同动作和起点。每个判定均将两条待选动作排除在目标对之外。区间通过对起点而非组合数重采样获得。每环境 48 个起点，两种动作集共用起点。

"""+s+"""

两种后继预测 P₊、P₋ 到目标 g 的平方距离差精确等于 2〈P₊−P₋,(P₊+P₋)/2−g〉。按后继 MSE 选符号，相当于把真实后继作为这里的 g。规划时 g 是用户给定的另一目标，还要把该动作和其他动作的距离比较。因此，知道每条动作的真实后继也不能保证 MSE 选出的方向让双目标决策更准确。目标划分后每折目标较少，出现并列最优，也会降低跨目标选方向的统计功效。

## 一个真实后继能教模型哪条命令更接近目标？

设 a 为已执行动作，y 为其真实后继编码，q 为两步预测，g 是另一条轨迹的目标图像编码。对未执行动作 b，在预测及实际中间状态上各推演一次，两个预测到 g 的距离构成区间 [L,U]。如果 d(y,g)<L，a 应当比这两种 b 的预测都近；如果 d(y,g)>U，a 应当比二者都远。中间情况不给排序监督。距离取欧氏距离除以潜变量维数的平方根。

训练给第一种情况增加 max(0,d(q,g)−L)²，第二种情况增加 max(0,U−d(q,g))²。它们恰等于预测移入相应球体或移到相应球体外部所需的最短距离平方（按维归一化）。每个样本取三个批内竞争动作和七个独立轨迹目标中的最大违反量，和原来的一步、两步、表征项共同训练，新增项权重为 1。竞争预测、目标图像以及标签构造均截断梯度；训练更新正常的两步预测路径。推理不需要竞争标签、真实中间帧或额外网络。

这个标签对给出的两个模型读数有效。它是否代表真实物理优劣，要用未参与构造标签的真实竞争后继和物理状态检查。下表先在第三条动作真实达到的目标上检查：每次只允许看到动作 a 的真实后继。比较按一个目标、两个候选计分，和训练结果的双目标指标分开。“会改变原判断”指标签与原模型对该动作对的排序相反。统计总体准确率可能被双方本来就同意的大量简单比较主导。区间内比较的数值是假设使用区间中点强制打标签时的正确率。末列是只执行被接受改判后的净收益。[方向枚举与单条日志排序](training-study/rival_interval.py)

"""+l+"""

## 用真实训练日志校准竞争代价

两个模型读数可能同时偏离真正的竞争代价。用另外 112 条训练回合，每回合取一个窗口，让模型估计已执行动作到同一个目标的距离区间，并计算真实距离落在区间外多远。给新动作的区间两端各扩张一个校准误差分位数。该分位数采用升序第 ceil((n+1)×名义覆盖率) 项。只有校准分数与新样本可交换时，通常的有限样本边际覆盖论证才适用；日志动作与模拟器备选动作不一定满足这个条件。表中覆盖率均为在实际物理分支上重新测得的比例。最后一列在计算排序时为两个候选都给真实图像编码，物理正确性仍按环境空间评价。[校准检验](training-study/rival_calibration.py) · [分割保形预测的原始分析](https://arxiv.org/abs/1604.04173)

"""+c+"""

## 将排序信号用于实际训练

基于覆盖不足，追加固定 75% 名义覆盖率的训练组。批量为 16，按相邻两个样本为一组，每组取一个独立参考，排除查询和目标所在的组。剩下六个参考中取最大校准误差（按 75% 的有限样本分位数规则，从小到大取第六个）扩张两个界。训练校准使用当前批，和上表 112 个回合的专门覆盖检验预算不同。错配宽度组保持同样的分位数计算和宽度集合，把宽度循环移给其他样本。原区间的排序错配组保留相同竞争距离、交换正负排序标签的归属。单点对照合并两个竞争距离为它们的平均数。双倍 MSE 对照给原两步目标增加相同权重。

**部署权重。** 每环境 112 条训练日志、三个配对种子，各更新末层 48 次。普通两步对照的训练和测试 ID 以及原模型结果逐项核对。另在此预算下用同一起点第三条未执行动作的平均预测编码充当目标，检查去掉跨轨迹目标是否改变结论。[部署权重训练](training-study/time_exchange.py)

"""+training_table(heads)+"""

另有一项强度对照，每批把原区间损失对事实后继预测的梯度范数缩放到和普通两步 MSE 相同，再加回主损失。错配组匹配各自批次的同一标准。此项只在部署权重的末层做了训练。

"""+local+"""

为区分“排序参考能纠正决定”和“训练能得到足够强的梯度”，在部署权重上额外检查 48 条留出原日志、每条三个窗口。先固定其余张量，直接求排序项和普通两步 MSE 对同一后继预测的梯度。强度是所有样本梯度平方和开根号后相对于普通 MSE 的比值，余弦只在非零样本上统计。由于批内目标取自其他起点，这项测量对应实际训练采样，与同起点模拟器目标不同。[训练信号检查](training-study/rival_gradient.py)

"""+table(['环境','原区间非零 %','原区间梯度强度','原区间余弦中位数','校准后非零 %','校准后梯度强度','校准后余弦中位数'],grad)+"""

**原始像素从头训练。** Reacher、Cube、TwoRoom 的紧凑编码器与动力学在每个原始数据集的 384 条训练回合上从头训练 256 步，48 个分离的物理测试起点。Cube 分支再执行一条公共指令。PushT 在 64 个原始训练姿态各用六条轨迹，训练 384 步，五步评测，32 个主要起点和 16 个预留起点分别报告。各组沿用同一种子和批次。表中为三个种子的平均成绩；区间按起点配对，条件于种子及候选动作，未对多次探索校正。PushT 主面板接近指标地板。更新数相同，训练算力不同，错配排序与错配宽度分别匹配相应方法的额外计算。[三任务训练](training-study/shared_goal_pixels.py) · [PushT 训练](training-study/predictable_motion.py)

"""+training_table(scratch)+"""

下表为校准区间训练与普通两步训练的逐种子物理正确率差。CPU 计时使用相同的 16 条四帧合成图像，64 像素，六个交错顺序的重复，每次去掉一个预热步骤。计时包含反向传播与优化器更新，不含数据读取和评测。[计时代码](training-study/shared_goal_timing.py)

"""+seeds+'\n\n'+runtimes+"""

该设计依照创新模式中的“把任务关系写进模型”，只让一条真实后继能区分的相对关系进入训练。规划代价排序以及利用模型分歧已有研究。本轮具体检验的是以两种中间状态给未执行动作划出一个距离区间，再用真实轨迹校准、监督已执行动作的排序。本轮没有运行原尺寸全量重训或官方闭环规划。[Monotone Cost Ranking](https://arxiv.org/abs/2608.09073) · [MOPO](https://arxiv.org/abs/2005.13239)
"""


if __name__=='__main__':
    (HERE.parent/'LeWM-修正方向的规划上限与单条日志排序实验.md').write_text(build(),encoding='utf8')
