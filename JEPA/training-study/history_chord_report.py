"""Summarize the awarded correction, within-pose action intervention and learning trials."""
import numpy as np
from coordinate_handoff_summary import relative
from exchange_report import HERE,SEEDS,TASKS,diff,load,pixels,rate,table


def ratio(a,b):
    return f'{100*np.sum(a)/np.sum(b):.1f}'


def mechanism():
    rows=[]
    for task,name in TASKS.items():
        d=load(f'history-action-flip-{task}.json')
        for panel,v in d.items():
            q=v['physical']
            rows.append([name,panel,len(v['ids']),v['options'],f"{100*np.mean(v['mixed']):.1f}",
                         f"{100*np.mean(v['metrics']['logged']['flip']):.1f}",
                         f"{sum(v['material_flips'])}/{sum(v['material_pairs'])}",
                         f"{50*sum(v['separate_value'])/sum(v['candidate_energy']):.2f}",
                         relative([v['shared_value']],[v['separate_value']]),
                         diff([q['each_oracle']],[q['common_oracle']]),diff([q['each_oracle']],[q['native']])])
    return table(['任务','面板','起点','动作','起点内有反转 %','日志与其他指令异号 %',
                  '有分量的反转数/可比数','逐指令理想收益占随机符号误差 %','同一修正损失的理想收益 %',
                  '逐指令真值选择比共同真值选择 / pp','逐指令真值选择比原预测 / pp'],rows)


def transport():
    rows=[]
    for task,name in TASKS.items():
        d=load(f'history-action-flip-{task}.json')
        for tag in ('branches','shared'):
            r=d[tag]['common']
            rows.append([name,tag,*[ratio(r[k],r['ideal']) for k in ('same','transport','unanimous')],
                         f"{100*np.mean(r['uses']):.1f}"])
    return table(['任务','面板','沿用日志方向 %','借用日志残差 %','一致才写入 %','一致规则出手率 %'],rows)


def predictability():
    rows=[]
    for task,name in TASKS.items():
        v=load(f'history-choice-{task}.json')
        for panel in ('natural','physical'):
            def measure(k):
                a=[s[k][panel] for s in v['seeds'].values()]
                return ratio([w['gain'] for w in a],[w['ideal'] for w in a])
            rows.append([name,panel,len(v['test'][panel]),*[measure(k) for k in ('constant','history','plan','observed')]])
    return table(['任务','留出集','起点','固定方向 %','历史 %','含后续动作 %','另给真实中间误差 %'],rows)


def fixed():
    rows=[]
    for task,name in TASKS.items():
        r=load(f'history-chord-{task}.json')
        arms=lambda m:[s[m] for s in r['seeds'].values()]
        end=lambda m:[s['end'] for s in arms(m)]
        rows.append([name,relative([r['oracle_secant']['end']],[r['oracle_foot']['end']]),
                     relative(end('future'),end('middle')),diff(arms('future'),arms('two'))])
    return table(['任务','已见未来时的后继误差降幅 %','学得修正比只学真帧的降幅 %','物理正确率比优化普通两步 / pp'],rows)


def heads():
    rows=[]
    for task,name in TASKS.items():
        r=load(f'history-chord-head-{task}.json')
        old=load(f'time-exchange-{task}.json')
        assert r['train']==old['train'] and r['test']==old['test']
        for seed in SEEDS:
            np.testing.assert_allclose(r['seeds'][str(seed)]['two']['correct'],old['seeds'][str(seed)]['two']['correct'])
        get=lambda mode:[s[mode] for s in r['seeds'].values()]
        base=get('two')
        common=get('history_common')
        rows.append([name,f'{rate(base):.2f}',diff(get('history_future'),base),diff(common,base),
                     diff(common,get('history_foot')),diff(common,get('history_foreign')),
                     diff(get('history_consensus'),base),
                     relative([v['mse'] for v in common],[v['mse'] for v in base])])
    return table(['任务','普通两步 %','单日志裁决比普通 / pp','跨动作平均比普通 / pp','比只学中间帧 / pp',
                  '比借错残差 / pp','一致才写比普通 / pp','跨动作平均相对普通的后继编码 MSE 降幅 %'],rows)


def report():
    modes={'ordinary':'普通两步','history_future':'用这一条真实后继裁决','history_foot':'只学离真帧最近的位置',
           'history_wrong':'打乱裁决幅度','history_reverse':'翻转裁决符号',
           'history_common':'用三种其他动作的平均响应','history_consensus':'三种动作同意才写入','history_foreign':'平均响应配另一条残差'}
    text="""# LeWM 的中间预测能否由一条真实后继裁决？

**结论。** 四个任务各取 48 个起点，保持中间预测和两种等误差修正不变。只改变接下来的指令，Reacher、PushT、Cube、TwoRoom 分别有 26、36、44、40 个起点出现优选方向翻转。Cube 最常翻转，但逐动作知道正确符号相对随机符号的理想后继编码误差降幅仅 1.48%。四个部署模型上，把单条后继的裁决教回共享预测均未稳定超过普通两步训练。PushT 从像素随机初始化，主面板五步双目标正确率从普通训练的 6.81% 降到 3.55%，差值 −3.26 个百分点，起点配对 95% 区间为 [−6.06, −0.76]。三个替代指令的平均响应或一致投票也未恢复优势。因此这轮保留的结论是单条后继监督的适用范围，淘汰这套修正作为主训练算法。

## 训练假设

预测同一个中间状态两次。长历史预测为 p，仅看最后一帧和对应动作的预测为 q。两者都看不到真实中间帧 m。令 d = q − p。在直线 p + αd 上，离 m 最近的位置为 b = p + d〈m − p, d〉/‖d‖²。没有分歧时无需修正。这个方向同时包含删去早期观察、动作历史以及改变位置编码的影响。

现在有两种中间状态 b + d 与 b − d。两者到 m 的平方距离严格相等。保持历史、下一指令不变，读取两者所得预测记为 v + s、v − s。对于真实后继编码 y，选择正号相对负号的损失优势精确等于 **g = 4〈s, y − v〉**。这个恒等式也适用于非线性读出器。已知真后继时可以直接算 g。还须检验当时可见的信息包含多少有关其符号的线索。

若局部读出沿此直线为仿射，加总当前帧和下一帧的平方误差后，最优修正为 b + δd，其中 δ = clip(〈s,y − v〉 / (‖d‖² + ‖s‖²), −1, 1)。一般读出器上这是割线近似。只比较 b ± d 时才保证当前误差相等，b 与 b + δd 的当前误差存在 δ²‖d‖² 的差异。训练时把候选点停止梯度后教回普通预测器，部署沿用原生推演。普通一步、两步和紧凑模型的防坍缩损失保留。

## 同一物理起点只改变下一条指令

每个起点的 p、q、m、b 和 d 全部固定。原模拟器从同一个中间物理状态执行不同的五步动作块。branches 为一条记录指令加五条其他日志指令，shared 为一条记录指令加八条固定候选。depth4 改变共同前缀长度。Reacher 采用原项目已校正的渲染，external 另换起点。其他面板可能共用起点，不按独立复现计数。

若各指令未来损失优势为 gₐ，同一中间状态对所有指令只能选一个符号，其最大收益正比于 |Σgₐ|。知道每个未来并逐指令选择的最大收益正比于 Σ|gₐ|。两者差距衡量改符号有没有实际分量。表中两类理想收益均只算日志指令以外的候选。最后两列用模拟器的物理终态判定两个外部目标下是否同时选对动作，日志候选已同时从目标和计划中排除。这些真值裁决仅供诊断。

“有分量”要求两个动作各自的正负损失差都超过该动作正负两种误差均值的 1%，该阈值用于事后敏感性检验。理想收益占随机符号误差一列给出绝对量级，分母为随机在两个候选中选一个时的后继编码平方误差。

"""+mechanism()+"""

## 一条普通动作日志能提供什么训练信号

单条日志有明确的信息边界。固定已记录指令 i 的所有观测以及未执行指令 j 的模型预测 vⱼ ± sⱼ。若 sⱼ 非零，两个环境可以在已记录轨迹上完全一致，却令 j 的真实终点分别为 vⱼ + c sⱼ 和 vⱼ − c sⱼ，c 为正数。两者给出相反的最优符号。这一反例针对没有跨动作结构假设的一般编码动力学，它不能证明某个具体模拟器中无法从其他轨迹学到这种结构。

仅透露日志后继 yᵢ，用其残差 rᵢ = yᵢ − vᵢ 估计其他指令的符号。对候选 j，估计量为 4〈sⱼ,rᵢ〉，误差精确为 4〈sⱼ,rᵢ − rⱼ〉。预测各指令的模型响应不需要得知它们的真实终点。训练试了平均响应和只在三个候选符号一致时写入两项。这里用其余真实分支检验该规则，100% 表示取得同一起点上最优共同符号的全部收益，负值表示选向了损失更大的那边；缩小出手率本身不会带来收益。

"""+transport()+"""

## 从普通轨迹学到的方向能否迁移

每任务 112 条原日志，三个划分各取 80 条拟合、32 条校准。先测试固定符号和核岭回归。输入逐步增加预测时的历史与先前动作、下一条计划指令、或仅供诊断的真实中间帧误差。带宽和岭系数只用校准集选择。natural 使用独立留出日志的两个三帧历史窗口。physical 先改变上一动作，再使用相同的下一指令。两种面板可能共用初始物理起点，其比较不能单独归因给某个动作。表中百分数为相对随机选符号获得的收益占逐样本理想收益的比例。

"""+predictability()+"""

另拟合六个几何特征的线性系数，控制实际修正量。中间帧监督、加入真实未来、错配未来和直接优化普通非线性两步损失各自按同一个校准标准选择缩放，零修正也允许。下表在同一留出物理分支上比较，第一列使用测试真值，其余列只用已学模型。

"""+fixed()+"""

## 方法训练结果

部署模型每任务 112 条普通训练日志，三个种子，各 48 次输出头更新。起点与 48 个物理测试起点分离。直接比较时使用相同初始化、批次和更新数。额外模拟读出增加训练计算量。正数表示表头所列方法更优。

"""+heads()+"""

PushT 另用原始像素和动作训练整个紧凑空间模型。64 个训练起点，每起点六条日志，三个配对种子各 384 次更新。预先固定的 32 个主测试起点和另 16 个留出起点分别列出，历史研究已使用过这些面板。两步和五步指标指分别自回归两次和五次。区间按起点配对重采样 5,000 次，条件于使用的种子，不包含多次探索带来的不确定性。

"""+pixels('spatial',modes,slice(16,None))+"""

另 16 个起点的复核如下。

"""+pixels('spatial',modes,slice(0,16))+"""

## 证据范围

时间序列中特权观测帮助预测已有理论工作。价值等价原则已讨论模型所需精度如何取决于后续策略与价值函数。本实验检验的是一个更具体的问题：未来观测能否为两种当前同误差的历史预测裁决，以及这个符号能否跨后续动作使用。原 LeWM 在真实像素上端到端学习。这里的紧凑重训、已部署头部微调均未运行原模型全量重训、闭环规划或同预算 SADL。[时间序列特权信息](https://proceedings.mlr.press/v151/k-a-karlsson22a.html) · [价值等价原则](https://papers.nips.cc/paper/2020/hash/3bb585ea00014b0e3ebe4c6dd165a358-Abstract.html) · [LeWM](https://arxiv.org/abs/2603.19312)

实验代码见 [同误差目标](training-study/history_chord.py)、[可预测性](training-study/history_choice.py)、[同起点动作干预](training-study/history_action_flip.py)、[头部训练](training-study/time_exchange.py) 和 [从像素训练](training-study/predictable_motion.py)。原始数据集和官方入口未改动。
"""
    (HERE.parent/'LeWM-一条后继能否裁决中间预测.md').write_text(text,encoding='utf8')


if __name__=='__main__':
    report()
