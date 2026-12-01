"""Rebuild tests of backward credit constrained by achieved-goal cost differences."""
import numpy as np
from coordinate_handoff_summary import relative
from exchange_report import HERE,SEEDS,TASKS,diff,load,pixels,rate,table


def interventions():
    rows=[]
    for t,name in TASKS.items():
        for tag,r in load(f'shared-goal-intervention-{t}.json').items():
            get=lambda v,k:[a[v][k] for a in r['rotations'].values()]
            benefit=lambda v,w,k:relative(get(v,k),get(w,k))
            rows.append([name,tag,benefit('equal','ordinary','fit_gap'),benefit('equal','ordinary','held_gap'),
                         benefit('equal','ordinary','held_mse'),benefit('cone','ordinary','held_reference_error'),
                         benefit('cone','ordinary','held_mse'),diff(get('cone','physical'),get('ordinary','physical'))])
    return table(['环境','动作集','入选动作的代价差漂移降幅 %','留出动作的代价差漂移降幅 %',
                  '保持代价差时留出动作的后继误差降幅 %','按真帧限制方向时留出代价差对真帧的误差降幅 %',
                  '按真帧限制方向时留出后继误差降幅 %','按真帧限制方向比普通方向的物理正确率 / pp'],rows)


def get_heads(t):
    r=load(f'shared-goal-head-{t}.json')
    two=load(f'time-exchange-{t}.json')
    witness=load(f'shared-goal-cone-head-{t}.json')
    assert r['test']==two['test']==witness['test'] and r['train']==two['train']==witness['train']
    for s in SEEDS:
        np.testing.assert_allclose(r['seeds'][str(s)]['two']['correct'],two['seeds'][str(s)]['two']['correct'])
    def get(mode):
        src=witness if mode.startswith('cone') else r
        key='two' if mode=='ordinary' else 'route_'+mode
        return [src['seeds'][str(s)][key] for s in SEEDS]
    return get


def regular(t):
    def get(mode,key='rollout'):
        return [load(f'shared-goal-pixels-{t}-{s}-{mode}.json')['scores'][key] for s in SEEDS]
    return get


def pusht(mode,key='rollout',portion=slice(16,None)):
    arm=mode if mode=='ordinary' or mode.startswith('post_') else 'route_'+mode
    rows=[load(f'predictable-motion-spatial-384-{s}-{arm}.json')['results']['5'][key] for s in SEEDS]
    return [{k:v[portion] for k,v in row.items()} for row in rows]


def compare(label,get):
    w=get('cone')
    return [label,f"{rate(get('ordinary')):.2f}",f'{rate(w):.2f}',*[diff(w,get(k)) for k in
            ('ordinary','stop','cone_scale','cone_reverse','equal')]]


def comparison(rows):
    return table(['环境','普通两步 %','按真帧限制梯度 %','比普通 / pp','比截断 / pp','比等长度 / pp',
                  '比反转真帧方向 / pp','比固定代价差 / pp'],rows)


def realized_results():
    rows=[]
    audit=[]
    for task,label in TASKS.items():
        r=load(f'shared-goal-post-head-{task}.json')
        base=get_heads(task)('ordinary')
        get=lambda key:[s[key] for s in r['seeds'].values()]
        post=get('post_cone')
        constraints=np.asarray([s['projection'] for s in post])
        rows.append([label,*[diff(post,c) for c in (base,get('post_scale'),get('post_reverse'))],
                     f"{np.median(constraints[:,:,3]):.3f}"])
        packs=load(f'shared-goal-realized-audit-{task}.json')
        def count(mode,k):
            a=np.concatenate([v[mode][k] for v in packs.values()])
            return f'{100*np.mean(a)/3:.1f}'
        audit.append([label,*[count(mode,'positive') for mode in ('ordinary','cone','post')],
                      count('post','finite'),count('ordinary','finite')])
    check=table(['环境','相对普通 / pp','相对等长度 / pp','相对反转参照 / pp','参数步长保留比例中位数'],rows)
    slopes=table(['任务','普通更新违反局部约束 %','按梯度限制后仍违反 %','直接修正参数步后仍违反 %',
                  '修正步后真实非线性误差仍增大 %','普通步后非线性误差增大 %'],audit)
    pixrows=[]
    for task,name in TASKS.items():
        get=pusht if task=='pusht' else regular(task)
        method=get('post_cone')
        pixrows.append([name,f"{rate(get('ordinary')):.2f}",f'{rate(method):.2f}',
                        *[diff(method,get(k)) for k in ('ordinary','post_reverse','post_null','cone','stop')]])
    pix=table(['环境','普通两步 %','修正实际参数步 %','比普通 / pp','比反转参照 / pp','比同长错位写入 / pp',
               '比只限制梯度 / pp','比截断 / pp'],pixrows)
    return slopes+'\n\n'+check+'\n\n四个环境均用整网随机初始化重复验证。错位对照把同样大小的读出修正按输出坐标循环移动，其余训练设置与上文相同。\n\n'+pix


def transfer():
    rows=[]
    for task,name in TASKS.items():
        data=load(f'shared-goal-transfer-{task}.json')
        def reduction(mode,metric):
            vals=lambda arm:[r[arm][metric] for r in data['rows'].values()]
            return relative(vals(mode),vals('ordinary'))
        rows.append([name,reduction('equal','known'),reduction('equal','unseen'),
                     reduction('cone','known_error'),reduction('cone','unseen_error')])
    return table(['任务','等式约束对已见目标的漂移降幅 %','等式约束对新目标的漂移降幅 %',
                  '真帧方向使已见目标代价差更接近真帧的幅度 %','真帧方向对新目标的同一指标 %'],rows)


def calibration():
    rows=[]
    for task in ('reacher','cube','tworooms'):
        data=[load(f'shared-state-calibration-{task}-{s}.json') for s in SEEDS]
        base=[f['scores'] for f in data]
        for old,new in zip(regular(task)('ordinary'),base):
            np.testing.assert_allclose(old['correct'],new['rollout']['correct'],atol=1e-8)
        get=lambda m,role,k:[f['calibration'][m][role][k] for f in data]
        orig=[r['rollout'] for r in base]
        wr=get('target','writer','rollout')
        rows.append([TASKS[task],relative(get('target','writer','middle_mse'),[r['middle_mse'] for r in base]),
                     diff(wr,orig),diff(get('target','reader','rollout'),orig),
                     diff(get('target','shared','rollout'),orig),diff(wr,get('foreign','writer','rollout')),
                     diff(wr,get('bias','writer','rollout'))])
    return table(['环境','留出中间编码 MSE 降幅 %','只改写入 / pp','只改读取 / pp','写入与读取都改 / pp',
                  '只改写入比错配标签 / pp','只改写入比共同偏置 / pp'],rows)


def role_controls():
    rows=[]
    matched=[]
    for task in ('reacher','cube','tworooms'):
        allrows=[load(f'shared-state-roles-{task}-{s}.json')['roles'] for s in SEEDS]
        for length in (2,3):
            panels=[r[str(length)] for r in allrows]
            base=[r['native']['rollout'] for r in panels]
            prefix='matched_' if length==2 else ''
            observed=lambda k:[r['past_only']['target'][prefix+k]['rollout'] for r in allrows]
            matched.append([TASKS[task],length,*[diff(observed(role),base) for role in ('writer','reader','shared')]])
            shared=lambda k:[r[k]['shared']['rollout'] for r in panels]
            rows.append([TASKS[task],length,*[diff(shared(k),base) for k in ('writer','joint','guard','joint_guard')],
                         diff(shared('guard'),shared('wrong_guard')),diff(shared('joint_guard'),shared('joint'))])
    return table(['环境','读取历史长度','只改写入 / pp','只改读取 / pp','写入与读取都改 / pp'],matched)+'\n\n'+table(
        ['环境','读取历史长度','仅拟合写入目标','同时拟合两种目标','保护下游动作差','联合拟合并保护动作差',
         '保护动作差比错配方向','联合保护比联合拟合'],rows)


def position_controls():
    rows=[]
    for family in ('紧凑模型','部署权重'):
        for task,label in TASKS.items():
            if family=='部署权重':
                record=load(f'shared-state-native-slot-{task}.json')
                assert set(record['train']).isdisjoint(record['test'])
                panels=[record['seeds'][str(s)] for s in SEEDS]
                def get(slot,mode):
                    return [p[slot][mode] for p in panels]
            else:
                if task=='pusht':
                    continue
                records=[load(f'shared-state-slot-{task}-{s}.json') for s in SEEDS]
                for r in records:
                    assert r['test']==records[0]['test'] and set(r['train']).isdisjoint(r['test'])
                def get(slot,mode):
                    return [r['calibration']['target']['slots'][slot][mode]['rollout'] for r in records]
            def impact(slot):
                return diff(get(slot,'shared'),get(slot,'native'))
            a,b,c,d=[get(i,k) for i,k in [('12','shared'),('12','native'),('01','shared'),('01','native')]]
            interaction=[{'correct':np.subtract(av['correct'],bv['correct'])+dv['correct'],'trials':av['trials']}
                         for av,bv,dv in zip(a,b,d,strict=True)]
            rows.append([family,label,*[f"{rate(get(i,'native')):.2f}" for i in ('01','12')],
                         *[impact(i) for i in ('01','12','012','201')],diff(interaction,c)])
    return table(['模型','环境','01 原始 %','12 原始 %','01 校正 / pp','12 校正 / pp','012 校正 / pp',
                  '201 校正 / pp','12 与 01 的校正效应差 / pp'],rows)


def training_positions():
    rows=[]
    calibration_rows=[]
    for task in ('reacher','cube','tworooms'):
        def arm(mode):
            return [load(f'shared-state-position-{task}-{s}-{mode}.json') for s in SEEDS]
        base=regular(task)('ordinary')
        shift,zero,effect,wrong=[arm(k) for k in ('shift','no_position','effect','shuffled_effect')]
        for i,s in enumerate(SEEDS):
            ref=load(f'shared-goal-pixels-{task}-{s}-ordinary.json')
            assert all(g[i]['train']==ref['train'] and g[i]['test']==ref['test'] and g[i]['steps']==ref['steps']
                       for g in (shift,zero,effect,wrong))
        raw=lambda g:[r['scores']['rollout'] for r in g]
        fit=lambda g:[r['calibration']['target']['shared']['rollout'] for r in g]
        calibration_rows.append([TASKS[task],diff(fit(shift),raw(shift)),diff(fit(zero),raw(zero)),
                                 diff(fit(effect),raw(effect)),diff(fit(zero),base)])
        rows.append([TASKS[task],f"{rate(base):.2f}",*[f"{rate(raw(g)):.2f}" for g in (shift,zero,effect)],
                     diff(raw(effect),base),diff(raw(effect),raw(shift)),diff(raw(effect),raw(wrong)),diff(raw(effect),raw(zero)),
                     diff(fit(effect),raw(effect))])
    return table(['环境','普通 %','随机移动编号 %','移除位置 %','替换效应一致 %','比普通 / pp','比随机编号 / pp',
                  '比错配效应 / pp','比移除位置 / pp','本法再共享校正的变化 / pp'],rows)+'\n\n'+table(
                      ['同一校正用于两次调用','随机编号组校正的增量 / pp','去掉位置组校正的增量 / pp',
                       '替换效应组校正的增量 / pp','去掉位置加校正相对普通训练 / pp'],calibration_rows)


def native_effects():
    rows=[]
    for task,label in TASKS.items():
        run=load(f'shared-state-position-head-{task}.json')
        ref=load(f'time-exchange-{task}.json')
        assert ref['train']==run['train'] and ref['test']==run['test']
        np.testing.assert_array_equal(ref['native']['correct'],run['native']['correct'])
        arm=lambda g:[v[g] for v in run['seeds'].values()]
        base=[v['two'] for v in ref['seeds'].values()]
        method=arm('effect')
        rows.append([label,f'{rate(base):.2f}',f'{rate(method):.2f}',diff(method,base),
                     diff(method,arm('shift')),diff(method,arm('shuffled_effect'))])
    return table(['环境','普通两步 %','替换效应一致 %','比普通 / pp','比随机编号 / pp','比同算力错配效应 / pp'],rows)


def report():
    warm=[]
    scratch=[]
    controls=[]
    gate=[]
    for t,label in TASKS.items():
        get=get_heads(t)
        warm.append(compare(label,get))
        get=pusht if t=='pusht' else regular(t)
        scratch.append(compare(label,get))
        controls.append([label,*[diff(get(k),get('ordinary')) for k in
                                 ('stop','equal','scale','foreign','cone_scale','cone_reverse')]])
        base=get('ordinary')
        gate.append([label,f"{rate(base):.2f}",diff(base,get('ordinary','shuffle')),
                     '未采集' if t=='pusht' else diff(get('ordinary','observed'),base),
                     f"{rate(get('ordinary','images')):.2f}"])
    text="""# 一条真实后继能给共享中间状态回传什么梯度？

## 方法

一条日志里的实测未来 y 同时扮演两个角色：它是已执行动作 a 的真实结果，也可以作为目标图像，给任意候选动作 b 的模型预测打分。第二种用途只需模型计算距离，无须假设 b 也应当达到 y。

这次采用 iclr-research-patterns 中“把任务关系写进模型”的模式：把真帧所揭示的动作代价关系写成允许的训练方向，再保持网络、数据和预算条件不变，反转关系来检验它的贡献。普通多步潜空间预测已有成熟基线；比较的具体问题是这种参照是否给 LeWM 带来额外的物理动作选择收益。[PlaNet](https://proceedings.mlr.press/v97/hafner19a.html) · [LeWorldModel](https://arxiv.org/abs/2603.19312)

对中间预测 p，定义 Cᵦ(p) = ‖Fᵦ(p) − y‖²，候选相对实际动作的代价差 Dᵦ = Cᵦ − Cₐ，真实中间帧的编码为 m。直接两步监督给中间状态的梯度为 g = ∇Cₐ(p)。我们保留真实残差对下一步读取器的全部梯度，只改变传回上一步的向量。对三条批内其他动作分别计算 nᵦ = ∇Dᵦ(p) 以及 sᵦ = sign[Dᵦ(p) − Dᵦ(m)]。

**训练规则**取距离 g 最近且满足所有 sᵦ〈nᵦ,u〉≥0 的向量 u。sᵦ 为零时用等式约束。用 −u 更新中间状态，候选相对代价与真帧参照之间的平方误差对无穷小步长的一阶变化是 −2[Dᵦ(p) − Dᵦ(m)]〈nᵦ,u〉，对每个入选候选都不为正。三条候选最多有八种约束取等的组合，可以直接求最近点。原梯度已可行时原样保留。没有增加可训练参数，推理计算和官方入口照旧。

可行集合是过原点的闭凸锥，因此还满足〈g,u〉=‖u‖²：只要留下非零方向，沿 −u 对事实后继代价仍是一阶下降。该性质只针对当前样本的中间状态、当前模型算出的代价差和局部方向。真帧给出的候选相对代价也来自模型。优化共享参数、AdamW 更新、较大步长与未入选动作均超出数学保证。

## 对照与机制

严格对照要求所有〈nᵦ,u〉=0，把 g 正交投影到这些行向量的零空间。此时所有入选候选相对已执行动作的代价差在一阶不变。另做普通两步、只截断这条梯度、把普通梯度缩到投影后的相同长度、换其他起点的约束、反转真帧参照方向等对照。完全截断保留下一步读取器、真实目标和原有一步项的梯度。投影思路可追溯到已有梯度约束工作。本实验单独检验由实际到达的目标和真实中间帧定义约束有无增益。[Orthogonal Gradient Descent](https://proceedings.mlr.press/v108/farajtabar20a.html)

每任务 48 个物理起点，保持历史、待修正的中间状态、已实现目标和步长相同。三个其他候选用于构造约束，循环留出其余动作。测试时把修正写入中间状态并重新运行完整非线性预测器。各方向步长相同，取真实中间误差长度的 10% 再乘严格投影保留的梯度长度比例。步长用到了真实帧，这项干预只作诊断。varied 和 shared 分别使用每起点单独抽取的候选与跨起点固定的动作库。两者共用起点。物理目标判断排除唯一泄露了终点的动作。正数表示相对普通方向改善。

"""+interventions()+"""

## 在已部署模型上训练

每个任务三种训练种子，每组使用相同的 112 条原日志、小批次和 48 次输出头更新。四个任务都用物理动作选择计分：一对计划面对两个会改变正确选择的外部目标，两次均选对记一次成功。每次比较都按真实起点配对。不同环境的绝对难度不同。

"""+comparison(warm)+"""

## 从随机初始化训练视觉编码器和动力学

所有组使用相同的紧凑空间编码器、48 维状态、残差动力学和普通一次、两次预测损失。Reacher、TwoRoom、Cube 每个环境从原始压缩档案读取 384 条训练回合，各抽取一个 26 帧片段。使用其中每隔五帧的图像及真实动作，每种子训练 256 次。48 个物理测试起点与训练回合分离。先用头两个真帧预测第三帧，再从预测帧推演不同候选。Cube 额外执行相同的后续指令。没有把未执行动作的物理后继用于训练。PushT 沿用 64 个训练起点、每起点六条原日志、384 次更新、32 个主测试起点的五步开环协议。

先核实这些小模型能否利用动作。打乱对照在同一起点循环移动候选预测，保持预测集合原样。“换真帧”只把分支前的最后一个预测替换为真实图像编码。“直接比较真实终点图像”测试表征对物理判断的保真度，其分数不构成严格理论上限。

"""+table(['普通两步基线','双目标正确率 %','比打乱候选 / pp','换真帧的变化 / pp','直接比较真实终点图像 %'],gate)+"""

核心比较如下。三个配对种子先汇总，再按起点重采样 5,000 次。区间条件于这些种子和候选动作，未对重复探索作校正。各组更新数相同，额外的前向和反向传播使训练计算量不同。

"""+comparison(scratch)+"""

其他对照相对普通两步训练的绝对百分点差如下。

"""+table(['环境','截断','固定代价差','固定代价差的等长度对照','其他起点的等式约束','真帧规则的等长度对照','反转真帧参照'],controls)+"""

PushT 另 16 个留出起点单独报告，避免与 32 个主要起点合并。

"""+comparison([compare('PushT 另 16 起点',lambda m:pusht(m,portion=slice(0,16)))])+"""

本轮没有运行原尺寸 LeWM 的全量从头训练、官方闭环规划或同预算 SADL。报告所用的原始物理测试面板曾用于项目的其他探索。代码见 [反向规则](training-study/shared_goal_gradient.py)、[同长干预](training-study/shared_goal_intervention.py)、[四任务预测头训练](training-study/time_exchange.py)、[三个环境像素重训](training-study/shared_goal_pixels.py) 和 [PushT 五步重训](training-study/predictable_motion.py)。

与已有研究的交集包括 EfficientZero 的预测与实测表征一致性，以及 Do-JEPA 对物理动作干预的监督。本实验只检验一个更窄的命题，即普通日志里观察到的中间帧，能否约束一次未来误差对共享状态的实际更新。SADL 给出了投影器后正则为何会漏掉编码器坍缩的机制，这里没有得到两种主张的同预算直接排序。[EfficientZero](https://proceedings.neurips.cc/paper_files/paper/2021/hash/d5eca8dc3820cad9fe56a3bafda65ca1-Abstract.html) · [Do-JEPA](https://arxiv.org/abs/2609.37378) · [SADL](https://arxiv.org/abs/2611.21596)
"""
    extra="""

## 当前目标的训练信号能否转移到新目标

固定一个已达目标 y 只能限制相对代价的一个截面。将目标换成 g 后，同一状态小步引起的代价差变化，相比 y 还多出 −2〈δ(Fᵦ−Fₐ), g−y〉，其中距离若按维取平均，则内积也按维取平均。这个关系对有限步长精确成立。用未参与约束的指令及另一条未参与约束的实测目标交叉检查，每个起点循环五组。以下测量来自分叉动作集。代码见 [跨目标检验](training-study/shared_goal_transfer.py)。

"""+transfer()+"""

## 约束是否真的落实到参数更新上

单样本梯度满足不等式，不能保证共享参数经过批次求和及 AdamW 后仍满足。额外实验直接测量优化器提议的中间状态移动。以普通两步损失得到 AdamW 提案，再对最后一个仿射输出层施加最小平方范数修正，使当前批次实际产生的中间状态移动满足同一组局部代价差约束。每条约束在输出权重上的法向量等于状态空间法向量与最后一层输入的外积。两约束的内积等于两个状态法向量的内积乘两个输入的内积，由此可在小型对偶问题上求解。头部训练时零参数步始终可行。整网验证在 AdamW 后重新编码当前批次并重算最后一层输入，把上游网络变化一并计入待修正的中间状态移动。

独立一步复核对实际写回后的权重重新前向计算，固定更新前的下一步读取器与目标，比较真实中间状态参照。局部违反率计入数值容差，非线性一列按直接重算的代价差绝对误差判定。这个复核涵盖所测训练批次，不能保证其他起点的状态移动满足约束。物理评测则始终使用真正更新后的整网。参数修正实现见 [实际参数步](training-study/realized_credit.py) 和 [实际中间状态复核](training-study/realized_credit_audit.py)。

"""+realized_results()
    extra+="""

## 实际缺失的中间信息有多少能从过去预测

另外重建三个普通像素基线。冻结训练好的网络，用已执行动作和此前图像产生的末层特征，去拟合同一日志里随后实测的中间残差。这个岭回归更新可以合并进原输出层。384 条训练回合中按种子取 288 条拟合、96 条选择岭系数与倍率，零修正可选。这 96 条在初始模型训练中已经使用过，最终物理测试的 48 个起点独立。对照打乱残差与回合的对应，或只估计共同偏置。在完全相同的留出动作上，只在写中间状态时应用修正、只在读该状态时应用、或两次都用。该比较用来区分估计中间状态与读取动作后果的影响。评测过程中无需真实中间帧。另列的中间编码误差由真实图像仅在计分时计算。[校准实验](training-study/shared_state_calibration.py)

"""+calibration()+"""

为排除历史长度差异，保持上述写入校准的权重完全相同，另让下一步读取器也只读两个状态。两种长度均与各自普通基线比较。进一步用相同四帧窗口同时拟合中间帧和下游真实后继的残差，检查只用一种调用拟合所造成的分布偏差。还测试了在解同一个输出层岭回归时，惩罚修正对三个批内备选动作造成的下游输出差变化。惩罚 Gram 矩阵按训练特征的迹归一化；错配方向循环移动特征坐标，保留其谱和偏置规则。该组所有方法都在相同的 96 条普通校准回合上，以中间帧加真实后继的编码误差选择岭强度和倍率，允许零改动。第一张表单改历史长度；第二张表内各方法都在写入和读取时使用同一组校准权重，单位为物理正确率绝对百分点。[历史长度与共享读出对照](training-study/shared_state_roles.py)

"""+role_controls()
    timing=load('shared-goal-timing.json')
    cost=table(['训练步骤','每步 CPU 时间中位数 / ms','相对普通步骤的配对中位数'],
               [[label,f'{1000*np.median(timing[k]):.1f}',f"{np.median(np.array(timing[k])/timing['ordinary']):.2f}×"]
                for k,label in [('ordinary','普通两步'),('cone','只限制反向梯度'),('post_cone','修正实际参数步')]])
    extra+='\n\n## 训练代价\n\n使用同尺寸的合成输入，仅测紧凑模型的计算开销。每组 16 条四帧片段，64 像素，单 CPU 线程，六个交错顺序的重复，每次去掉预热更新后取五步平均。这里的 CPU 时间不含数据读取与评测，不能直接估计全尺寸 GPU 训练代价。[计时代码](training-study/shared_goal_timing.py)\n\n'+cost
    extra+="""

反转参照可能改变需要施加的参数修正幅度。反转组没有匹配这项幅度，因此其单独退化不足以证明正确参照有效。错位写入组匹配的是各自轨迹上每次修正的长度。

## 固定图像与动作，只改变位置编号

写入器一直使用位置 0、1。读取器在两个完全相同的输入上分别采用编号 01、12、02，在三个相同输入上分别采用 012、201、021。帧序、动作与因果遮罩都保持原样。每次干预都有该编号下未经校正的配对基线。末列是两次校正收益相减，区间按同一起点配对。改变编号本身可能导致分布偏移。这些实验只用来定位修正失效的原因。紧凑模型与部署权重分别使用各自的物理测试面板，绝对分数不能跨表解释。部署权重的校正使用 112 条日志，80 条拟合、32 条选强度，三个划分在相同的 48 个独立起点评测。[紧凑模型干预](training-study/shared_state_calibration.py) · [部署权重干预](training-study/shared_state_native_slots.py)

"""+position_controls()+"""

## 单个候选算法：同一真实状态替换产生的后果应能跨窗口迁移

设 p 为过去观测和动作预测的中间状态，m 为同一时刻实际图像的编码。对同一过去、同一已执行动作、同一对 p 与 m，用位置编号偏移 k 读取两次，得到替换效果 Rₖ = Fₖ(m) − Fₖ(p)。唯一新增损失是 ‖Rₖ − Rₖ₊₁‖² 的逐维平均。编号在三个槽中循环。该损失只给动力学预测器和读出层回传，输入状态、动作编码器在这项损失上截断梯度。原有两步及表征损失继续训练全网。新增项权重固定为 1。评测使用原编号。

三个循环编号下，k 均匀抽样时，损失的期望恰等于三个 R 围绕均值的逐维方差之和取平均的三倍。因而约束的是同一中间误差被传到下一步的变化量。任意仅依赖编号的加性输出偏置在做差时相消。预测器完全忽略中间状态也可能使该损失为零；事实预测及留出目标选择决定这一退化有没有代价。

每环境 384 条原始回合，三个配对种子，每组 256 步。训练时按回合随机循环平移编号，同一条轨迹的事实调用共用偏移。对照分别仅移动编号、去掉位置嵌入、打乱第二项替换效果所属的日志。随机移动位置已有明确先例；可检验的新增设计是跨编号匹配一次实测中间替换对后继的影响。表中前三个比较涉及相同测试起点，等步数下替换效应组比单纯移动编号多四次小型动力学前向；错配效应组完全匹配计算。尚未在 PushT 或原尺寸模型上从零训练该损失。[SHAPE](https://aclanthology.org/2021.emnlp-main.266/) · [训练与评测代码](training-study/shared_goal_pixels.py)

"""+training_positions()+"""

在部署权重上另做 48 步末层微调，普通两步、随机编号、正确对应、打乱对应共用 112 个日志回合和每种子的批次顺序。物理测试沿用前文部署模型训练表的 48 个起点，未经微调的原模型结果逐起点核对。这个实验能检验冻结表示上的读出层是否受益。已经部署的完整动力学，和从零训练的紧凑模型，具有不同的表示和训练历史。

"""+native_effects()+"""

小位移极限下，替换效果近似于动力学对当前误差方向的雅可比乘积。匹配导数已有理论与实验先例；本次具体选择是用实测帧与预测帧的有限差分，检验它跨时间编号迁移时的物理意义。[Knowledge Transfer with Jacobian Matching](https://proceedings.mlr.press/v80/srinivas18a.html)
"""
    intro="""# LeWM 中间预测的校正能否迁移到下一次动力学调用

先前实验把同一个中间预测沿两个等误差方向修正，只改变下一步动作，四个部署任务均出现优选方向翻转。本轮据此检验一个训练问题：当动作、历史与同一处中间误差都固定，模型能否学到可以跨窗口使用的修正？[先前的四任务干预](LeWM-一条后继能否裁决中间预测.md)

在轻量 TwoRoom 模型上，仅凭过去图像和已执行动作拟合的中间状态校正，将留出物理动作选择从 57.10% 提高到 63.72%。把同一组校正权重也用于下一次预测，正确率反而降至约 38.06%。固定图像和动作、只改时间位置编号，就能使同一项校正的收益变号。四个部署权重没有复现同等幅度的校正效应。这限定了现象的适用范围。

**方法取舍。** 唯一新增的训练原则是让同一处真实中间状态替换，在两种窗口编号下引起相同的后继变化。相对单纯随机移动编号，三个紧凑模型分别增加 0.31、0.29、0.83 个百分点（Reacher、Cube、TwoRoom）；相对普通两步训练则分别变化 −1.62、−0.36、−0.38 个百分点。四个部署权重的读出微调同样没有跨任务优势。由此保留原先的动作条件性发现，淘汰跨位置匹配作为当前主算法。

下表正确率均指留出物理分支上的双目标动作选择；选择两个会使动作优劣翻转的目标，两个目标下都选对才记一次成功。区间按物理起点成组重采样，条件于所用的三个种子。

"""
    # Present the candidate and its strongest controls before the exploratory work.
    leading,details=extra.split('## 固定图像与动作，只改变位置编号',1)
    (HERE.parent/'LeWM-用真实中间帧约束未来梯度.md').write_text(
        intro+'## 固定图像与动作，只改变位置编号'+details+
        '\n\n## 其余干预与失败的训练方法\n\n'+text.split('\n',1)[1]+leading,encoding='utf8')


if __name__=='__main__':
    report()
