"""Rebuild the test of feedback information in an executed action."""
import numpy as np

from shared_goal_report import HERE,SEEDS,TASKS,diff,load,rate,relative,table


def compare(data,arm):
    return relative([data[arm]],[data['past']])


def metrics(task,portion=slice(16,None)):
    rows={}
    for mode in ('ordinary','feedback','calibrated','residual','reverse','wrong'):
        runs=[]
        for seed in SEEDS:
            if task=='pusht':
                key={'ordinary':'ordinary','feedback':'feedback_full','reverse':'feedback_reverse','wrong':'feedback_wrong',
                     'calibrated':'feedback_calibrated','residual':'feedback_residual'}[mode]
                run=load(f'predictable-motion-spatial-384-{seed}-{key}.json')
                ref=load(f'predictable-motion-spatial-384-{seed}-ordinary.json')
                score={k:v[portion] for k,v in run['results']['5']['rollout'].items()}
            else:
                ref=load(f'shared-goal-pixels-{task}-{seed}-ordinary.json')
                run=ref if mode=='ordinary' else load(f'feedback-pixels-{task}-{seed}-{mode}.json')
                score=run['scores']['rollout']
            assert run['train']==ref['train'] and run['test']==ref['test'] and run['steps']==ref['steps']
            assert set(ref['train']).isdisjoint(ref['test'])
            runs.append(score)
        rows[mode]=runs
    return rows


def training(label,data):
    full,cal,base=(data[k] for k in ('feedback','calibrated','ordinary'))
    return [label,f'{rate(base):.2f}',f"{rate(data['residual']):.2f}",diff(data['residual'],base),diff(cal,base),diff(full,base),
            diff(full,data['reverse']),diff(full,data['wrong'])]


def build():
    probes,heads,pixels,transport,actual,tagged,nonlinear=[],[],[],[],[],[],[]
    for task,label in TASKS.items():
        p=load(f'feedback-probe-{task}.json')
        assert set(p['train']).isdisjoint(p['test']) and set(p['train']).isdisjoint(p['branches'])
        obs,fork=p['logged'],p['fork']
        kernel=load(f'feedback-nonlinear-{task}.json')
        assert kernel['train']==p['train'] and kernel['test']==p['test']
        nonlinear.append([label,f"{p['r_scale']:.5f}",f"{kernel['scale']:.5f}",
                          relative([kernel['unscaled']],[kernel['ordinary']]),
                          relative([kernel['calibrated']],[kernel['ordinary']])])
        probes.append([label,len(p['test']),len(p['branches']),f"{p['scale']:.2f}",compare(obs,'feedback'),
                       compare(obs,'calibrated'),compare(fork,'calibrated'),compare(obs,'injected')])
        def native_mse(g):
            scores=g['middle_native']
            return relative([scores['residual']],[scores['ordinary']])
        actual.append([label,f"{p['r_scale']:.2f}",native_mse(obs),native_mse(fork),
                       relative([obs['ahead']['residual']['mse']],[obs['ahead']['ordinary']['mse']]),
                       diff([fork['ahead']['residual']],[fork['ahead']['ordinary']]),
                       relative([obs['calibrated']],[obs['permuted_calibrated']])])
        synthetic=load(f'feedback-tag-{task}.json')
        assert synthetic['train']==p['train'] and synthetic['test']==p['test'] and synthetic['fork']==p['branches']
        tag=synthetic['logged']
        def reduction(g,mode,field,ref='ordinary'):
            return relative([g[mode][field]],[g[ref][field]])
        tagged.append([label,f"{100*(1-tag['adjusted']['energy']/tag['ordinary']['energy']):.1f}",
                       reduction(tag,'adjusted','random'),reduction(tag,'adjusted','logged'),
                       reduction(tag,'ignore','random'),reduction(synthetic['branches'],'adjusted','random')])
        natural,menu=obs['ahead'],fork['ahead']
        def mse(group,key):
            return relative([group[key]['mse']],[group['ordinary']['mse']])
        transport.append([label,mse(natural,'plus'),mse(menu,'plus'),mse(menu,'true'),
                          diff([menu['plus']],[menu['ordinary']]),diff([menu['true']],[menu['ordinary']])])
        ref=load(f'time-exchange-{task}.json')
        runs=[load(f'{k}-{task}.json') for k in ('feedback-head','feedback-calibrated-head','feedback-residual-head')]
        for f in runs:
            assert f['test']==ref['test'] and f['train']==ref['train']
            np.testing.assert_array_equal(f['native']['correct'],ref['native']['correct'])
        arms={'ordinary':[ref['seeds'][str(s)]['two'] for s in SEEDS]}
        for k in ('feedback','reverse','wrong','calibrated','residual'):
            arms[k]=[runs[{'calibrated':1,'residual':2}.get(k,0)]['seeds'][str(s)][k] for s in SEEDS]
        heads.append(training(label,arms))
        pixels.append(training(label,metrics(task)))
    hdr=['环境','普通两步 %','按模型自身残差校准 %','比普通 / pp','位移校准比普通 / pp','全量扣除比普通 / pp','全量比反向 / pp','全量比错配 / pp']
    reserved=training('PushT 独立预留 16 起点',metrics('pusht',slice(0,16)))
    return """# 已执行动作能为 LeWM 两步训练提供多少额外状态信息？

**结论。** TwoRoom 从头训练的普通两步正确率为 57.10%，按日志动作全量扣除训练目标后为 58.74%，将同批校正量错配给其他轨迹后为 58.84%。正确对应与错配相差 −0.09 个百分点，起点配对 95% 区间为 [−1.76,+1.53]。这项提升不足以支持“正确识别了动作透露的中间状态”这一解释。四个部署模型中，直接用模型自身剩余误差选择动作修正倍率，三个选 0，Reacher 约为 0.00066。人工在动作里放入明确的状态线索时，估计器可以读出来。现有样本支持淘汰这项训练规则作为跨任务主方法。

上一轮在四个已部署模型中观察到，改变下一条动作，有时会翻转两个等大中间误差的优劣。这是动作会改变误差传播的证据。这一轮检验一个可能影响训练标签的因素：日志策略可能根据真实中间状态选择下一条动作，开环规划器则提前指定动作。训练目标能否扣除前一种额外信息，并在普通日志上学出更好的开环预测？

## 从洞见到一条训练规则

用 H 表示到中间观测之前已知的图像和动作，M 表示真实中间编码，A 为下一段动作，Y 为随后真实编码。定义

**d(H,A) = E[M | H,A] − E[M | H]**。

假设固定 H,A 后，真实后继条件均值关于 M 是仿射函数 TₐM+bₐ，且给定 H,M 后没有影响动作与后继的遗漏共同原因、干预有相应的数据支持。此时日志条件均值与提前指定该动作的后继均值相差 Tₐd。让 LeWM 用过去预测 p，以模型实际给出的 Fₐ(p+d)−Fₐ(p) 估计这个差，再从真实训练目标 Y 中扣除，便得到一项两步平方损失。偏移量和两次读出之差在标签端截断梯度；一步预测和表征损失照常训练。训练每条样本使用一个真实后继，推理继续使用普通预测器。对非线性动力学，条件状态分布的高阶矩和模型误差会破坏上述等式。

用只看过去的岭回归估计动作中可预测的部分，再用动作剩余部分线性预测中间状态的偏移。按起始回合交叉拟合，避免用某条轨迹自己的目标估计其偏移。初始全量扣除组固定倍率为 1；发现固定倍率在普通日志上过强后，追加校准组。这组对每个查询折，另留一折用中间帧选择 [0,1] 的倍率，其他两折拟合偏移。紧凑模型的历史特征取 6×6 池化图像和过去指令，随编码器训练每 32 步重新编码训练片段并刷新偏移。没有添加推理参数。反向组使用同量相反符号的标签偏移，错配组把相同偏移向量循环移动到其他训练样本。两组与全量扣除组使用相同计算和训练折。[偏移估计与目标](training-study/feedback_credit.py)

## 先检验命令是否真的透露了中间状态

部署模型使用 112 条原日志估计。普通留出日志由此前未用于本次拟合的回合构成。“同起点换指令”固定过去和已经到达的真实中间状态，使用冻结的模拟器分支面板，排除原参考指令。候选动作的分布仍可能随起点而变。验证指标是相对只看过去的预测器，中间编码均方误差降低的百分比；负值表示变差。另用四折训练日志选择一个全局倍率再锁定测试。在阳性对照中，按训练残差的主方向向指令显式加入真实中间状态信息，重新拟合并在同样修改过的留出指令上测试。该对照只用来验证测量灵敏度。

"""+table(['环境','留出日志数','分支起点数','训练选定倍率','日志全量 %','日志校准 %','换指令校准 %','人工注入日志 %'],probes)+"""

下面直接把同一校准偏移加到部署模型预测的中间状态上。真实中间帧替换列量出这些起点上更准确的中间输入是否有机会影响后继。物理双目标成绩计入完整候选集；中间与后继误差在分支面板上排除参考指令。

"""+table(['环境','普通日志后继 MSE 降幅 %','分支后继 MSE 降幅 %','换真中间帧后的分支 MSE 降幅 %',
           '加入估计偏移的正确率变化 / pp','换真中间帧的正确率变化 / pp'],transport)+"""

进一步从拟合的真值中减去当前 LeWM 已经给出的中间预测 p(H)，直接估计其自身误差中可被下一条指令解释的部分。对任意仅依赖过去的函数 b(H)，M 和 M−b(H) 在给定未来动作后相对只给定过去的条件均值差完全相同。有限样本中，这两种估计会不同。此处在单独的训练校准折用真实的 M−p(H) 选择倍率。部署头微调固定使用原权重来估计偏移，从头训练每 32 步刷新。末列另把原位移估计的偏移跨留出回合循环错配，并精确平均所有非恒等循环，然后与正确对应比较。

"""+table(['环境','倍率','原模型日志中间误差降幅 %','原模型分支中间误差降幅 %','日志后继误差降幅 %',
           '分支双目标变化 / pp','位移估计正确对应比全体错配的日志误差降幅 %'],actual)+"""

为了检验动作方向的作用是否随历史而变，另使用 48 个动作的随机傅里叶特征和 48 个动作与历史特征的逐项乘积，并保留原动作。所有尺度由各折训练数据拟合，按训练回合的折外预测确定倍率，目标直接取 LeWM 自身的中间误差。这是一个非线性替代解释的检验，有限的特征族与样本量仍会漏掉依赖关系。[非线性检验](training-study/feedback_nonlinear.py)

"""+table(['环境','线性倍率','含历史交互的倍率','交互全量时误差降幅 %','交互校准后误差降幅 %'],nonlinear)+"""

## 已知日志命令携带中间信息时，方法能否识别它

给原始指令附加一个对物理过程不起作用的二元标记。日志中，标记由真实中间误差在训练集首个主方向上的投影是否高于训练中位数决定。在模拟部署切换时，独立等概率指定标记，实际图像、动作、后继原样保留。冻结同一个 LeWM，普通对照和方法都只学习一个乘于标记的后继修正向量，共用预测偏置。估计标记提供的中间信息时已经给定原指令和历史。两个标记值下的部署误差可以精确平均。去掉标记给出该受控实验的最优标记处理办法。此实验单独测量人为添加的混杂，没有把它当作 LeWM 原始日志的属性。

"""+table(['环境','人为标记引起的虚假响应能量降幅 %','随机标记后继误差降幅 %','原标记后继误差降幅 %',
           '完全去掉标记的随机误差降幅 %','分支面板随机标记误差降幅 %'],tagged)+"""

正值表示误差或虚假响应降低。“原标记”使用同一条记录真实中间误差产生的标记。两种测试分布共享同一批真实后继。[受控策略切换实验](training-study/feedback_tag.py)

## 方法小实验

任务指标为物理分支上的目标切换正确率：选择两个最优动作相反的目标，两个目标下均选对才计成功。百分点差按同一起点配对，区间为 5,000 次成组重采样的 95% 区间，条件于三个种子。各组共享训练批次和评测起点。既往研究曾使用这些面板，区间没有对探索过程中的多重比较校正。

**已部署 LeWM 的末层微调。** 每环境 112 条训练日志，三个种子，各 48 次参数更新。各任务的普通两步对照在相同起点逐项核对。[部署模型训练](training-study/time_exchange.py)

"""+table(hdr,heads)+"""

**原始像素随机初始化。** 四个任务使用相同数据来源及各自已有的普通两步基线。Reacher、Cube、TwoRoom 每任务 384 个原日志回合，每种子 256 步，测试用 48 个物理起点。Cube 多执行一次所有分支共用的后续指令。PushT 采用原五步面板，从 64 个训练起点各取六条轨迹，按起点划分交叉拟合折，训练 384 步；32 个主测试起点与预留的 16 个单报。PushT 的普通基线在五步主指标上接近打乱候选对照，灵敏度有限。此处的等步数不等于等运行时间。[三个环境的从头训练](training-study/shared_goal_pixels.py) · [PushT 从头训练](training-study/predictable_motion.py)

"""+table(hdr,pixels+[reserved])+"""

## 创新边界

这一设计把“观察到动作”和“指定动作”落实为一项具体、可关掉的两步标签校正。离线部分可观测控制中的动作混杂已有明确先例。校正成立还要求动作能解释过去图像未能解释的中间信息，并且预测器能正确传递该信息；拟合出非零偏移本身不说明这两个条件成立。所有物理评测均为离线分支测试，尚未进行原尺寸全量重训、官方闭环规划或与 SADL 的同预算比较。[原始 LeWM](https://arxiv.org/abs/2603.19312) · [Causal Reinforcement Learning using Observational and Interventional Data](https://arxiv.org/abs/2106.14421) · [Model-based Reinforcement Learning for Confounded POMDPs](https://proceedings.mlr.press/v235/hong24d.html)
"""


if __name__=='__main__':
    (HERE.parent/'LeWM-日志动作与提前指定动作的训练实验.md').write_text(build(),encoding='utf8')
