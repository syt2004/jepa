"""Rebuild the intervention, single-trajectory fitting and from-scratch comparisons."""
from single_center_report import HERE, diff, load, rate, table
from coordinate_handoff_summary import relative


TASKS={'reacher':'Reacher','pusht':'PushT','cube':'Cube','tworooms':'TwoRoom'}
SEEDS=(117,941,2027)


def deployment():
    rows=[]
    for task,name in TASKS.items():
        data=load(f'middle-exchange-test-{task}.json')
        ref=data['offsets']
        def effects(k):
            return [r[k] for r in ref]
        rows.append([name,len(data['ids']),diff([data['real']]*len(ref),effects('real_swap')),
                     diff([data['predicted']]*len(ref),effects('predicted_swap')),
                     relative(effects('residual'),effects('reader_effect'))])
    return table(['任务','留出起点','真帧对应优势 / pp','预测帧对应优势 / pp','已解释的交换响应 / %'],rows)


def warm_fits():
    rows=[]
    for task,name in TASKS.items():
        data=load(f'time-exchange-{task}.json')
        def arms(mode):
            return [data['seeds'][str(s)][mode] for s in SEEDS]
        r=arms('exchange')
        rows.append([name,f"{rate(arms('two')):.2f}",f'{rate(r):.2f}',
                     *[diff(r,arms(m)) for m in ('two','center','direct','permute')],
                     relative([v['mse'] for v in r],[v['mse'] for v in arms('two')])])
    return table(['任务','普通两步 %','交换训练 %','比普通 / pp','比单点响应 / pp',
                  '比直接位移 / pp','比错配响应 / pp','真实终点编码 MSE 降幅 比普通 / %'],rows)


def pixels(source,modes,portion):
    cache={}
    def rows(m,h,key='rollout'):
        if m not in cache:
            cache[m]=[load(f'predictable-motion-{source}-384-{s}-{m}.json') for s in SEEDS]
        return [{k:v[portion] for k,v in f['results'][str(h)][key].items()} for f in cache[m]]
    out=[]
    for key,name in modes.items():
        out.append([name,*[f'{rate(rows(key,h)):.2f}' for h in (1,2,5)],
                    diff(rows(key,5),rows('ordinary',5)),diff(rows(key,5),rows(key,5,'shuffle'))])
    return table(['训练目标','一步 %','两步 %','五步 %','五步比普通 / pp','五步比打乱动作 / pp'],out)


def affine():
    data=load('exchange-affine-reference.json')
    def rows(m,h,k='rollout'):
        return [{a:b[16:] for a,b in data['seeds'][str(s)][m][str(h)][k].items()} for s in SEEDS]
    result=[]
    for mode,name in [('ordinary','普通两步'),('center','单点响应'),('direct','直接位移'),('exchange','相邻中间帧交换')]:
        result.append([name,*[f'{rate(rows(mode,h)):.2f}' for h in (1,2,5)],
                       diff(rows(mode,5),rows('ordinary',5)),diff(rows(mode,5),rows(mode,5,'shuffle'))])
    return table(['训练目标','一步 %','两步 %','五步 %','五步比普通 / pp','五步比打乱动作 / pp'],result)


def main():
    common={'ordinary':'普通两步','exchange':'同起点分支交换','permute':'打乱分支交换目标',
            'direct':'直接匹配分支位移'}
    variations={'temporal':'单日志可预测位移','motion_var':'仅约束日志位移方差','fork':'同起点可预测动作差',
                'fork_var':'仅约束动作差方差','different':'不同起点作对','swapped':'打乱预测动作差'}
    temporal={'time_exchange':'单日志相邻中间帧交换','time_center':'仅匹配单个中间帧的响应'}
    intro=r"""# LeWM 的中间预测是否保留了下一步需要的状态差异？

**结论。** 交换中间状态会改变四个任务的动作选择。专门训练模型复现交换产生的下一步响应，四个任务的预测头微调均未获得高于普通两步训练的可靠物理选择收益。最有改善空间的 Cube 胜过打乱目标 2.42 个百分点，相对普通训练却低 0.33 个百分点。Reacher 的真实终点编码均方误差比普通训练高 40.01%。PushT 空间模型从像素随机初始化，五步选择率相对普通训练仅高 0.30 个百分点，95% 区间为 −2.88 至 +3.87。保留交换作为机制实验，淘汰这条损失作为当前主算法。

## 方法

固定真实历史和动作，把下一步预测器记为 R。选两个实际中间帧 m₁、m₂ 和各自的前一步预测 p₁、p₂。在普通一步、两步预测损失上，加一个训练项。

**L = ‖[R(p₂) − R(p₁)] − stopgrad[R(m₂) − R(m₁)]‖²**

若 R(v) = Av + b，损失精确等于 ‖A(e₂ − e₁)‖²，其中 eᵢ = pᵢ − mᵢ。两次预测共同犯的错抵消，下一步忽略的方向也不受罚。非线性情形直接计算两次差分。该恒等式说明了损失监督什么。真帧的响应也来自模型，交换后的组合缺少独立物理真值。常数读出也能使这一项为零。

在普通轨迹中，用连续四帧取出相邻的两个中间帧，每个预测都只见其目标之前的观测。读取时固定同一历史和动作。这种配对可用于所有含四个连续观测的 LeWM 日志。另一项更受控的 PushT 实验使用同一重置起点的两条真实分支。两种配对对应不同分布。算法不增设网络头或测试时计算。两步损失本身能够学到传播效应，因而是必要基线。各组使用相同更新次数，额外的读出令训练耗时、计算量有所不同。

## 四个部署模型的干预

每个物理起点六种初始动作，共用后续动作。保持历史和动作不变，依次循环交换六个中间帧，让每个候选分别接收其余五种状态。物理指标只取一对候选面对两个外部目标、真实最优选择翻转的情况，两次都选对才记成功。表中优势为保留对应相对交换的正确率差。响应解释比例为 1 − Σ‖ΔR真 − ΔR预测‖² / Σ‖ΔR真‖²。分母指读出变化的能量，不是环境真实动力学的总方差。

"""
    text=intro+deployment()+"""

## 单条普通日志能否教会模型这项能力

每个任务使用 112 条训练日志，仅更新部署模型的末层，三个种子各 48 次更新。各组使用相同批次，没有依据测试结果选择训练轮次。单点响应对照为匹配同一读出器处理预测帧和真帧的两个结果。直接位移对照匹配两个中间状态之差。错配对照保留同批目标值但移动对应轨迹。物理测试起点和训练起点分离。以下结果是头部微调，不能代表整网训练。

"""+warm_fits()+"""

## PushT 原始像素从头训练

64 个训练起点、每起点六条原始动作日志。主测试 32 个留出起点，另有 16 个留出起点单独报告。这两组面板在此前研究中已看过。三个种子分别为 117、941、2027，每个训练目标从同一初始化和相同小批次顺序训练 384 次。采用 64 像素图像和 48 维状态，从头训练视觉和动力学。每步对应五个原子动作。单日志目标见到的数据仍按同起点取批，但损失只使用本轨迹的相邻帧。所有区间均按物理起点配对重采样 5,000 次，不代表跨训练种子或多次探索的校正区间。

### 紧凑 ViT，主测试

"""+pixels('raw',common,slice(16,None))+"""

### 空间坐标读出和残差动力学，主测试

此对照把视觉状态定义为 24 张可学习特征图在图像中的期望坐标。动力学以当前状态加预测位移输出。所有比较组使用同一空间架构和训练预算，空间读出与残差预测作为一组改变，不能从架构间差值归因给其中一项。空间坐标提取有明确先例。[Deep Spatial Autoencoders](https://arxiv.org/abs/1509.06113)

"""+pixels('spatial',common|temporal,slice(16,None))+"""

### 空间坐标读出和残差动力学，另 16 个留出起点

"""+pixels('spatial',common|temporal,slice(0,16))+"""

### 竞争解释：只要让状态编码更多可预测变化是否就够了

另以紧凑 ViT 比较真实状态差的投影二阶矩与其预测残差二阶矩之差，在预设阈值 0.25 以下加罚。64 个随机方向、一步和两步各取一半权重。下面六项是对照探索，阈值没有在独立数据上调优。

"""+pixels('raw',{'ordinary':'普通两步'}|variations,slice(16,None))+"""

## 用可以精确求解的预测器排除优化误差

同一批 PushT 图像先按训练集颜色和位置矩编码。用训练日志拟合一个固定仿射动力学读出器，再用原图编码、动作和 64 个随机特征拟合首步预测。普通目标包含一步和两步真值监督。时间交换项此时严格为 ‖A(e₂ − e₁)‖²。对 A 的输出误差度量作特征分解，每个方向解一次带岭惩罚的线性方程，即得到各自训练目标的全局最小解。三组随机特征使用同样的训练和测试起点，各方法复用同组特征。预测第二步起统一调用固定读出器。这个对照不使用预训练或物理标签，视觉表示没有端到端学习。颜色与坐标编码针对固定视角图像，其成绩不能外推到其他任务。

"""+affine()+"""

## 原创性与证据边界

与既有工作的交集很具体。关系蒸馏监督样本间的关系；交换干预训练曾用交换隐变量后的模型输出作监督；PlaNet 使用多步潜变量训练。这里可单独检验的命题是，固定同一组历史和动作，把两个中间预测的误差中会改变后续响应之差的部分作为优化对象，能否带来普通两步训练和单点响应训练未得到的物理选择收益。[关系蒸馏](https://openaccess.thecvf.com/content_CVPR_2019/html/Park_Relational_Knowledge_Distillation_CVPR_2019_paper.html) · [交换干预训练](https://proceedings.mlr.press/v162/geiger22a.html) · [PlaNet](https://proceedings.mlr.press/v97/hafner19a.html) · [LeWM](https://arxiv.org/abs/2603.19312)

V-JEPA 2 展示视频预训练和交互轨迹结合后的预测与规划，DINO-WM 展示在预训练图像特征上学习动力学的规划结果。二者提醒我们，在比较传播损失之前，还要明确视觉表征本身受到过多少训练。本轮的头部微调、紧凑像素模型、颜色位置矩参考，各自限制了不同环节。[V-JEPA 2](https://arxiv.org/abs/2506.09985) · [DINO-WM](https://arxiv.org/abs/2411.04983)

本轮没有运行全量 LeWM 从头训练、官方闭环规划或 SADL 的同预算复现。原训练与评测入口未修改。代码及复现依据见 [四任务交换干预](training-study/middle_exchange_test.py)、[普通日志训练](training-study/time_exchange.py)、[像素随机初始化训练](training-study/predictable_motion.py)、[空间参考模型](training-study/spatial_reference.py) 和 [可精确求解的参考模型](training-study/exchange_affine_reference.py)。
"""
    (HERE.parent/'LeWM-中间状态交换与下一步预测.md').write_text(text,encoding='utf8')


if __name__=='__main__':
    main()
