"""Build the report from stored episode-level measurements and check split consistency."""
from single_center_report import HERE, load, rate, diff, table, np
from reflected_report import paired_gain


def report():
    cause, oracle, fit, weighting, naive, comparisons = [], [], [], [], [], []
    for task, name in (("tworooms","TwoRoom"),("pusht","PushT"),("reacher","Reacher"),("cube","Cube")):
        q=load(f"control-recourse-check-{task}.json")
        obs=lambda k:np.mean([r[k] for r in q["windows"]],0)
        cause.append([name,len(q["ids"]),paired_gain(obs("raw"),obs("matched")),paired_gain(obs("raw"),obs("swapped")),
                      f'{np.median([v["proposal_norm"] for v in q["windows"]]):.3f}'])
        p=load(f"implicit-intervention-{task}.json")["natural"]
        a=p["arms"]
        oracle.append([name,round(rate([a["native"]]),2),diff([a["implied"]],[a["native"]]),
                       diff([a["image"]],[a["native"]]),paired_gain(a["native"]["endpoint_mse"],a["implied"]["endpoint_mse"])])
        rawfit=load(f"implicit-command-{task}.json")["seeds"]
        rawvals=lambda arm,key:[r["arms"][arm][key] for r in rawfit.values()]
        naive.append([name,paired_gain(rawvals("native","drift"),rawvals("implied","drift")),
                      diff(rawvals("implied","natural"),rawvals("native","natural"))])
        v=load(f"implicit-effect-{task}.json")
        assert set(v["seeds"])=={"117","941","2027"} and v["test"]["natural"]==p["ids"]
        assert v["fresh"]==q["ids"]
        assert all(set(r["train"]).isdisjoint(v["fresh"]+p["ids"]) for r in v["seeds"].values())
        vals=lambda arm,key:[r["arms"][arm][key] for r in v["seeds"].values()]
        fit.append([name,paired_gain(vals("native","drift"),vals("implied","drift")),
                    diff(vals("implied","natural"),vals("native","natural")),diff(vals("implied","natural"),vals("terminal","natural")),
                    diff(vals("implied","natural"),vals("shuffled","natural")),
                    paired_gain([b["distance"] for b in vals("native","plan")],[b["distance"] for b in vals("implied","plan")])])
        comparisons.append(rate(vals("implied","natural"))-rate(vals("terminal","natural")))
        nw=load(f"control-recourse-{task}.json")["seeds"]
        assert set(nw)=={"117","941"}
        scores=lambda arm:[r["arms"][arm]["natural"] for r in nw.values()]
        weighting.append([name,f'{rate(scores("two")):.2f}',diff(scores("irreducible"),scores("two")),
                          diff(scores("removable"),scores("two")),diff(scores("permuted"),scores("two"))])
    screen=load("control-recourse-screen.json")["arms"]
    anchor=load("control-recourse-anchored.json")["arms"]
    cal=load("control-recourse-calibration.json")["results"]["test"]
    scratch=[]
    for k,title in (("two","普通两步"),("irreducible","优先修正不能抵消的分量"),("removable","优先修正可以抵消的分量"),
                    ("permuted","调换起点的动作方向"),("total","使用整个传播误差")):
        s=lambda arm:[r["trained"] for r in screen[arm].values()]
        a=lambda arm:[r["calibrated"]["position"]["trained"] for r in anchor[arm].values()]
        scratch.append([title,f'{rate(s(k)):.2f}',f'{rate(a(k)):.2f}',diff(a(k),a("two"))])
    n=sum(cal["one"]["trials"])
    assert n==788
    return rf"""# LeWM 的中间状态误差会让模型多算多少动作？

**结论。** 在四个部署模型上，知道真实中间帧后，仅微调模型内部读取的下一动作，可以消掉 22% 至 91% 的下一步预测漂移。把这项补偿学出来后，双目标动作正确率相对同容量的直接终点监督，在四个任务上分别改变 {('、'.join(f'{d:+.2f}' for d in comparisons))} 个百分点（依次为 TwoRoom、PushT、Reacher、Cube）。前者支持误差传播机制，后者直接衡量这项机制是否值得单独用来训练。

当前保留机制发现，放弃把动作补偿定为通用训练主线。直接用真实终点监督同一个线性层，在 PushT 上更高。该结果来自同一起点、同一组实际执行的候选动作和同一评测判据。

## 训练主张

让 LeWM 分别读取同一时刻的真实中间帧和预测中间状态，再给定完全相同的后续指令。我们检验一个具体解释：用预测替换观察后，模型对这条指令的解释发生了偏移。若只改模型内部读取的动作，就能否消除这项偏移？训练时能看到真实中间帧，所以有机会教预测器自己估计该修正。已有误差方向干预给出了起点。本次实验检验这个动作解释及其训练价值。

固定历史、模型和日志动作 $a$。记 $d=F(\hat z,a)-F(z,a)$，动作基矩阵 $B$ 的列是微调每个控制轴后，下一预测的改变量。局部线性化给出 $d+Bc$。无约束的最小范数解为 $c^*=-B^{{+}}d$，剩余误差为 $(I-BB^{{+}})d$。因此存在两个可区分的情形：同样大的传播误差，有的可被改动作抵消，有的会留在动作可变范围之外。该式是局部最小二乘恒等式。模型非线性、动作幅度限制、预测器本身对真实下一帧的偏差都会影响实际收益。

**训练改动。** 从预测状态、最近潜位移和动作历史构成输入 $x$，训练一个线性层 $c=W x+b$，最小化训练轨迹上的 $\sum_i\|d_i+B_i c_i\|^2$ 加岭惩罚。这样一次动作修正按它实际能改变多少预测计入训练误差。动作扰动按数据的动作标准差计，同一轴的偏移在五个原始控制时刻共享，两侧各扰动 0.1。读出范数裁剪至 0.25，再用训练池中单独留出的 32 个回合估计一个零至一的统一缩放系数。规划时仅在内部动力学读取后续指令前加上估计值，提交给环境的候选动作保持原值。所有对照共用原数据、动作接口与目标打分。本轮在研究脚本内验证，尚未把方法并入官方训练器。

## 1. 真知道中间误差时，改动作能消掉多少漂移？

每个任务 48 个留出起点，每个起点取三个窗口。解出修正后重新运行原来的非线性预测器。漂移指同一指令从真实、预测中间状态出发所得的两个模型输出之差。列二至四的统计单位是起点，括号为按起点配对重采样 5,000 次的 95% 区间。正数代表漂移平方和下降。错配对照把其他轨迹的补偿方向移到当前轨迹，同时保持当前补偿长度。

{table(["任务","起点数","匹配补偿，漂移下降 (%)","错配补偿，漂移下降 (%)","裁剪前修正范数中位数"],cause)}

## 2. 即使给出真实中间帧，这个修正能带来多少实际收益？

每个起点比较六条执行过的分支。对手和两个目标取自不同分支，只有真实物理距离要求针对两个目标选择相反动作、且各自优势超过 0.01 才计分。两次都选对才算成功。真实中间帧仅用于理想干预，打分仍按实际执行的物理终态。比较的两种理想干预分别是在动作输入端补偿，或直接让模型读取真实中间帧。“真实终点误差”指预测与实际终点图像编码之间的平方误差。

{table(["任务","原模型双目标正确率 (%)","动作补偿对原模型（百分点）","直接读真实中间帧对原模型（百分点）","动作补偿后真实终点误差下降 (%)"],oracle)}

## 3. 把修正学出来

每任务每种子用 80 个训练回合，每回合三个窗口。三个种子共享留出评测起点。三个容量相同的线性层分别拟合中间误差产生的动作偏移、直接指向真实终点的动作修正、打乱回合后的训练目标。各组分别学习截距，使用相同的岭惩罚规则。训练时每个控制轴多跑两次前向计算来估计动作响应，推演时每个已具备三帧上下文的预测步骤只增加一次线性读出。第一列用独立日志窗口评估，最后一列按五步候选计划的真实物理终距评估。模型选择双目标动作的改变量按百分点计。

{table(["任务","学出修正后漂移下降 (%)","对原模型","对直接拟合终点","对打乱训练标签","五步计划终距下降 (%)"],fit)}

另检验逐样本求出动作标签后直接回归的做法。它会让容易引起大幅预测变化的动作估计误差，与几乎不改变预测的同幅度误差取得相同权重。该对照未使用额外的统一缩放校准；二者的差异包含度量和校准两项变化。

{table(["任务","直接回归动作标签后漂移下降 (%)","直接回归对原模型双目标正确率（百分点）"],naive)}

## 4. 干预之外的普通两步训练对照

在同一份普通两步损失上，分别额外监督传播误差中可被下一动作抵消的分量、剩余分量，或将剩余分量的投影平面调换到另一训练样本。四个已部署模型各训练 2 个种子、每个种子 32 次更新，只开放原有预测头最后一层。在三个附加监督组中，把传到中间状态的附加梯度范数与普通一步梯度匹配。

{table(["任务","普通两步 (%)","优先修正剩余分量，较普通两步（百分点）","优先修正可抵消分量","打乱投影平面"],weighting)}

**PushT 小模型的阳性对照。** 64 个训练起点、16 个校准起点、32 个测试起点，起点不重叠。每个起点包含原日志中的六条实际轨迹。用固定颜色与图像矩估计推杆、物块位置与朝向，训练不使用物理状态真值。一个仅拟合推杆图像位移的线性动力学模型，在 {n} 个真实双目标比较中答对 {sum(cal['one']['correct']):.0f} 个；打乱候选动作对应关系后答对 {sum(cal['one_wrong_plan']['correct']):.0f} 个，打乱目标图像后答对 {sum(cal['one_wrong_goal']['correct']):.0f} 个。推杆位置参与这个离线物理判据。这项成绩不能解释为 PushT 推块任务的闭环成功率。

下表均为 3 个随机种子、每组 700 次更新。第二列使用六维图像特征。第三列以拟合出的控制响应作推杆位置预测的基础，由小网络学习残差；在另外 16 个起点上按推杆终点图像误差选择一个混合系数。第三列各行共用同一个推杆读出和校准流程。光学前端为 PushT 专用，实验旨在获得有分辨力的短训对照。

{table(["训练监督","六维读出正确率 (%)","推杆读出正确率 (%)","推杆读出对普通两步（百分点）"],scratch)}

## 原创性与证据边界

最接近的工作 *How Uncertain Is My Action?* 用冻结世界模型识别外部执行器偏移，已经给出沿动作方向投影残差并反补偿的做法。这里实验的独立变量是把中间观察替换为模型自身预测，并在相同实际命令下离线学习这种内部偏移。*Action-Consequence Alignment* 则在训练中搜索能比日志动作预测得更好的替代动作。仅凭改用训练阶段或更换目标，尚不能确立独立的方法贡献。[执行器偏移](https://arxiv.org/abs/2611.23620) · [动作后果对齐](https://arxiv.org/abs/2610.04539)

以上比较属于探索性实验。多个研究轮次重复使用了这些任务面板，区间以起点为单位，训练种子先取均值。四任务的全模型从头训练、官方闭环规划成功率及同预算 SADL 对照均未进行。[LeWM](https://arxiv.org/abs/2603.19312) · [SADL](https://arxiv.org/abs/2611.21596)

[非线性补偿检验](training-study/control_recourse_check.py) · [物理选择的理想干预](training-study/implicit_command_intervention.py) · [训练与五步测试](training-study/implicit_command.py) · [原预测头训练](training-study/control_recourse_native.py) · [PushT 小模型](training-study/control_recourse_screen.py) · [线性阳性对照](training-study/control_recourse_calibration.py)
"""


if __name__=="__main__":
    (HERE.parent/"LeWM-中间状态误差与动作补偿.md").write_text(report(),encoding="utf8")
