"""Render the evidence for additive action coordinates from episode-level results."""
from single_center_report import HERE,load,rate,diff,table,np
from reflected_report import paired_gain


TASKS=(("tworooms","TwoRoom"),("pusht","PushT"),("reacher","Reacher"),("cube","Cube"))


def report():
    phys=[];law=[];deployed=[];rgb=[];refs=[];orientation=[];source=[];confirmation=[]
    for task,name in TASKS:
        co=load(f"frame-coordinates-{task}.json")
        geom=load(f"action-interaction-{task}.json")
        assert co["ids"]==geom["ids"] and len(co["ids"])==48
        repeated=load(f"frame-repeat-{task}.json")
        assert len(repeated["ids"])==20 and set(repeated["ids"]).isdisjoint(co["ids"])
        fraction=lambda group:100*sum(co[group]["interaction"])/sum(co[group]["all"])
        rep=lambda group:100*sum(repeated[group]["interaction"])/sum(repeated[group]["all"])
        arms=geom["arms"]
        phys.append([name,f'{fraction("physical"):.1f}',f'{fraction("latent"):.1f}',f'{rep("physical"):.1f}',f'{rep("latent"):.1f}',
                     diff([arms["true_interaction"]],[arms["native"]])])
        native=load(f"integrable-controls-{task}.json")
        assert native["ids"]==co["ids"]
        seeds=native["seeds"]
        assert len(seeds)==3
        collect=lambda arm,key:[r["arms"][arm][key] for r in seeds.values()]
        r2=lambda rows:100*(1-sum(sum(r["error"]) for r in rows)/sum(sum(r["energy"]) for r in rows))
        law.append([name,f'{r2(collect("integrable","logged")):.1f}',f'{r2(collect("integrable","intervened")):.1f}',
                    f'{r2(collect("wrong","intervened")):.1f}',diff(collect("integrable","natural"),collect("native","natural"))])
        p=load(f"potential-jepa-{task}.json")
        jepa=lambda k:[r["arms"]["integrable"]["natural"][k] for r in p["seeds"].values()]
        assert len(p["seeds"])==3
        deployed.append([name,*[f'{rate(jepa(k)):.2f}' for k in ("native","projected","ordinary","sum")],diff(jepa("sum"),jepa("ordinary"))])
        v=load(f"visual-potential-{task}.json")
        assert len(v["seeds"])==3
        read=lambda source,tag,k:[r["arms"][source][tag][k] for r in v["seeds"].values()]
        for tag in v["test"]:
            if tag=="fork":
                rgb.append([name,"双目标正确率 (%)",f'{rate(read("integrable",tag,"summed")):.2f}',f'{rate(read("integrable",tag,"two")):.2f}',
                            diff(read("integrable",tag,"summed"),read("integrable",tag,"two"))])
            else:
                a,b=([r["distance"] for r in read("integrable",tag,k)] for k in ("summed","two"))
                rgb.append([name,"五步物理终距",f'{np.mean(a):.3f}',f'{np.mean(b):.3f}',paired_gain(b,a)])
        cc=load(f"visual-repeat-{task}.json")
        assert len(cc["seeds"])==3 and set(cc["test"]["fork"]).issubset(co["ids"])
        assert all(set(cc["test"]["fork"]).isdisjoint(vv) for vv in v["test"].values())
        for k,r in cc["seeds"].items():
            assert r["train"]==v["seeds"][k]["train"] and set(r["train"]).isdisjoint(cc["test"]["fork"])
        cv=lambda mode,method:[r["arms"][mode]["fork"][method] for r in cc["seeds"].values()]
        confirmation.append([name,len(cc["test"]["fork"]),sum(cv("integrable","summed")[0]["trials"]),
                            f'{rate(cv("integrable","summed")):.2f}',f'{rate(cv("integrable","two")):.2f}',
                            diff(cv("integrable","summed"),cv("integrable","two"))])
        rel=load(f"relative-potential-{task}.json")["seeds"]
        alt=lambda arm,k:[r["arms"][arm]["natural"][k] for r in rel.values()]
        refs.append([name,diff(alt("free","summed"),alt("anchored","summed")),
                     diff(alt("free","summed"),alt("free","other_origin")),diff(alt("free","summed"),alt("free","projected"))])
        frame=load(f"action-frame-{task}.json")["arms"]["forecast"]
        ft=load(f"frame-train-{task}.json")["seeds"]
        get=lambda k:[r["arms"][k]["natural"] for r in ft.values()]
        orientation.append([name,diff([frame["rotation"]],[frame["shift"]]),diff(get("orientation"),get("two")),diff(get("orientation"),get("all"))])
        rr=load(f"reciprocal-origin-{task}.json")["seeds"]
        ps=[r["arms"]["two"]["fork"]["image"] for r in rr.values()]
        pct=lambda k:100*np.mean(np.array([v[k] for v in ps])>0)
        src=lambda k:[r["arms"][k]["natural"] for r in rr.values()]
        source.append([name,f'{pct("gaps"):.1f}',f'{pct("placebo"):.1f}',diff(src("origin"),src("two"))])
    scratch=[]
    for mode,label in (("joint","联合训练"),("detached","辅助标签只训练读出"),("shuffled","打乱动作标签")):
        result=load(f"potential-joint-{mode}-117.json")
        assert set(result["steps"])=={"16","32"}
        for step,entry in result["steps"].items():
            scores=entry["scores"]
            assert sum(scores["native"]["trials"])==788 and entry["encoder_delta"]>0
            scratch.append([label,step,*[f'{rate([scores[k]]):.2f}' for k in ("native","projected","ordinary","summed","wrong_plan")]])
    return r"""# 能否从 LeWM 的训练轨迹里学出可由动作累加的状态坐标？

**当前判断。** 相同动作在不同起点引起的变化，在物理任务坐标和 LeWM 潜空间里呈现出很不一样的规律。训练一组可直接由动作推进的坐标，有机会避免这些方向上的中间状态误差传播。四任务对照表明，用同一组坐标训练普通两步动力学后，专门采用累加规则的跨任务优势仍未建立。

决定取舍的是 TwoRoom。对部署模型，动作累加把双目标正确率从 48.90% 提到 54.66%，但用普通两步训练相同坐标已达到 54.54%，把原预测投影到相同坐标达到 58.55%。该例支持学习新的目标坐标，尚不足以支持替换动力学更新规则。PushT 的整网随机初始化试验在 32 次更新时仍处于正确率地板，不能外推到充分训练。

## 洞见与可证伪的算法

从同一起点规划时，有些状态分量可以由已知控制串直接算出。如果坐标 $s$ 与动作编码 $b$ 满足 $s(x_v)-s(x_u)=\sum_{t=u}^{v-1}b(a_t)$，那么这部分终态只依赖真实起点和候选动作。写错任意中间预测都不会改变它。该约束也给出反证：两条轨迹如果具有相同起终状态却积累了不同的控制编码，就不可能同时满足等式。系统有惯性、碰撞或接触才推动物块时，一般只有部分方向、部分时段可能近似满足。

**训练。** 从原日志中一段六帧轨迹枚举 15 个非空区间，用同一个视觉读出作用于起、终帧，拟合其差与相应控制和。线性试验用带岭惩罚的典型相关分析联合估计视觉与控制方向，保留与原始执行器维数相同的坐标数；每个区间按长度平方根的倒数加权。在原 LeWM 输出上增设这些坐标，推演时从已观测起点累加控制，其他潜坐标继续用原模型滚动。目标图像与预测终点同维，继续计算欧氏距离。两组坐标的相对权重由训练轨迹上的视觉位移能量确定。

**最强对照。** 视觉坐标、目标编码、坐标尺度与原有 LeWM 完全相同，改用普通两步损失学习新增坐标的动力学。另一个对照只把原 LeWM 的预测投影到新增坐标，可以单独看出目标距离重新加权的作用。

## 物理重放给出的证据

从 48 个原始留出起点分别执行同样八条五步控制。各任务共 384 次，四任务共 1,536 次；重算的全部分支间物理距离与原评测文件逐项相符。令 $Y_{ia}$ 为起点 $i$ 执行动作块 $a$ 的终态，先减去各起点的动作均值，再减去同一动作在不同起点的平均响应。剩余量的平方和除以第一步中心化后的平方和，衡量“动作造成的差异有多少随起点改变”。最后一列只在理想干预中，使用所有真实图像终点校正预测里的这个交互项。单位为双目标改选正确率的百分点。

主样本结束后，再为每个任务选取 20 个不同起点和另一组八条原日志动作。复验不复用主样本的起点或控制块，另执行 640 条分支。比例列的分母均为各自样本内由动作造成的总变化。

""" + table(["任务","物理任务坐标 (%)","LeWM 图像编码 (%)","复验物理 (%)","复验图像编码 (%)","主样本理想替换交互项对原模型"],phys)+r"""

物理坐标依任务分别取平面位置、推杆与物块位姿、关节角、目标物块位置。PushT 按原物理容差对平移和转角换算量纲，角度按同一起点的参考分支展开。图像还可能包含与任务读出无关的物体和运动。这些数值依赖坐标、控制库和时域。一个精确反例是 $x'=x+a$，若用 $(\epsilon x,\cos x,\sin x)$ 表示状态，动作差的方向会随 $x$ 旋转。均匀覆盖一周且 $\epsilon$ 趋近零时，交互比例可以接近 100%，同时编码仍为单射、动力学可以精确预测。因此跨起点比例的差异不能单独证明规划瓶颈。

## 部署版 LeWM 的训练结果

每任务每种子取 80 个原始训练回合，另 32 个回合可用于校准。三个训练种子先平均，区间按留出起点配对重采样 5,000 次。下表为两个目标要求选择相反的动作时两次均选对的比例。这是离线物理终态判据，未运行闭环 CEM。

""" + table(["任务","原 LeWM (%)","同坐标投影原预测 (%)","同坐标普通两步 (%)","动作累加 (%)","累加对普通两步（百分点）"],deployed)+r"""

用测试日志和固定动作重放检查模型是否真的学到了可累加坐标。下表的 $R^2$ 使用零位移作为参考，负数表示还不及预测零变化。“重放”在每个起点的八个控制内先减均值，排除仅凭策略选了什么动作来识别起点的解释。最后一列保留原潜表示维度，用最小范数投影把这些坐标写回预测，补偿幅度用校准回合确定。

""" + table(["任务","留出日志 $R^2$ (%)","固定动作重放 $R^2$ (%)","打乱训练配对后的重放 $R^2$ (%)","写回原预测对原模型（百分点）"],law)+r"""

## 小规模从头训练

**原 LeWM 整网。** PushT 的 ViT、预测器和线性坐标读出随机初始化。使用 64 个训练起点，每个起点有六条原始日志，测试为另 32 个起点的 788 个合格双目标比较。每批四个起点、每个起点两条轨迹。训练用四帧内全部六种非空区间，在命令白化后约束两条动作方向正交，以免视觉读出和动作读出同时塌缩。普通 LeWM 预测、两步预测和 SIGReg 同时训练。三个组分别允许辅助梯度更新编码器、仅更新坐标读出、将命令跨轨迹错配。表内是同一个训练模型上用不同方式预测新增坐标后的正确率，均为百分比。仅一个训练种子，每 16 步记录一次，没有以测试集选检查点。

""" + table(["训练","更新次数","原预测","投影原预测","普通两步坐标","累加坐标","错配候选动作的累加坐标"],scratch)+r"""

**独立的低成本视觉试验。** 从原训练图像学习颜色聚类，再提取每类的面积和空间矩。四任务共用同一个特征构造器，不使用物理状态标签。三次按起点重抽训练，用同一组学出的坐标比较控制累加和普通两步动力学。双目标结果的差值为百分点；五步终距列越小越好，最后一列是终距的相对下降百分比。不同任务用各自原始单位。不可把这些不同面板上的绝对正确率与上面的部署模型表直接相减。

""" + table(["任务","物理指标","动作累加","普通两步","累加相对两步（95% 区间）"],rgb)+r"""

**同一视觉模型的独立动作测试。** 沿用上表的训练轨迹、随机种子和全部拟合规则，在第二组八条实际执行过的动作上做双目标选择。测试前排除参与过训练图像特征估计、视觉读出拟合或原比较面板的起点。普通两步组与累加组使用同一训练所得的视觉坐标。区间仅表示这组固定动作下，按独立起点重抽的差异，不包含更换动作库及训练种子的不确定性。

""" + table(["任务","独立起点","合格比较","累加 (%)","普通两步 (%)","累加减两步（百分点）"],confirmation)+r"""

<details><summary>自由运动、坐标方向与来源判断的对照</summary>

累加律要求整个新坐标的位移都能由指令解释。为允许惯性和自主运动，另用同一部署模型从相同历史执行零指令，学习真实终点相对于无动作预测终点的坐标差。每个候选使用同一个无动作参考。表中依次比较该训练与固定起点训练、固定训练读出后在推理时只换参考点、同一坐标只投影原 LeWM，单位为百分点。

""" + table(["任务","自由运动参考对固定起点","只换推理参考点","自由运动参考对投影原预测"],refs)+r"""

用执行过的四条动作解正交配准，再在另外四条动作上测试。八选四全部枚举，每个参与物理目标切换的四元组只在一个留出子集计分。旋转精确保留所有候选间欧氏距离。训练对照把四个动作预测的对比矩阵作极分解，分别向预测中间状态传回动作响应的方向误差、形状误差或全部误差。两个种子、每组 32 次更新，只开放原 LeWM 最后一层。下表为双目标正确率差，单位为百分点。

""" + table(["任务","四条实测动作估旋转，相对仅平移","只监督方向对普通两步","只监督方向对监督全部误差"],orientation)+r"""

另一项试验交换两条轨迹的最近位移，检验哪条轨迹更能解释下一步实际变化。将每个候选的预测终点固定，计算变化时仍减去交换后的起点，就能在若干任务上取得很高的“来源正确率”。这个负对照揭示了减法本身带来的线索。最后一列把真实与预测中间状态的来源区分能力用作训练信号，比较双目标物理正确率。

""" + table(["任务","正常判断来源正确率 (%)","固定预测终点的负对照 (%)","来源监督对普通两步（百分点）"],source)+r"""

</details>

## 方法的学术位置

PLSM 已经指出视觉表示能让同一动作的效果过于依赖状态；Koopman 控制研究也已有在变换坐标中采用线性控制动力学的做法。端点逆动力学 JEPA 从起终状态解码动作。本次检验更具体的要求是共用一个状态函数，并让任意连续分段的读出相加后仍等于全段读出。固定控制重放和同坐标普通两步对照直接检验这个限制能否带来独立价值。现有结果不足以认定方法首创、达到顶会录用标准或优于 SADL。同预算全量从头训练仍未完成。[PLSM](https://proceedings.neurips.cc/paper_files/paper/2024/file/43ba0466af2b1ac76aa85d8fbec714e3-Paper-Conference.pdf) · [Koopman 控制](https://doi.org/10.1016/j.automatica.2018.03.046) · [端点逆动力学 JEPA](https://arxiv.org/abs/2610.07540) · [SADL](https://arxiv.org/abs/2611.21596)

[物理重放](training-study/action_frame_coordinates.py) · [坐标估计与跨动作检验](training-study/integrable_controls.py) · [部署模型训练对照](training-study/potential_jepa.py) · [LeWM 整网随机初始化](training-study/potential_joint_pixels.py) · [原图像小模型](training-study/visual_potential.py) · [无动作参考](training-study/relative_potential.py) · [动作响应方向](training-study/action_frame_train.py) · [轨迹来源对照](training-study/motion_origin.py)
"""


if __name__=="__main__":
    (HERE.parent/"LeWM-动作可累加坐标的训练检验.md").write_text(report(),encoding="utf8")
