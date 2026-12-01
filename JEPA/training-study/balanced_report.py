"""Summarize same-menu interventions and single-observation calibration on LeWM."""
import numpy as np
from choice_report import HERE,TASKS,SEEDS,fmt,ratio,improvement,load,table


def report():
    timing,trial,assignment,check,training=[],[],[],[],[]
    files=[]
    for task,name in TASKS.items():
        d=load(f"balanced-response-{task}.json")
        test=load(f"contrast-interval-{task}.json")
        assert d["ids"]==test["ids"]["primary"]
        runs=[d["splits"][str(s)] for s in SEEDS]
        bounds=[test["splits"][str(s)] for s in SEEDS]
        for x,y in zip(runs,bounds):
            assert x["fit"]==y["fit"] and x["cal"]==y["cal"]
            assert len(set(x["fit"]+x["cal"]+d["ids"]))==160
            p=x["powers"]
            np.testing.assert_allclose(sum(p["dot"]),p["common"]+p["varying"])
        triple=lambda v:" / ".join(f"{z:+.2f}" for z in v)
        step=lambda k:triple([x["steps"][k] for x in runs])
        timing.append([name,step("log"),step("single"),step("same_starts_factual"),step("pooled_menu"),step("actual_menu")])
        assignment.append([name,*[f"[{x['randomized'][0]:+.2f}, {x['randomized'][2]:+.2f}]" for x in runs],
            triple([x["powers"]["varying"]/sum(x["powers"]["den"]) for x in runs])])
        def per(arm,*path):
            def get(x):
                row=x["arms"][arm]
                for key in path:
                    row=row[key]
                return row
            return np.asarray([get(x) for x in runs])
        def compare(k,b,metric):
            return fmt(improvement(per(k,"natural",*metric),per(b,"natural",*metric)))
        effect=("imagined","effect_error")
        trial.append([name,compare("single","none",effect),compare("single","log",effect),compare("centered","log",effect),
                      compare("single","log",("imagined","regret")),compare("single","log",("plan_error",))])
        for tag in test["ids"]:
            rows=[r["tests"][tag] for r in bounds]
            data=lambda k:np.array([r[k] for r in rows])
            active=data("accepted")
            same=data("active_correct").sum()/max(1,active.sum())
            check.append([name+(" 复验" if tag=="repeat" else ""),str(active.shape[1]),
                f"{100*data('covered').mean():.1f}%",f"{100*active.mean():.1f}%",f"{100*same:.1f}%",
                fmt(ratio(data("interval_gain").mean(0),data("baseline").mean(0)))])
        score=lambda arm:np.array([r["arms"][arm]["imagined"]["effect_error"] for r in bounds])
        training.append([name,*[fmt(improvement(score("interval"),score(k))) for k in ("ordinary","point_matched","swapped_width_matched")]])
        files.extend([f"[{name} 同动作回放](training-study/shared-actions-primary-{task}.npz)",f"[{name} 更新](training-study/balanced-response-{task}.json)",
                      f"[{name} 区间](training-study/contrast-interval-{task}.json)"])
    doc=[
        "# LeWM · 不同起点使用同一组动作时，能否从原日志判断训练更新的方向？",
        "## 设计",
        "Reacher、PushT、OGBench-Cube、TwoRoom 各取 48 个留出起点。每个起点先执行自己的相同真实前缀，再执行原动作以及八条备选动作。每个任务的八条指令从已有训练日志抽取，在所有起点完全相同。九路终点均由原模拟器执行并重新编码，共 1,728 条分支，其中 192 条原动作端点及其视觉前缀已逐项与旧实验核对。训练仅使用原日志。",
        "每任务 112 条原日志按三种方式分成 80 条拟合、32 条校准；同一组 48 个起点反复用于这些训练划分。冻结部署模型，沿上一轮由动作与事实终点残差的矩条件确定的最后一层更新 D，核对旧步长重现。诊断固定中间状态，实际更新后重算中间状态与所有预测。",
        "## 同一个起点内估计更新效果",
        r"记 v 为候选更新使一个动作的终点预测移动的向量，r 为真实终点减去原预测。在每个起点内分别给 v 和 r 减去八个动作的均值，得到 v′ 和 r′。最优线性步长等于所有内积〈v′, r′〉之和除以所有 ‖v′‖² 之和。若每个起点均匀随机地开放一个动作的真实结果，八倍的单标签内积〈v′, r〉之和是分子的无偏估计，分母只用模型预测。这要求有标签动作与菜单分布一致。以日志动作代替这个随机动作是一次经验近似。",
        "下面各格为三个训练划分的步长。日志分开列出此前使用的矩条件，以及在各自起点先对八动作的预测位移居中、用唯一日志结果打分的估计。第三列估计在测试起点做，但仍只开放该起点的日志动作结果。最后两列使用全部八动作真值，先跨起点平均同一动作的响应再拟合，与先在每个起点计算内积再汇总形成对照。",
        table(["任务","原日志矩条件","校准日志逐起点","测试起点只开放日志结果","八动作先跨起点平均","八动作真实最优"],timing),
        "用固定菜单真实结果做 2,000 次重抽，每个起点独立且等概率地选择一个结果作为唯一标签。下表前三列是每次 48 个起点估出的整体步长的 2.5% 和 97.5% 分位数，反映单标签随机分配本身的噪声。末列将真实步长的分子拆成跨起点均值与起点特有的剩余项，报告剩余项除以真实分母后的贡献。两种最优步长分别使用自己的分母，不能直接相减得到该贡献。",
        table(["任务","划分 117 随机区间","划分 941 随机区间","划分 2027 随机区间","起点特有项贡献"],assignment),
        "## 实际更新及物理结果",
        "将仅从校准日志估计的步长截在 [−1,1]，应用到最后一层，沿完整模型重新递推。另用校准残差扣除由其他轨迹估计的历史公共项作对照。以下使用独立于固定八动作菜单的原六动作留出回放，起点相同，另有五步任务计划。所有百分数为配对误差降幅，先平均三个训练划分，再按起点重抽 5,000 次。置信区间不含训练划分不确定性。",
        table(["任务","逐起点对部署模型六动作误差降幅%","对原矩条件%","扣公共残差后对原矩条件%","物理选择损失对原矩条件%","五步物理误差对原矩条件%"],trial),
        "## 两条轨迹能约束多大的动作修正",
        "另一种训练信号使用配对日志。对两个相近的起点，各执行自己的原动作时的终点残差之差，同时含有动作变化和起点变化两项。在同一方向上将观察到的差投影为 q。如果起点变化的投影绝对值不超过 w，则真实的动作修正位于 [q−w,q+w]。区间中离零最近的数 c 可作为保守更新。对区间内任意真实修正 t，平方误差的改进至少为 c²。这一保证以区间覆盖为前提。",
        "用独立校准轨迹中历史相近且命令最相似的日志对，估计每单位历史距离的残差变化，取在待测方向上投影绝对值的 90% 分位数定宽。它是经验尺度。用两边起点各自真正执行两种动作的 2×2 回放检验覆盖。每对两个起点构成统计单位，激活指区间不含零。最后一列是把该局部修正直接加到预测动作差上后的真实误差降幅。",
        table(["任务","独立起点对","覆盖","激活","激活时符号正确","动作差误差降幅%"],check),
        "在原日志上先做事实两步输出层拟合，再沿预测的动作差方向学习区间给出的额外修正。与无额外修正、额外更新范数相同的点标签和错配区间宽度作比较。模拟器结果只用于评价。",
        table(["任务","六动作误差对事实更新降幅%","对点标签（等范数）%","对错配宽度（等范数）%"],training),
        "区间控制匹配偏差在统计学中有先例，反事实 JEPA 也已经研究事实结果与动作差的组合。本实验研究的是仅有原日志时，能否为共享参数更新选择在新起点、真实动作分叉上仍然有效的方向。[Armstrong 与 Kolesár](https://arxiv.org/abs/1712.04594) · [Counterfactual World Models](https://arxiv.org/abs/2611.24778)",
        "[固定动作回放](training-study/choice_branches.py) · [更新实验](training-study/balanced_response.py) · [区间实验](training-study/contrast_interval.py) · [统计复核](training-study/balanced_report.py)",
        " · ".join(files),
    ]
    archive_rows,order_rows,comparisons=[],[],[]
    for task,name in TASKS.items():
        pair=load(f"response-source-{task}.json")
        sources=pair["paired_inputs"]
        rr=[pair["splits"][str(s)] for s in SEEDS]
        def steps(k):
            return triple([sum(r["modes"][k]["dot"])/sum(r["modes"][k]["den"]) for r in rr])
        archive_rows.append([name,f"{sources['target_mse']:.5f}",f"{sources['motion']:.3f}",
            *[steps(k) for k in ("archive_archive","archive_replay","replay_archive","replay_replay")]])
    for tag in ("primary","external"):
        record=load(f"appearance-order-{tag}.json")
        row=[str(len(record["ids"]))]
        for src in ("raw","aligned"):
            arms=record["arms"][src]
            row.extend(fmt(improvement(np.asarray(arms["real"][k]),np.asarray(arms["imagined"][k]))) for k in ("endpoint","order"))
        order_rows.append(row)
    confirm=load("appearance-confirmation-reacher.json")
    paired=load("balanced-response-aligned-reacher.json")
    raw=load("action-moment-reacher.json")
    def vals(tag,arm,metric):
        if arm=="base":
            return np.array(confirm["base"][tag][metric])
        return np.array([confirm["splits"][str(seed)]["arms"][arm][tag][metric] for seed in SEEDS])
    for tag,name in (("natural","原六动作"),("primary","同八动作"),("external","复验同八动作")):
        assert not set(confirm["ids"][tag])&set(confirm["splits"][str(SEEDS[0])]["fit"])
        vs=lambda arm,metric:fmt(improvement(vals(tag,"single",metric),vals(tag,arm,metric)))
        comparisons.append([name,str(len(confirm["ids"][tag])),*[vs(k,"effect") for k in ("base","old","factual","factual_matched","conditional")],
                            vs("base","regret")])
    slopes=[]
    for seed in SEEDS:
        s=str(seed)
        b=paired["splits"][s]["steps"]
        old=raw["splits"][s]["arms"]["moment"]["tests"]["primary"]
        slopes.append([s,f"{b['log']:+.2f}",f"{sum(old['dot'])/sum(old['movement']):+.2f}",f"{b['actual_natural']:+.2f}",f"{b['actual_menu']:+.2f}"])
    pixels=load("reacher-render-pairs.json")
    bridge=load("response-source-aligned-reacher.json")
    assert not set(pixels["fit"])&set(confirm["ids"]["external"]+confirm["ids"]["primary"])
    doc[1:1]=[
        "**结论。** Reacher 的日志给出了正确的更新符号，原回放外观足以造成之前报告的三次反号。校正后，候选方法在 43 个独立起点的同八动作误差比部署模型低 5.32%，同等参数更新范数的事实拟合对照低 14.88%。候选方法的物理选动作收益区间跨零。另一个训练矛盾仍可复现：改用真实中间帧后终点 MSE 降低，动作顺序差误差升高。普通事实更新应保留为后续方法的主要对照。",
        "## 首要修订 · Reacher 的视觉外观改变了步长符号",
        "过去把日志建议的正步长与重渲染分叉的负步长比较，认为日志三次把动作更新方向判反。这里固定同一真实起点、动作、输出层更新与评估公式，独立替换历史图像和目标帧的来源。Reacher 的档案与重渲染在同一物理轨迹上就会给出相反符号。下表四列依次指定历史来源与结果帧来源，步长均从同一起点的唯一事实结果估计。",
        table(["任务","结果帧两来源 MSE","档案相邻帧位移 MSE","档案＋档案","档案＋回放","回放＋档案","回放＋回放"],archive_rows),
        f"Reacher 用另外 24 条原轨迹各 6 帧，固定每个像素每个颜色通道的中位差。把这个固定差值加到其余回放帧，并裁剪到合法 RGB 范围。测试时无需知道备选动作终点的档案图像。48 条留出轨迹、每条六帧的像素平均绝对差从 {np.mean(pixels['mae']):.3f} 降到 {np.mean(pixels['corrected_mae']):.3f}（0–255）。实测结果帧的潜变量 MSE 从 0.21442 降到 {bridge['paired_inputs']['target_mse']:.5f}。原始和校正的候选动作与模拟器物理距离逐项相同。[像素对照图](training-study/reacher-render-pairs.png) · [校准实现](training-study/reacher_render_pair.py)",
        table(["训练划分","原日志建议","原六动作回放最优","外观校正后六动作最优","外观校正后同八动作最优"],slopes),
        "重新核对另一个独立命题，把预测中间状态替换为真实中间帧后，终点 MSE 与两动作顺序差误差如何变化。表中正数表示误差下降。复验起点与主样本无重叠，另外剔除了参与外观校准的五个起点。此前 57.11% 是完整 48 个复验起点的顺序误差增幅，表中统一采用同一批 43 个起点做前后配对。",
        table(["起点数","原外观终点误差降幅%","原外观顺序误差降幅%","校正后终点误差降幅%","校正后顺序误差降幅%"],order_rows),
        "校正外观后，重测仅从日志估计的逐起点更新，训练用的 80＋32 条轨迹与权重都不做改动。额外用同一数据的事实两步输出层岭回归（含参数范数匹配版）和扣除可由历史预测成分后的岭回归作为对照。八动作测试只纳入各起点共用的八条指令。六动作保留日志动作及五条不同的备选。各列均计算逐起点方法相对于列名对照的误差降幅，置信区间按起点配对。",
        table(["Reacher 面板","起点","六或八动作误差对原模型%","对原矩条件%","对事实岭回归%","对等范数事实更新%","对条件岭回归%","物理选择损失对原模型%"],comparisons),
        "[校正后的独立起点复验](training-study/appearance-confirmation-reacher.json) · [复验训练代码](training-study/aligned_confirmation.py) · [动作顺序配对审计](training-study/appearance_order.py)",
        "**下面的四任务对照使用初始模拟器外观。** Reacher 的方法判断以上述校正表为准。",
    ]
    (HERE.parent/"LeWM-固定动作与起点条件训练实验.md").write_text("\n\n".join(doc)+"\n",encoding="utf-8")


if __name__=="__main__":
    report()
