"""Report separately on physical propagation, matched initialization, and independent pixel training."""
import numpy as np
from choice_report import HERE,TASKS,load,table,fmt,improvement,ratio
from motion_train import choose


def mean(a):
    return f"{np.mean(a):.3f}"


def run():
    mechanism,action,transport,cross,late,cold,actual,linear=[],[],[],[],[],[],[],[]
    for task,name in TASKS.items():
        def record(seed,steps,arm):
            return load(f"motion-{task}-{seed}-{steps}-{arm}.json")
        trained=load(f"motion-deployed-{task}.json")
        source=load(f"motion-source-{task}.json")
        phy=load(f"motion-native-follow-{task}.json")
        assert source["ids"]==phy["ids"]==trained["ids"] and len(set(phy["ids"]))==48
        def exp_gain(e,base):
            return 100*(1-np.sum(e)/np.sum(base))
        gt=phy["target_energy"]
        transport.append([name,mean(np.asarray(phy["copy_error"]).sum()/np.sum(gt)),
                          mean(np.asarray(phy["forecast_error"]).sum()/np.sum(gt)),
                          fmt(improvement(np.array(phy["forecast_error"]),np.array(phy["copy_error"]))),
                          mean(phy["copy_regret"]),mean(phy["forecast_regret"])])
        np.testing.assert_allclose(source["scores"]["real_matched"]["error"],phy["forecast_error"],rtol=2e-4,atol=2e-5)
        real,pred=(source["scores"][k] for k in ("real_matched","predicted_matched"))
        cross.append([name,*[f"{exp_gain(source['scores'][k]['error'],gt):.1f}" for k in
                             ("real_matched","predicted_matched","real_state_only","real_action_history_only")],
                      fmt(ratio(np.array(pred["error"])-real["error"],gt)),
                      fmt(improvement(np.array(real["regret"]),np.array(pred["regret"])))])
        info=[record(117,48,arm)["initial"] for arm in ("live","frozen","zero_head")]
        assert all(q["copy_max"]==0 for q in info) and info[2]["gate_grad"]==0
        assert info[0]["readout_grad"]<1e-5 and info[0]["gate_grad"]>1e-4
        mechanism.append([name,*[f"{q['gate_grad']:.4f} / {q['readout_grad']:.2g}" for q in info]])
        def group(arm):
            packs=[record(117,48,arm),record(941,96,arm),record(2027,48,arm+"_follow")]
            assert all(p["ids"]==phy["ids"] and p["train"]==packs[0]["train"] for p in packs)
            return [p["scores"]["48"] for p in packs]
        def vec(records,key):
            if key=="effect":
                return np.mean([p["observed"]["effect_error"] for p in records],0)
            if key=="regret":
                return np.mean([p["imagined"]["regret"] for p in records],0)
            return np.mean([p[key] for p in records],0)
        groups={k:group(k) for k in ("live","frozen","zero_head","native_two")}
        e=groups["live"][0]["observed"]["effect_energy"]
        native=trained["scores"]["observed"]
        early=[exp_gain(vec(q,"effect"),e) for q in groups.values()]
        action.append([name,*[f"{n:.3f}" for n in early],f"{exp_gain(native['effect_error'],native['effect_energy']):.1f}",
                       fmt(ratio(vec(groups["frozen"],"effect")-vec(groups["live"],"effect"),e)),
                       fmt(improvement(vec(groups["live"],"regret"),vec(groups["frozen"],"regret")))])
        for mode in ("live","frozen","zero_head","native_two"):
            v=record(941,96,mode)["scores"]["96"]
            r=v["observed"]
            p,t,c=sum(r["response_energy"]),sum(r["effect_energy"]),sum(r["cross"])
            follow=record(2027,48,mode+"_follow")["follow"]
            label={"live":"共享读出差分","frozen":"冻结参考参数","zero_head":"零读出残差","native_two":"普通两步"}[mode]
            late.append([name,label,f"{exp_gain(r['effect_error'],r['effect_energy']):+.2f}",f"{np.sqrt(p/t):.3f}",
                         f"{c/np.sqrt(p*t):.3f}" if p*t>0 else "—",f"{exp_gain(follow['forecast_error'],follow['copy_error']):+.2f}"])
        simple=load(f"motion-linear-{task}.json")
        kernel=load(f"motion-kernel-{task}.json")
        linear.append([name,*[f"{exp_gain(simple['arms'][k]['observed']['effect_error'],e):+.2f}" for k in ("mean","action","wrong")],
                       *[f"{exp_gain(kernel['arms'][k]['scores']['observed']['effect_error'],e):+.2f}" for k in ("additive","interaction")]])
    control=load("transition-physics-tworooms.json")
    old=load("choice-pixels-tworooms-117-48.json")
    def scores(plans,v):
        assert plans==control["groups"]
        return [choose(v["cost"],np.array(control[k]))[0] for k in ("success","error")]
    for mode,title in (("one","原单步"),("two","普通两步"),("residual","普通残差"),("zero_head","零读出残差"),
                       ("frozen","冻结参考参数"),("live","共享读出差分")):
        d=old if mode in ("one","two") else load(f"choice-pixels-{mode}-tworooms-117-48.json")
        assert d["train"]==old["train"] and d["test"]==old["test"]
        v=d["runs"][mode]
        success,error=scores(d["plans"],v)
        cold.append([title,f"{sum(success):.1f}/57",mean(error),f"{sum(v['mse'])/sum(v['copy']):.2f}",f"{v['rank']:.1f}"])
    for mode,title in (("native","原单步"),("live","共享读出差分"),("live_next","只冻结后帧标签"),("live_ro","冻结整段位移标签"),
                       ("zero_ro","零读出＋冻定位移"),("frozen_ro","冻结参考参数＋冻定位移")):
        d=load(f"motion-pixel-tworooms-941-48-{mode}.json")
        r=d["branch"]
        assert not set(r["ids"])&set(d["train"]) and min(r["ids"])>=1024 and len(r["ids"])==48
        success,error=scores(d["plans"],d["scores"])
        actual.append([title,f"{sum(success):.1f}/57",mean(error),mean(r["regret"]),mean(r["true_images_regret"]),
                       f"{exp_gain(r['effect_error'],r['effect_energy']):+.2f}",f"{sum(r['effect_energy'])/(6*sum(r['state_energy'])):.4f}"])
    doc=[
        "# LeWM 方法实验 · 从相同预测出发，哪条路径先学会动作后果？",
        "**结论。** 在相同初始预测下，改变读出结构可以决定第一批梯度是否进入动作门控。四项任务的随机动力学训练验证了这个机制。它在短训中捕获的真实动作差异仍少，延长训练也没有显示持续的跨任务优势。在 TwoRoom 的像素训练和物理选择上，现有结果不足以支持把该读出定为主算法。",
        "**对原问题的推进。** 让状态误差少传播，与让真实状态差异正确传播，是两个不同的训练要求。此次在同一物理起点产生六个真实中间状态，给它们施加相同的后续动作，用实际终点核对部署模型应该保留多少差异。该检验直接测量可达状态之间的变化；对预测产生的离开真实轨迹的误差，只能通过额外干预另作判断。",
        "把预测中间帧换回真实中间帧后，Reacher、PushT、Cube、TwoRoom 的后继分支差异解释率分别提高 6.82、9.78、24.43、1.15 个百分点；四项配对区间均高于零。对应的真实动作选择损失在前三项降低，在 TwoRoom 的改变量接近零。故这组数据支持四项任务都有可测的传播误差，实际动作选择受损程度随任务而变。",
        "## 方法和可反驳的预测",
        "原 LeWM 的动作条件 Transformer 采用零初始化的残差门控。设 $b$ 为输入潜变量经过位置编码、输入投影、终端归一化和输出投影之后的状态，$h$ 为同一输入实际通过动作条件层之后的状态。共享原有读出 $D$，定义 $F(z,a)=z+D(h)-D(b)$。主干前向一次；额外开销是对参考状态作一次读出。动作可以产生运动，环境也可以有被写入动态层的被动漂移。预测器与规划器沿用同一输入输出格式。",
        "门控全部关闭时 $h=b$，预测逐元素等于当前状态。此时改变读出的参数不能改变预测，改变动作门控一般可以。普通零输出残差头也预测当前状态，但最后一层权重全零会让第一次反传到门控的梯度为零。比较两者可以单独检验相同起点预测下的学习路径。更强的对照用冻结的初始读出、位置和归一化参数计算参考量；它同样允许立即更新门控，也允许立即更新读出。该冻结对照保留 BatchNorm 的常规运行统计。候选的 BatchNorm 对成对输入共享统计，所以两者也存在归一化梯度差异。",
        "令 $v=h-b$。在可微区域，$J_F-I=[J_D(b+v)-J_D(b)]J_b+J_D(b+v)J_v$。如果 $J_D$ 的 Lipschitz 常数为 $L$，第一项范数至多为 $L\\|v\\|\\|J_b\\|$。这说明动力学更新很小时，读出在基准状态上的变化会相消；第二项仍能传递真实动力学的方向差异。该恒等式以固定历史和评测模式为条件，不能保证更好的规划成绩。",
        "## 先用真实后继检验传播是否有物理依据",
        "每项任务取 48 个留出起点。先执行两段共享动作，再分六条真实动作到达六个中间状态；从六个状态分别执行完全相同的下一段动作，每段为五个底层动作。复核分叉第一段的渲染编码和物理终点与已记录面板一致。分别用每个起点的六分支均值作中心。基线直接沿用中间状态之间的差异，部署模型预测共同动作执行后的终点差异。前两列是误差占真实终点分支差异能量的比，越小越好。选择损失是用其中一个实际终点作目标，从其余五个动作中选一个，比能选到的最佳动作多出的物理距离，单位为任务容差。",
        table(["任务","沿用差异","部署模型","部署相对沿用的误差降幅%","沿用的选择损失","部署的选择损失"],transport),
        "在同一面板上，另将前一步真实中间状态与前一步动作历史作六乘六交叉查询，最终执行的动作相同。按行或列平均，检验分别只保留状态差异或只保留动作历史差异时，模型读出了多少真实终点差异。交叉输入中存在物理上不匹配的组合，这两列用于诊断模型读取的信息；各部分不具有可加性。预测中间帧一列用部署模型先预测一次真实分叉的后继，然后继续预测共同动作。",
        table(["任务","真实中间帧解释率%","预测中间帧解释率%","只保留状态差异%","只保留动作历史差异%",
               "换回真实帧的解释率增量（百分点）","换回真实帧的物理选择损失降幅%"],cross),
        "## 在相同数据和更新数下从随机动力学开始",
        "固定各任务的部署视觉编码器，从头训练原六层动力学、动作编码器和预测读出。每项使用 112 条训练轨迹，每批 16 个四帧窗口，原单步平方误差、AdamW 和裁剪。普通两步对照额外反传下一步预测。三种方法在初始化时都精确复制当前编码。下表是种子 117 的首批动作调制参数梯度范数 / 读出梯度范数。共享读出在浮点数下的抵消残差小于 $10^{-5}$。",
        table(["任务","共享读出差分","冻结参考参数","零读出残差"],mechanism),
        "在实际六个备选动作上，按同一起点去掉共同终点偏移后，计算可解释的真实动作差异能量比例，即 $1-\\sum\\|\\hat d-d\\|^2/\\sum\\|d\\|^2$。恒定输出解释率为零，负值表示比忽略动作更差。初始动力学不同于从头训练全部视觉层。下表为三个种子 117、941、2027 分别更新 48 步后的平均；先按起点平均种子，再按整个起点配对重抽 5000 次。选择损失在预测中间帧上评估。区间未校正多重比较，部署结果来自发布权重。",
        table(["任务","共享差分%","冻结参考%","零读出%","普通两步%","原部署%","共享减冻结（百分点）","共享较冻结选择损失降幅%"],action),
        "下表中，种子 941 训练 96 步，用同一真实状态下的六个动作评估。相对幅度为预测变化与真实变化能量比的平方根，夹角余弦按所有起点的内积汇总。最后一列是另一种子 2027 训练 48 步后，前述共同后续动作实验中，相比直接沿用中间状态差异的误差降幅（%）。这组指标能区别响应变大、方向更准，以及是否学会传播真实状态差异。",
        table(["任务","读出","动作差异解释率%","相对幅度","夹角余弦","共同后续动作对复制降幅%"],late),
        "额外用训练集闭式拟合“当前状态＋平均位移＋线性动作效应”，再把训练动作按轨迹错配。也检验按状态和动作相似度插值的核回归，以及加入二者乘积的状态依赖动作回归。核宽由训练样本中位距离确定，岭系数仅在训练数据内部的 24 条轨迹上选，再用全部 112 条训练轨迹重拟合。表内均为同一起点的动作差异解释率。",
        table(["任务","仅平均位移%","真实动作回归%","错配回归%","核相加%","含状态与动作交互%"],linear),
        "## TwoRoom 原像素端到端",
        "从原版随机视觉编码器、动作编码器、预测器出发，以 SIGReg 系数 0.09 训练 48 步。64 条训练、32 条验证轨迹和 57 个六计划选择起点互不重叠。第一组用种子 117。五步 MSE 除以同一模型直接复制初始编码的误差。不同表示的 MSE 量纲不同；有效秩也不能单独判定能否选对动作。成功数采用并列最低成本时均分的期望值。",
        table(["方法","实际成功","终点误差","MSE / 复制","编码有效秩"],cold),
        "第二组用同一训练划分及另一个种子 941，另在 48 条未参与训练的原数据轨迹上，重新编码原模拟器实际执行六条动作产生的像素。只冻结后帧标签使用 $\\|p-\\mathrm{sg}(y)\\|^2$；冻结整段位移标签使用 $\\|(p-z)-\\mathrm{sg}(y-z)\\|^2$，使真实前后帧之间的差不能直接通过标签分支缩小。三种位移标签规则保留相同 SIGReg。六动作间真实分支方差与起点间状态方差之比描述表示是否仍有动作分辨率。真实图像选择损失直接送入实际终点图像，跳过动力学。",
        table(["方法","实际成功","终点误差","新起点选择损失","真实图像选择损失","新起点动作解释率%","分支/起点方差"],actual),
        "## 原创性边界与复核",
        "DiT 已使用零初始化动作之外的条件调制门控。Chizat 等已研究过减去初始输出后仍保留参数梯度的中心化网络。Delta-JEPA 用观测潜变量的前后差重构已执行动作。本次具体检验共享读出在同一网络的零层路径和实际动力学路径之间取差，保留原 LeWM 的规划入口、模型宽度和原始视频数据。现有结果与文献比较均不足以给出顶会排名。[DiT](https://arxiv.org/abs/2212.09748) · [中心化网络](https://papers.neurips.cc/paper/8559-on-lazy-training-in-differentiable-programming.pdf) · [Delta-JEPA](https://arxiv.org/abs/2606.31232)",
        "复核见[预测结构](training-study/motion_predictor.py)、[随机动力学训练](training-study/motion_train.py)、[共同后续动作](training-study/motion_follow.py)、[原图像训练](training-study/motion_pixels.py)与[配对汇总](training-study/motion_report.py)。"
    ]
    (HERE.parent/"LeWM-真实差异传播与共享读出实验.md").write_text("\n\n".join(doc)+"\n",encoding="utf-8")


if __name__=="__main__":
    run()
