"""Paired summaries for factual translation, branch-dependent correction, and their training controls."""
import numpy as np
from choice_report import HERE,TASKS,SEEDS,load,table,fmt,ratio,improvement,physical
from motion_train import choose


def relative(after,before):
    return fmt(improvement(np.asarray(after),np.asarray(before)))


def report():
    proxy,fit,real,synthetic,controls,posterior,post,pre,cold=[],[],[],[],[],[],[],[],[]
    for task,name in TASKS.items():
        oracle=load(f"anchor-oracle-{task}.json")
        a=oracle["scores"]
        take=lambda arm,key:np.asarray(a[arm]["1"][key])
        proxy.append([name,*[relative(take("logged",k),take("native",k)) for k in ("err","regret")],
                      relative(take("real","err"),take("native","err")),relative(take("mean","err"),take("native","err"))])
        before=oracle["before_fork"]
        for horizon in ("fork","common"):
            plain,shift,reference=(before[s+"_"+horizon]["1"] for s in ("rollout","grounded","real_prefix"))
            if horizon=="fork":
                np.testing.assert_allclose(shift["err"],reference["err"],rtol=1e-5,atol=1e-5)
            fit.append([name,"分叉" if horizon=="fork" else "再执行同一动作",relative(reference["err"],plain["err"]),
                        relative(shift["err"],reference["err"]),
                        relative(shift["regret"],reference["regret"]) if horizon=="common" else "—"])
        inv=load(f"branch-preimage-{task}.json")
        assert inv["ids"]==oracle["ids"] and len(set(inv["ids"]))==48
        for init,label in (("imagined","模型预测"),("observed","真实观测")):
            rec=inv["rows"][init+"_data"]
            m=rec["scores"]
            for h in ("fork","common"):
                s,b=m["transport_"+h],m["add_"+h]
                real.append([name,label,"分叉" if h=="fork" else "再执行同一动作",relative(s["effect"],b["effect"]),
                             relative(s["regret"],b["regret"]),relative(s["mse"],b["mse"])])
            controls.append([name,label,relative(rec["factual_after"],rec["factual_before"]),
                             relative(m["transport_fork"]["effect"],m["mispaired_fork"]["effect"]),
                             relative(m["transport_fork"]["effect"],m["wrong_state_fork"]["effect"])])
        rec=inv["rows"]["imagined_model"]
        synthetic.append([name,f"{np.mean(rec['alignment']):.3f}",relative(rec["factual_after"],rec["factual_before"]),
                          relative(rec["scores"]["transport_fork"]["effect"],rec["scores"]["add_fork"]["effect"])])
        bayes=load(f"branch-posterior-{task}.json")
        assert bayes["ids"]==oracle["ids"] and not set(bayes["ids"])&set(bayes["train"])
        model=bayes["rows"]["imagined_model"]
        assert max(model["known_prefix"]["model_target"])<1e-7
        for source,label in (("imagined_data","预测共享帧"),("observed_data","真实共享帧")):
            rr=bayes["rows"][source]
            q,b=rr["linear_prior"],rr["zero"]
            for h in ("fork","common"):
                posterior.append([name,label,"分叉" if h=="fork" else "再执行同一动作",str(bayes["rank"]),f"{100*bayes['coverage']:.1f}",
                                  relative(q[h]["effect"],b[h]["effect"]),relative(q[h]["regret"],b[h]["regret"]),
                                  relative(q[h]["effect"],rr["wrong_state"][h]["effect"])])
        training=load(f"prefix-anchor-{task}.json")
        comp=load(f"branch-anchor-{task}.json")
        assert training["ids"]==comp["ids"] and training["train"]==comp["train"] and training["ids"]["B"]==oracle["ids"]
        def group(p,arm):
            runs=p["arms"][arm]
            assert set(runs)==set(map(str,SEEDS))
            return [runs[str(s)] for s in SEEDS]
        def averaged(r,field,mode):
            def val(v):
                if mode=="after":
                    return v["anchor"]["scores"]["native"]["1"][field]
                return v["anchor"]["before_fork"]["rollout_common"]["1"][field]
            return np.mean([val(v) for v in r],0)
        for pack,stage,rows,names in ((training,"before",pre,("relative","grounded","shuffled","endpoint")),
                                      (comp,"after",post,("relative","wrong","absolute","double"))):
            baseline=group(pack,"two")
            for method in names:
                runs=group(pack,method)
                labels={"relative":"动作差","grounded":"实测终点加动作差","shuffled":"错配动作差","endpoint":"匹配两终点",
                        "wrong":"错配实测修正","absolute":"匹配两终点","double":"两倍两步权重"}
                rows.append([name,labels[method],*[relative(averaged(runs,k,stage),averaged(baseline,k,stage)) for k in ("err","regret")],
                             relative(physical(task,runs)["error"],physical(task,baseline)["error"])])
    outcomes=load("transition-physics-tworooms.json")
    variants={k:load(f"motion-pixel-tworooms-941-48-prefix-{k}.json") for k in ("two","relative","shuffled","grounded")}
    base=variants["two"]
    for key,title in (("two","普通两步"),("relative","动作差"),("shuffled","错配动作差"),("grounded","实测终点加动作差")):
        v=variants[key]
        assert all(base[k]==v[k] for k in ("train","test","plans")) and base["branch"]["ids"]==v["branch"]["ids"]
        assert len(set(v["train"]+v["test"]+v["plans"]))==153 and not set(v["train"])&set(v["branch"]["ids"])
        s=v["scores"]
        assert v["plans"]==outcomes["groups"]
        succ,err=[choose(s["cost"],np.array(outcomes[k]))[0] for k in ("success","error")]
        cold.append([title,f"{succ.sum():g}/57",f"{err.mean():.3f}",f"{np.mean(v['branch']['regret']):.3f}",
                     relative(v["branch"]["regret"],base["branch"]["regret"]),
                     f"{100*(1-sum(v['branch']['effect_error'])/sum(v['branch']['effect_energy'])):+.2f}"])
    doc=[
        "# LeWM 训练实验 · 一个实测动作能教会模型哪些备选动作的后果？",
        "将同一个实测误差加到所有备选动作的终点，会严格保留这些动作之间的当步差异。把修正推回先前状态后重算各动作，能够改变这种差异，但本轮训练与物理回放的收益随任务变化。TwoRoom 像素小实验中，旧动作差蒸馏在 57 个起点成功 16 次，普通两步成功 14 次；独立分支选择损失的配对区间跨零。本报告保留旧候选的对照，后续两条真实日志的实验见[动作交换与投影修正](LeWM-两条真实轨迹的动作交换实验.md)。",
        "## 训练规则",
        "真实中间状态为 $z$，模型写出的中间状态为 $p$。在相同的历史下，让同一个动作条件预测器分别回答日志动作 $a$ 和另一条训练轨迹中的动作 $b$。用观测端的动作差 $D_z=F(z,b)-F(z,a)$ 监督预测端的动作差 $D_p=F(p,b)-F(p,a)$。实际训练目标为原单步 MSE、日志动作的普通两步 MSE，以及 $\\|D_p-\\mathrm{sg}(D_z)\\|^2$。辅助梯度在一批终点预测上的范数匹配普通两步监督。只有四个原始视频帧和已有动作参与训练，测试沿用原模型。",
        "两个独立动作上的平方动作差误差的期望，等于两倍的动作条件读出误差方差（对固定历史，备选动作与日志动作同分布且独立时）。这条恒等式说明动作差训练针对误差随动作变化的那一部分；本实验日志动作依赖状态，跨轨迹抽得的备选动作未必服从同一条件分布，因此没有据此宣称估计量无偏。",
        "## 一次实测纠正能否迁移到其他动作",
        "四个任务各 48 个留出起点，共同前缀后分六条动作，再执行同一段后续动作。实际执行过的日志动作作为参照，评测完全剔除该分支。其余五条动作轮流提供独立目标，模型从剩下四条中选择。选择损失为比最佳可选动作多出的真实物理终点距离，单位为各任务的容差。动作差误差是预测与真实终点组分别去均值后的平方误差。所有区间按 48 个完整起点配对重抽 5000 次。正值表示误差或损失降低。",
        "给每个预测分支加同一个日志残差 $r_a=y_a-F(z,a)$ 时，任意两分支的当步差完全不变。下表考察将这种平移送过共同的下一动作之后，非线性读取能否带来收益。全分支真实帧、所有分支平均误差只用于诊断，训练不可见。",
        table(["任务","日志平移对原预测的动作差误差降幅%","选择损失降幅%","全分支真值的误差降幅%","全分支平均平移降幅%"],proxy),
        "另在分叉前将预测共享帧替换成真实共享帧，使所有动作重新预测。之后给整组再加日志残差。比较下一阶段时保持其余历史 token 真实，以隔离经分叉状态传递的效应。",
        table(["任务","评测位置","换回真实共享帧的动作差误差降幅%","再加日志平移的额外降幅%","再加平移的选择损失降幅%"],fit),
        "## 能否由一个实测终点反推分叉前的状态修正",
        "对日志动作求 $J_a^Tr_a$。沿此方向试探，用一次有限差分估计使日志误差最小的标量，步长上限取日志残差范数，仅依据日志动作在全步、半步、四分之一步、零步中选择。得到状态修正 $u$ 后重新计算每个备选动作，再平移剩余的日志误差，使日志动作的预测严格返回同一实测终点。与直接平移相比，一阶额外量为 $(J_b-J_a)u$。若两动作的局部状态导数相同，额外量一阶为零。试验只估计一个方向；它不求一般非线性逆，也不保证坐标变换不变性。",
        "下表仅打分五个未观测备选动作。直接平移和上游修正对参照动作有相同的最终预测。两种出发状态分别检验共享帧已预测、共享帧已准确观测的情形。",
        table(["任务","出发状态","打分时刻","上游修正对直接平移：动作差误差降幅%","选择损失降幅%","绝对终点 MSE 降幅%"],real),
        "前向选择按参照动作进行。以下第一列量出最后精确平移之前拟合参照的收益；后两列分别与错配备选动作的修正、错配上游状态方向（同范数）的对照比较。",
        table(["任务","出发状态","参照误差降幅%","正确动作分配对错配的误差降幅%","正确状态方向对错配的误差降幅%"],controls),
        "阳性机制检验将参照标签改为模型从已知真实共享帧得到的预测，这时参照偏差确实由一个已知的上游替换产生。打分仍使用未观测的模拟器真实终点。推回方向与已知共享状态误差的余弦仅用来解释。",
        table(["任务","方向余弦","参照误差降幅%","相对直接平移的真实动作差误差降幅%"],synthetic),
        "为检验单一梯度方向的限制，另从 112 条原训练轨迹估计上游误差的二阶矩，取解释 90% 能量所需的主方向、最多 32 个。用正负一个标准差的扰动计算日志动作的有限差分响应矩阵 $A$，用真实输入下的一步残差估计收缩后的终点噪声矩阵 $R$。拟合 $\\min_w\\|Aw-r_a\\|_{R^{-1}}^2+\\|w\\|^2$，回到上游状态重算各动作，再精确校准日志终点。这个计算借用线性状态估计的形式，实际模型的误差并未被证明服从高斯分布。下表的对照同样只知道一条日志结果。[Kalman 原文](https://doi.org/10.1115/1.3662552)",
        table(["任务","出发状态","打分时刻","方向数","训练误差能量覆盖%","对平移动作差误差降幅%","对平移选择损失降幅%","对错配状态方向误差降幅%"],posterior),
        "单一观测的识别限制有一个直接反例。设日志动作在上游方向 $v$ 上的导数 $J_a v=0$，另一动作却有 $J_b v\\ne0$，则正负两个上游偏移在日志动作上的一阶观测完全相同，对备选动作的预言却相反。因而从日志端点唯一迁移局部线性修正的必要条件是 $\\ker J_a\\subseteq\\ker J_b$。导数虽非零但响应小于观测噪声时，反推也可能不稳定。本实验没有把这一条件当成四个环境已证实的不可识别性结论。",
        "## 从真实数据训练",
        "每项 112 条训练轨迹，三个种子，同初始部署权重和小批次，微调最后一层 48 步。以下降幅均相对各自的普通两步训练。单独检验把观测端动作差错配给其他训练项、匹配两个绝对终点，以及用实测日志终点加模型动作差监督另一个动作。备选动作没有模拟器训练标签。五步物理误差使用另组已回放六计划的 57/22/57/57 个起点。",
        table(["任务","分叉前训练信号","共同后续动作的动作差误差降幅%","选择损失降幅%","独立五步物理误差降幅%"],pre),
        "另一组对照把实测修正放在分叉以后：只知道一条分支的真实终点，把日志残差平移给两个分支，匹配随后执行共同动作产生的差异。这里评价从真实共享前缀出发的滚动，故两表的相对值不作同样本直接相减。",
        table(["任务","分叉后训练信号","共同后续动作的动作差误差降幅%","选择损失降幅%","独立五步物理误差降幅%"],post),
        "## TwoRoom 从像素随机初始化",
        "原视觉编码器、动作编码器、预测器及 SIGReg 联合训练。种子 941，同样的 64 条训练轨迹、每批 8 个窗口和 48 次更新。在独立的 57 组五步计划上测量物理成功与终点误差，在新抽取的 48 条轨迹上重编码六个真实动作终点并测量选择损失。这里是小样本初期实验，尚未覆盖完整训练预算或在线规划。",
        table(["方法","物理成功数","五步物理误差","新轨迹选择损失","选择损失对两步降幅%","动作差解释率%"],cold),
        "## 与相关工作的关系",
        "Balestriero、LeCun 和 Varaku 于 2026 年 11 月 18 日提出用实际结果加预测动作差回答同扰动反事实，并给出短时物理条件下的近似依据。因此本实验不主张日志残差平移公式首创。上述分叉前训练规则检验这一动作差能否作为想象状态的监督；上游反推实验另检验动作相关的修正能否比平移更准确。PlaNet 的 latent overshooting 提供了多步一致性的先例。PhyLatent 也已用反事实动作分支检验和训练动作可区分性。[Counterfactual World Models](https://arxiv.org/abs/2611.24778) · [PlaNet](https://proceedings.mlr.press/v97/hafner19a.html) · [PhyLatent](https://arxiv.org/abs/2608.05720)",
        "复核见[校正与训练规则](training-study/branch_anchor.py)、[上游反推](training-study/branch_preimage.py)、[预测头实验](training-study/choice_boundary.py)、[像素实验](training-study/motion_pixels.py)和[配对统计](training-study/anchor_report.py)。"
    ]
    (HERE.parent/"LeWM-单次观测与动作差训练实验.md").write_text("\n\n".join(doc)+"\n",encoding="utf-8")


if __name__=="__main__":
    report()
