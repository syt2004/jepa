"""Update the methods note with the same-origin, compute-matched and random-init pilots."""
import numpy as np
from update_report import HERE, TASKS, SEEDS, load, get_rows, improvement


def fmt(x, precision=1):
    return f"{x[0]:+.{precision}f}% [{x[1]:+.{precision}f}, {x[2]:+.{precision}f}]"


def report():
    mechanism, speed, timing, cold, seeds, swap = [], [], [], [], [], []
    for task,name in TASKS.items():
        step_data=load(f"step-transfer-{task}.json")
        audit=step_data["summary"]
        held_one=lambda arm:np.array([r["test"][arm]["one"] for r in step_data["checks"]])
        mech = ["writer_only","actual_shared","vs_shuffled","joint_vs_writer"]
        mechanism.append("| "+name+" | "+fmt(improvement(held_one("writer"),held_one("adam")),2)+" | "+" | ".join(fmt(audit[k],2) for k in mech)+" |")
        bench = load(f"batch-equivalence-{task}.json")["summary"]
        trial = load(f"batch-budget-{task}.json")
        rows = trial["results"]
        scores = {k:v.mean(1) for k,v in get_rows(rows).items()}
        ratio = bench["reference"]/bench["batch"]
        steps = [int(np.median([r["steps"] for r in rows[k]])) for k in ("equal","two_step")]
        speed.append(f"| {name} | {1000*bench['reference']:.2f} ms | {1000*bench['batch']:.2f} ms | {ratio:.2f}× | {steps[0]} / {steps[1]} |")
        timing.append("| "+name+" | "+" | ".join(fmt(improvement(scores["equal"],scores[k])) for k in ("mse","two_step","shuffled"))+" |")
        data = load(f"cold-dynamics-{task}.json")
        assert data["ids"] == trial["ids"] and data["train_ids"]==trial["train"]
        mats = {k:v.mean(1) for k,v in get_rows(data["arms"]).items()}
        for i,seed in enumerate(SEEDS):
            ref = data["arms"]["mse"][i]
            assert all(np.array_equal(ref["start"],r[i]["start"]) for r in data["arms"].values())
        metrics = [improvement(mats["equal"],mats[k]) for k in ("mse","two_step","shuffled")]
        seconds = [np.median([r["seconds"] for r in data["arms"][k]]) for k in ("equal","two_step")]
        cold.append("| "+name+" | "+" | ".join(fmt(val,2) for val in metrics)+f" | {seconds[0]:.2f} / {seconds[1]:.2f} |")
        ds = 100*(1-mats["equal"].mean(1)/mats["two_step"].mean(1))
        seeds.append("| "+name+" | "+" | ".join(f"{v:+.2f}%" for v in ds)+" |")
        if (HERE/f"teacher-swap-{task}.json").exists():
            teacher = load(f"teacher-swap-{task}.json")
            if len(teacher["arms"]["equal"])==3:
                assert teacher["ids"]==data["ids"] and teacher["train_ids"]==data["train_ids"]
                tm = {k:v.mean(1) for k,v in get_rows(teacher["arms"]).items()}
                for i in range(len(SEEDS)):
                    assert np.array_equal(teacher["arms"]["equal"][i]["start"],data["arms"]["equal"][i]["start"])
                vals = [improvement(tm["equal"],v) for v in (mats["equal"],tm["shuffled"],mats["mse"],mats["two_step"])]
                swap.append("| "+name+" | "+" | ".join(fmt(val,2) for val in vals)+" |")
    section = r"""
## 后续验证：把选中的更新真正执行一次

在普通一步 AdamW 的训练轨迹上固定第 1、6、12、24、48、72 步，每个任务 3 个种子，共 18 个优化器状态。从每个状态分别执行各候选更新；下一次检查仍从普通 AdamW 的轨迹出发。冻结读取分支时测的是「上一步写出的变化会传播多少」；共享头也更新时测的是部署模型实际会怎样变化。比较的是一次更新后的真实下一帧误差。各任务均用 80 条未参与本轮更新的轨迹，每条先平均三个窗口，再配对重采样轨迹。区间以本实验的初始化和训练批次为条件。

| 任务 | 留出轨迹一步误差，对 AdamW | 冻结读取头的下一帧，对 AdamW | 共享头实际更新的下一帧，对 AdamW | 共享头实际更新，对打乱对应 | 将读取端也计入选方向的梯度，相对原选法 |
|---|---:|---:|---:|---:|---:|
MECHANISM

四个任务各 18 次，选中更新在各自选方向的批次上均降低了冻结读取端的实际下一帧误差。独立轨迹上，真实下一帧比打乱监督更有用的区间在 Reacher、PushT、TwoRoom 高于零。Cube 的错配对照几乎完全追平。额外计算读取端梯度的收益在不同任务上方向不同。[同起点实验](training-study/step_transfer.py)

精确等损失只约束当前训练批次的均值，留出轨迹的一步误差仍可能改变。Reacher 有一个有区分力的结果：留出的一步误差与 AdamW 相差约 0.002%，区间跨零，实际共享头的下一帧误差却降低了 1.02%。Cube 的一步和下一帧均有改善，单靠该任务难以分清两者。

### 同一个更新的计算成本

把当前一步梯度和未来梯度写成「输出残差 × 特征转置」。先计算批内特征的 Gram 矩阵，在批次维度求两个候选方向引起的预测变化，解同一个二维约束问题，最后才还原为参数更新。四任务 72 次实测，两种实现的更新向量相对差均小于 \(2.1\times10^{-7}\)。下表的时间只计求解器；最后一列是完整 2 秒 CPU 训练循环的更新数中位数，包含运行预测器与反传。[批内求解器](training-study/batch_ellipse.py)

| 任务 | 原求解器 | 批内求解器 | 求解器加速 | 本方法 / 普通两步的更新数 |
|---|---:|---:|---:|---:|
SPEED

同一批 80 条留出轨迹、同等两秒更新预算、同样的五步平均误差。它复用了前面的方法筛选面板，作为实现和成本复核。

| 任务 | 对一步训练 | 对普通两步 | 对错配监督 |
|---|---:|---:|---:|
TIMING

### 随机初始化整套动力学

保留原数据经部署视觉编码器得到的表征，重新随机初始化官方六层 Transformer 预测器、动作编码器和预测投影头，四种训练方式逐种子共享初始化及随机窗口。每个任务 80 条训练、80 条留出轨迹，3 个种子，每组训练 32 轮。每轮先更新主干，再用更新后的固定特征更新头部，使头部的等损失推导仍然成立；两步基线的两个子步均采用两步监督。主干训练启用 dropout 和 BatchNorm，头部子步使用评估模式。训练视觉编码器、原生规划和完整训练时长仍待验证。[随机初始化实验](training-study/cold_dynamics.py)

| 任务 | 对一步训练 | 对普通两步 | 对错配监督 | 每 32 轮耗时，本方法 / 普通两步 |
|---|---:|---:|---:|---:|
COLD

逐种子相对普通两步训练的五步平均误差降幅，可看出只按评估轨迹重采样时遗漏的训练随机性。

| 任务 | 种子 117 | 种子 941 | 种子 2027 |
|---|---:|---:|---:|
SEEDS

**原算法有一个理论弱点。** 在非退化情形，把未来梯度 \(q\) 换成 \(cq\)，其中 \(c>0\)，搜索平面、等损失椭圆和线性目标的最优点都保持相同。因此，即使未来梯度随训练初期的随机读取端变得很小，选中的步也不必靠近 AdamW。这个性质可以直接证明。冷启动时，未来梯度本身有多大噪声、这个性质是否造成观察到的退化，仍需独立干预才能确定。

**近邻工作。** Tahir 与 Katz 已沿神经网络固定训练损失的等值集搜索，检验同样训练损失下的正则化和泛化表现。因此「沿等损失面优化另一个目标」有明确先例。这里可具体区分的研究动作是，在 LeWM 每次有限的预测头更新中，同时固定真实的一步 MSE 和预测移动量，用后续动力学选择修正方向，再将其与错配的未来监督配对比较。是否有独立方法贡献，要由跨任务训练和下游结果支持。[Tahir 与 Katz 原文](https://arxiv.org/abs/2011.04189)
"""
    for marker, rows in (("MECHANISM",mechanism),("SPEED",speed),("TIMING",timing),("COLD",cold),("SEEDS",seeds)):
        section = section.replace(marker,"\n".join(rows))
    if len(swap)==4:
        section += """
### 把用于选方向的读取端换成已训练模型

为检验冷启动结果是否只因读取端尚未学好，将选方向时读取中间帧的模型替换为本任务已部署的原预测器，连同其动作编码器一起冻结。随机初始化的学生、各步训练窗口、主干和头部的更新规则均与上一实验配对。另做相同教师下错配梯度的对照。这个实验使用了预训练教师，只用于区分原因；在学生预测出的表征上，原模型也未必准确。

| 任务 | 相对学生自己选方向 | 相对同一教师的错配监督 | 相对一步训练 | 相对普通两步训练 |
|---|---:|---:|---:|---:|
"""+"\n".join(swap)+"\n"
    note=HERE.parent/"LeWM-等损失更新实验.md"
    old=note.read_text(encoding="utf-8").split("\n## 后续验证：")[0]
    note.write_text(old.rstrip()+"\n"+section,encoding="utf-8")
    print("\n".join(timing+cold+seeds+swap))


if __name__=="__main__":
    report()
