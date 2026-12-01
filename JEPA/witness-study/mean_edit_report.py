"""Verify, summarize, and render the frozen historical-mean-edit test."""
import hashlib
import json

import numpy as np

from equal_source_report import TASKS, estimate, load, read_study
from mean_edit import ARMS, FOLDER, SEEDS, cases, group, old_paths, score_actions


NAMES = ("mean","neighbors","fixed","zero")
CONTROLS = ("fixed_mean","fixed_length_matched")
METHODS = (*NAMES,"always_a",*CONTROLS)
TITLES = dict(mean="八条相似修改的均值（主规则）",neighbors="相似修改逐条打分再取均值",
              fixed="固定八条修改逐条打分",zero="原 LeWM 代价",always_a="固定选 A",
              fixed_mean="固定八条修改的均值（补充）",fixed_length_matched="固定均值方向，与本题修改等长（补充）")
TASK_NAMES = dict(tworooms="TwoRoom",reacher="Reacher",pusht="Push-T",cube="Cube")


def audit(task):
    folder, pack, pairs, originals = cases(task,FOLDER)
    previous = FOLDER.parent/"equal-source"/task
    ref = load(FOLDER.parent/"physical-risk"/f"teacher-{task}.json")
    groups = set(group(task,pack["eps"]))
    assert groups.isdisjoint({r["group"] for r in ref["rows"]})
    assert groups.isdisjoint(group(task,np.array([r["episode"] for r in ref["natural"]])))
    for source in (previous,FOLDER.parent/"probability"/task,FOLDER.parent/"support-holdout"/task):
        with np.load(source/"test.npz") as z:
            assert groups.isdisjoint(group(task,z["eps"]))
    for source in old_paths(task):
        with np.load(source/"observations.npz") as z:
            assert set(pack["eps"]).isdisjoint(z["eps"])
    ix=[r["q"] for r in pairs]
    recalc=score_actions(task,originals,pack["start"][ix],pack["goal"][ix],pack["mean"],pack["sd"],pairs)
    stamps=[]
    for j,arm in enumerate(ARMS):
        p=folder/arm
        with np.load(p/"observations.npz") as z:
            assert np.isfinite(z["actions"]).all()
        out=load(p/"scores.json")
        for r,s in zip(recalc,out,strict=True):
            np.testing.assert_equal([r["episode"],r["q"]],[s["episode"],s["q"]])
            np.testing.assert_allclose([(j-.5)*r[k] for k in NAMES],[s[k] for k in NAMES],rtol=1e-6,atol=1e-6)
        stamps.append((p/"scores.json").stat().st_mtime_ns)
    assert max(stamps)<=min((folder/arm/"prediction-sha256.txt").stat().st_mtime_ns for arm in ARMS)
    rows, counts=read_study(task,folder,SEEDS,NAMES,17 if task=="pusht" else 24)
    control=folder/"direction-scores.json"
    assert hashlib.sha256(control.read_bytes()).hexdigest()==control.with_suffix(".sha256").read_text()
    assert control.stat().st_mtime_ns<=min((folder/f"physical-{seed}.json").stat().st_mtime_ns for seed in SEEDS)
    for r,s in zip(rows,load(control),strict=True):
        assert r["episode"]==s["episode"] and r["preference"]["mean"]==np.sign(s["mean"])
        r["preference"].update({k:float(np.sign(s[k])) for k in CONTROLS})
    return rows,counts


def fmt(v):
    x,lo,hi=[100*z for z in (v["point"],*v["ci"])]
    return f"{x:+.2f} [{lo:+.2f}, {hi:+.2f}]".replace("-","−")


def outcome_changes(rows, result):
    y=np.array([r["failed"] for r in rows])
    v=np.array([r["preference"]["mean"]-r["preference"]["zero"] for r in rows])
    difference=v[:,None]*(y[:,:,1]-y[:,:,0])/2
    np.testing.assert_allclose(difference.mean(),result["mean_minus"]["zero"]["point"])
    return dict(changed_plans=int((v!=0).sum()),fixed=float(np.maximum(difference,0).sum()),
                lost=float(np.maximum(-difference,0).sum()))


def render(results):
    r=results["all"]
    m=r["methods"]["mean"]
    verify=m["gain"]["ci"][0]>0 and m["own_over_borrowed"]["ci"][0]>0
    specific=verify and r["mean_minus"]["zero"]["ci"][0]>0
    counts=results["counts"]
    screened=sum(c["screened"] for c in counts.values())
    logged=sum(c["logged"] for c in counts.values())
    trials=2*r["n"]
    lines=["# 用历史平均搜索修改，能否提前认出更安全的计划？","",
        f"四环境预先抽取 {screened} 个新起点，原记录动作有 {logged} 条在回放中成功，{r['n']} 个起点上找到两条均能到达同一目标的不同动作。两个随机种子共做 {r['runs']} 次完整 CEM 与物理回放，{r['failed']} 次把原本成功的计划改坏。所有已入选题均进入计算。","",
        f"按封存的平均修改规则选择，成功率为 **{100*m['success']['point']:.2f}%**；随机选为 **{100*r['random']['point']:.2f}%**。对随机的收益为 **{fmt(m['gain'])}** 个百分点，对同环境借用选择的收益为 **{fmt(m['own_over_borrowed'])}** 个百分点。预设的逐题预警判据{'通过' if verify else '未通过'}。与零修改相比为 **{fmt(r['mean_minus']['zero'])}** 个百分点；归因于平均修改的完整判据{'通过' if specific else '未通过'}。","",
        "## 逐环境物理结果","",
        "| 环境 | 双解 / 全部抽取 | 重新搜索后失败 / 回放 | 两颗种子各出现几次分歧 | 主规则各选对几次 | 对随机的增量（百分点） |",
        "|---|---:|---:|---:|---:|---:|"]
    for task in TASKS:
        v=results[task]; main=v["methods"]["mean"]
        lines.append(f"| {TASK_NAMES[task]} | {v['n']} / {counts[task]['screened']} | {v['failed']} / {v['runs']} | {' / '.join(map(str,v['discordant']))} | {' / '.join(f'{a:g}' for a in main['correct'])} | {fmt(main['gain'])} |")
    lines += ["",f"在 {trials} 次同种子比较中，两臂一成一败共 {sum(r['discordant'])} 次，主规则选对 {sum(m['correct']):g} 次。至少一次分出胜负的独立题目共 {r['ever_split']} 道。两次都有胜负时，{r['repeat_same']} 道方向相同，{r['repeat_opposite']} 道方向相反。","",
        "## 固定同一批计划，哪一步改变选择","",
        "| 选择规则 | 对随机选择的增量（百分点） | 主规则减该对照（百分点） |",
        "|---|---:|---:|"]
    for k in METHODS:
        delta=fmt(r["mean_minus"][k]) if k!="mean" else "—"
        lines.append(f"| {TITLES[k]} | {fmt(r['methods'][k]['gain'])} | {delta} |")
    flips=results["changes_vs_zero"]
    lines+=["",f"相对原 LeWM 代价，平均修改使 {flips['changed_plans']}/{r['n']} 道题改变选边。在两个种子的物理结果中，因此多保住 {flips['fixed']:g} 次成功，同时丢失 {flips['lost']:g} 次。比较覆盖相同的起点、候选和搜索噪声。"]
    lines+=["","## 如何解释","",
        "方法使用每环境的旧日志起点图像、目标图像、原动作，以及这些旧动作经冻结 LeWM 搜索后的修改。新查询按起终点的表示检索八条旧记录，取平均修改，同时加给两臂，只比较两次模型展开的代价。真正测试时，仍从两条未经修改的计划独立开始优化。初始达标由模拟器核验，物理状态字段不进入预警打分。","",
        "65 对旧题上取得的 14/16 是在对照中发现的结果。上表全部来自单独抽取的新目标和新搜索种子，筛查失败也保留在分母。Push-T 候选来自新规则的旧日志库和 65 对发现样本之外的全部 17 个剩余姿态组，其中可能有姿态组曾用于独立的早期动力学研究；该动力学没有参与本方法。","",
        "95% 区间按环境分层、在独立题目上重采样 8,000 次，两颗种子始终一起抽取。区间适用于这一数据来源和两套噪声；不能据此覆盖所有搜索种子、任务或模型。结果衡量 25 步开环重规划的物理终点。从头训练和原 50 步闭环入口的改进需单独实证。","",
        "表中两项补充方向对照在搜索已经启动、任何新物理结果生成前单独登记和保存。它们只用于解释从哪些历史记录取得方向是否重要。","",
        "[封存协议](协议.md) · [补充方向对照](匹配对照.md) · [逐项数值](results.json) · [验证脚本](../mean_edit_report.py) · [发现样本的物理干预](../equal-source/搜索中心与两臂差异.md)"]
    return "\n".join(lines)+"\n"


if __name__=="__main__":
    rows=[]; counts={}
    for task in TASKS:
        part,counts[task]=audit(task)
        rows.extend(part)
    result={"counts":counts,"all":estimate(rows,METHODS,"mean")}
    result["changes_vs_zero"]=outcome_changes(rows,result["all"])
    for task in TASKS:
        result[task]=estimate([r for r in rows if r["task"]==task],METHODS,"mean")
    (FOLDER/"results.json").write_text(json.dumps(result,indent=2,allow_nan=False))
    (FOLDER/"结果.md").write_text(render(result),encoding="utf8")
    print(json.dumps(result["all"],allow_nan=False))
