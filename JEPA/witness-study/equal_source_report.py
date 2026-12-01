"""Verify prospective study records, then estimate selection value by held-out query."""
import hashlib
import json
from pathlib import Path

import numpy as np


DEST = Path(__file__).resolve().parent / "equal-source"
TASKS = ("tworooms", "reacher", "pusht", "cube")
SEEDS = (423761, 807371)
METHODS = ("local", "fixed", "supervised", "margin", "previous", "always_a")


def load(path):
    return json.loads(path.read_bytes())


def read_task(task):
    folder = DEST / task
    return read_study(task,folder,SEEDS,METHODS[:4],12 if task=="pusht" else 20,load(folder / "previous-rule.json"))


def read_study(task,folder,seeds,score_names,expected,previous=None):
    initial = load(folder / "initial.json")
    assert len(initial) == expected
    pairs = [r for r in initial if "fraction" in r]
    qs = [r["q"] for r in pairs]
    episodes = [r["episode"] for r in pairs]
    groups = [r["episode"] // 101 if task == "pusht" else r["episode"] for r in initial]
    assert len(set(groups)) == len(groups)
    assert all(r["logged"] and len(set(r["donors"])) == 2 and r["rms"] > .001 for r in pairs)
    results = [load(folder / f"physical-{s}.json") for s in seeds]
    if previous is not None:
        assert [(r["q"],r["episode"]) for r in previous["rows"]] == list(zip(qs,episodes))
    with np.load(DEST.parent / "support-holdout" / task / "test.npz") as z:
        donors = z["actions"]
    with np.load(folder / "test.npz") as z:
        nominal, start, goal = z["actions"], z["start"], z["goal"]
        np.testing.assert_equal(z["eps"], [r["episode"] for r in initial])
    scores = {}
    for side, arm in enumerate(("a", "b")):
        p = folder / arm
        digest = hashlib.sha256((p / "scores.json").read_bytes()).hexdigest()
        assert digest == (p / "frozen-sha256.txt").read_text() == (p / "prediction-sha256.txt").read_text()
        inputs = p / "observations.npz"
        assert hashlib.sha256(inputs.read_bytes()).hexdigest() == (p / "inputs-sha256.txt").read_text()
        with np.load(inputs) as z:
            np.testing.assert_equal(z["eps"], episodes)
            np.testing.assert_equal(z["start"], start[qs])
            np.testing.assert_equal(z["goal"], goal[qs])
            for i, r in enumerate(pairs):
                a = nominal[r["q"]]
                np.testing.assert_equal(z["actions"][i], a + r["fraction"]*(donors[r["donors"][side]]-a))
        sealed = load(p / "scores.json")
        assert [(r["q"],r["episode"]) for r in sealed] == list(zip(qs,episodes))
        if "margin" in score_names:
            assert all(r["margin"] == pairs[i]["initial_error"][side] for i,r in enumerate(sealed))
        for seed, table in zip(seeds, results, strict=True):
            checks = load(p / f"seed-{seed}.json")
            assert [r["q"] for r in checks] == list(range(len(pairs)))
            assert np.isfinite([[r["start"], r["final"]] for r in checks]).all()
            moves = np.load(p / f"seed-{seed}-actions.npy")
            assert moves.shape == nominal[qs].shape and np.isfinite(moves).all()
            for row, out in zip(sealed, table[arm], strict=True):
                assert all(row[key] == out[key] for key in row)
                assert isinstance(out["failed"],bool) and np.isfinite(out["error"]) and out["error"] >= 0
                if task != "pusht":
                    assert out["failed"] == (out["error"] > 1 if task == "cube" else out["error"] >= 1)
        scores[arm] = sealed
    rows = []
    for i,r in enumerate(pairs):
        contrasts = {k:scores["b"][i][k]-scores["a"][i][k] for k in score_names}
        contrasts["always_a"] = 1.
        if previous is not None:
            contrasts["previous"] = previous["rows"][i]["difference"]
        preference = {k:0. if abs(v)<=1e-12 else float(np.sign(v)) for k,v in contrasts.items()}
        y = [[int(t[arm][i]["failed"]) for arm in ("a","b")] for t in results]
        err = [[t[arm][i]["error"] for arm in ("a","b")] for t in results]
        rows.append(dict(task=task, episode=r["episode"], preference=preference, failed=y, error=err))
    counts = dict(screened=len(initial), logged=sum(r["logged"] for r in initial), eligible=len(rows))
    if previous is not None:
        counts["historical_reproduced"] = previous["historical"]
    return rows, counts


def estimate(rows, score_names=METHODS, primary="local"):
    n = len(rows)
    y = np.array([r["failed"] for r in rows])
    err = np.log1p([r["error"] for r in rows])
    delta = y[:,:,1]-y[:,:,0]
    base = 1-y.mean(axis=(1,2))
    w = np.ones((8001,n))
    strat = []
    rng = np.random.default_rng(791329)
    for task in TASKS:
        indices = np.flatnonzero([r["task"]==task for r in rows])
        if len(indices):
            size = len(indices)
            assert size > 1
            w[1:,indices] = rng.multinomial(size, np.full(size,1/size), size=8000)
            strat.append(indices)
    def summary(v):
        return dict(point=float(v[0]), ci=np.quantile(v[1:],[.025,.975]).tolist())
    def average(x):
        return (w@x)/n
    methods = {}
    saved = {}
    for method in score_names:
        sign = np.array([r["preference"][method] for r in rows])
        gains = sign*delta.mean(1)/2
        correct = (abs(delta)+sign[:,None]*delta)/2
        weighted_diff = np.zeros(len(w))
        valid_mass = np.zeros(len(w))
        for ix in strat:
            weights = w[:,ix]
            other_mass = weights.sum(1,keepdims=True)-weights
            votes = (weights@sign[ix])[:,None]-weights*sign[ix]
            other_choice = np.divide(votes, other_mass, out=np.zeros_like(votes), where=other_mass>0)
            valid_weights = weights*(other_mass>0)
            weighted_diff += (valid_weights*(sign[ix]-other_choice)*delta[ix].mean(1)/2).sum(1)
            valid_mass += valid_weights.sum(1)
        keep = valid_mass>0
        methods[method] = dict(gain=summary(average(gains)), success=summary(average(base+gains)),
            own_over_borrowed=summary(weighted_diff[keep]/valid_mass[keep]),
            error_reduction=summary(average(sign*(err[:,:,1]-err[:,:,0]).mean(1)/2)),
            chose_a=int((sign>0).sum()), tied=int((sign==0).sum()), correct=correct.sum(0).tolist())
        saved[method] = gains
    return dict(n=n,failed=int(y.sum()),runs=int(y.size),discordant=abs(delta).sum(0).tolist(),
                ever_split=int(np.any(delta!=0,axis=1).sum()), repeat_same=int((delta.prod(1)>0).sum()),
                repeat_opposite=int((delta.prod(1)<0).sum()), random=summary(average(base)),
                hindsight=summary(average(np.abs(delta).mean(1)/2)),
                other_seed=summary(average(delta.prod(1)/2)),
                methods=methods, **{primary+"_minus":{m:summary(average(saved[primary]-v)) for m,v in saved.items() if m!=primary}})


def render(results):
    def ci(value, scale=100, digits=2):
        f = lambda x: f"{x*scale:+.{digits}f}".replace("-", "−")
        return f"{f(value['point'])} [{f(value['ci'][0])}, {f(value['ci'][1])}]"
    def counts(x):
        return "、".join(f"{v:g}" for v in x)
    names = dict(tworooms="TwoRoom",reacher="Reacher",pusht="Push-T",cube="Cube")
    r = results["all"]
    scores = r["methods"]
    s = scores["local"]
    passed = s["gain"]["ci"][0]>0 and s["own_over_borrowed"]["ci"][0]>0
    n = r["n"]
    lines = ["# 同来源的两条成功计划，哪条重规划后还能成功？","",
        f"四个环境筛查 72 个此前未测试的起点。72 条记录动作均在原模拟器中达标，{n} 个起点找到两条用不同供体、按相同比例混合且均能达标的动作。两套随机种子下，重新搜索后的 {r['runs']} 次物理回放有 {r['failed']} 次失去成功。两臂共用噪声，同一题的两次搜索合并后才进入统计。","",
        f"主预警相对随机的成功率增量为 **{ci(s['gain'])}** 个百分点，相对借用同环境其他题选择的增量为 **{ci(s['own_over_borrowed'])}** 个百分点。根据预先写定的双重判据，本次检验{'通过' if passed else '未通过'}。区间为按环境分层、对独立题目重采样 8,000 次得到的 95% 区间。","",
        "## 全部题目的物理结果","",
        "| 环境 | 双解 / 筛查 | 搜索后失败 / 回放 | 两个种子各有几题分出胜负 | 主预警各选对几题 | 相对随机的增量（百分点） |",
        "|---|---:|---:|---:|---:|---:|"]
    for task, label in names.items():
        v = results[task]
        m = v["methods"]["local"]
        lines.append(f"| {label} | {v['n']} / {results['counts'][task]['screened']} | {v['failed']} / {v['runs']} | {counts(v['discordant'])} | {counts(m['correct'])} | {ci(m['gain'])} |")
    lines += ["",f"随机选一条的物理成功率为 {100*r['random']['point']:.2f}%，按主预警选择为 {100*s['success']['point']:.2f}%。{r['ever_split']}/{n} 道题在至少一颗种子上分出胜负；两次都分出胜负时，有 {r['repeat_same']} 道胜方相同、{r['repeat_opposite']} 道反转。事后知道本次成败再选，相对随机可提高 {ci(r['hindsight'])} 个百分点；按另一颗种子的真实胜负来选，只提高 {ci(r['other_seed'])} 个百分点。后者衡量一次回放对另一次的指导价值。","",
        "## 同一批题上的对照","",
        "| 选择规则 | 相对随机（百分点） | 本题选择相对借用别题选择（百分点） | 选择 A / 平局 | 相对随机减少的平均 log(1+物理误差) |",
        "|---|---:|---:|---:|---:|"]
    labels = {"local":"主预警，用相近历史计划的搜索修改估计风险","fixed":"始终使用相同的八条历史修改",
              "supervised":"用历史物理误差监督五步路径","margin":"按当前计划初始真实误差选择（特权）",
              "previous":"旧版纯日志规则（补充复验）","always_a":"始终选随机编号的 A"}
    for m, label in labels.items():
        v = scores[m]
        lines.append(f"| {label} | {ci(v['gain'])} | {ci(v['own_over_borrowed'])} | {v['chose_a']} / {v['tied']} | {ci(v['error_reduction'],1,3)} |")
    lines += ["","主预警与对照直接相减，单位为成功率百分点。","",
        "| 对照 | 主预警减对照 |","|---|---:|"]
    for m, v in r["local_minus"].items():
        lines.append(f"| {labels[m]} | {ci(v)} |")
    lines += ["","## 可以据此判断什么","",
        "1. 两条动作均经独立的模拟器判据核验，A/B 顺序由硬币分配。主预警在搜索前读取两张图像编码和初始动作，从日志拟合的动力学估计相似历史搜索修改会将动作终点推开多少。它没有看到本题的搜索结果。位置编号按题号生成，各环境复用同一硬币序列。",
        "2. 旧规则在既有 262 对上的原始分数已逐行复现。新样本的旧规则结果单独报告，其分析在部分搜索已经启动、各环境物理结果文件尚未生成时登记。两轮样本还同时更换了起点和搜索种子，收益发生变化时，不能把全部变化归因于候选来源。",
        "3. Push-T 全档的 185 个姿态组排除已用组后余 12 组，其中 9 组找到双解。其他环境各抽取 20 个起点。区间针对本次入选题、给定两颗搜索种子和供体库，未包含跨种子总体的不确定性。七个未配成双解的起点保留在筛查分母。",
        "4. 每次完整优化使用与原配置相同的五个动作块、每块五步，CEM 每轮采样 300 条、取 30 条精英、共 30 轮。结果衡量成功初始化经一次开环重规划后的物理终点。原评测的 50 步闭环预算、从头训练和新目标部署的收益仍需独立检验。",
        "","[事前协议](协议.md) · [旧规则补充登记](补充对照.md) · [原始数值与区间](results.json) · [汇总及一致性校验](../equal_source_report.py) · [原 CEM 配置](../../le-wm/config/eval/solver/cem.yaml)"]
    return "\n".join(lines)+"\n"


if __name__ == "__main__":
    rows, counts = [], {}
    for task in TASKS:
        cases, counts[task] = read_task(task)
        rows.extend(cases)
    results = {"counts":counts,"all":estimate(rows)}
    for task in TASKS:
        results[task] = estimate([r for r in rows if r["task"]==task])
    (DEST/"results.json").write_text(json.dumps(results,indent=2,allow_nan=False))
    (DEST/"结果.md").write_text(render(results),encoding="utf-8")
    print(json.dumps({"counts":counts,"all":results["all"]},allow_nan=False))
