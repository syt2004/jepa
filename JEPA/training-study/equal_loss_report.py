"""Write the research note directly from paired experiment outputs."""
from update_report import HERE, TASKS, load, get_rows, improvement, label
import numpy as np
import json


def run():
    tables = [[], []]
    checks = []
    for task, name in TASKS.items():
        data, control = load(f"equal-{task}.json"), load(f"reflection-{task}.json")
        assert data["ids"] == control["ids"] and data["train"] == control["train"]
        assert np.allclose(data["original"], control["original"])
        arms = {**get_rows(data["results"]), **get_rows(control["results"])}
        arms["native"] = np.array(control["original"])[None, :, :]
        for i, s in enumerate((slice(0,48),slice(48,None))):
            m = {k:v[:,:,s].mean(1) for k,v in arms.items()}
            tables[i].append(f"| {name} | " + " | ".join(label(improvement(m["equal"],m[k])) for k in ("mse","two_step","shuffled","native")) + " |")
        rows = data["results"]["equal"]
        gap = max(r["stats"]["max_mse_gap"] for r in rows)
        motion = max(r["stats"]["max_output_gap"] for r in rows)
        times = [np.median([r["seconds"] for r in d["results"][k]]) for d,k in ((data,"equal"),(control,"two_step"))]
        checks.append(f"| {name} | {100*gap:.6f}% | {100*motion:.6f}% | {times[0]:.2f} s | {times[1]:.2f} s |")
    header = "| 任务 | 对一步 MSE | 对普通两步 | 对打乱对应 | 对原检查点 |\n|---|---:|---:|---:|---:|"
    fixed = ("**48 条评估轨迹**\n\n"+header+"\n"+"\n".join(tables[0])+
             "\n\n**32 条留出轨迹**\n\n"+header+"\n"+"\n".join(tables[1])+
             "\n\n同起点的候选更新与 AdamW 原步的实测最大差异如下。耗时为三种子的中位数，固定步数实验缓存了真实窗口的头部输入。\n\n"+
             "| 任务 | 一步 MSE 相对差 | 输出移动平方和相对差 | 本方法 72 步 | 普通两步 72 步 |\n|---|---:|---:|---:|---:|\n"+"\n".join(checks))
    budget_rows = []
    external = []
    stats = {}
    for task,name in TASKS.items():
        data = load(f"equal-budget-{task}.json")
        arr = get_rows(data["results"])
        assert all(np.isfinite(v).all() for v in arr.values())
        mat = {k:v.mean(1) for k,v in arr.items()}
        native = np.array(data["original"]).mean(0)
        # Both disjoint evaluation panels contain exactly one clip per episode.
        gains = {k:improvement(mat["equal"],mat[k]) for k in ("mse","two_step","shuffled")}
        gains["native"] = improvement(mat["equal"],native)
        steps = [int(np.median([r["steps"] for r in data["results"][k]])) for k in ("equal","two_step","mse")]
        budget_rows.append(f"| {name} | "+" | ".join(label(v) for v in gains.values())+f" | {' / '.join(map(str,steps))} |")
        new = {k:np.array([r["external"] for r in rows]) for k,rows in data["results"].items()}
        n = len(data["external_ids"])
        assert n == len(set(data["external_ids"])-set(data["train"]+data["ids"]))
        extra = {k:improvement(new["equal"],new[k]) for k in ("mse","two_step","shuffled")}
        external.append(f"| {name} ({n}) | "+" | ".join(label(v) if n>=10 else f"{v[0]:+.1f}%（描述值）" for v in extra.values())+" |")
        stats[task] = {"main":gains, "independent_endpoint":extra,"median_steps":steps}
    budget = ("两个评估面板合计 80 条轨迹。最后一列依次给出本方法、普通两步、一步 MSE 的更新次数中位数。\n\n"+
              "| 任务 | 对一步 MSE | 对普通两步 | 对打乱对应 | 对原检查点 | 各组更新次数 |\n|---|---:|---:|---:|---:|---:|\n"+
              "\n".join(budget_rows)+"\n\n另取未参加上述各轮方法比较的来源，仅评估第 5 步终点。剔除与各轮训练、评估重叠的轨迹，每个示范来源至多一条。PushT 只剩三个来源，仅报告描述值。\n\n"+
              "| 任务（额外轨迹数） | 对一步 MSE | 对普通两步 | 对打乱对应 |\n|---|---:|---:|---:|\n"+"\n".join(external))
    (HERE/"equal-budget-summary.json").write_text(json.dumps(stats, allow_nan=False, indent=2))
    note = HERE.parent/"LeWM-等损失更新实验.md"
    old = note.read_text(encoding="utf-8")
    if "TABLE_FIXED" in old and "TABLE_BUDGET" in old:
        note.write_text(old.replace("TABLE_FIXED",fixed).replace("TABLE_BUDGET",budget),encoding="utf-8")
    print(fixed+"\n\n"+budget)


if __name__ == "__main__":
    run()
