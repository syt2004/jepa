"""Draw the predeclared representative and control replays from simulator frames."""
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent


def render(task, title, summary, rows):
    result = summary[task]["alias"]
    cases = [result["example"]]
    control = result["nonflip_example"]
    if control is not None and control != cases[0]:
        cases.append(control)
    figure = plt.figure(figsize=(13, 3.3 * len(cases) + .35), layout="constrained")
    sections = figure.subfigures(len(cases), 1, squeeze=False)[:, 0]
    data = np.load(ROOT / task / "endpoints.npz")
    for section, query in zip(sections, cases):
        row = next(r for r in rows if r["task"] == task and int(r["query"]) == query and r["condition"] == "alias")
        labels = ["Start", "Step 10 / branch 1", "End / branch 1", "End / branch 2",
                  "End / branch 3", "End / branch 4", "Goal"]
        frame_dir = ROOT / task / "frames" / f"q{query:02d}"
        goal_path = frame_dir / ("goal.png" if task == "reacher" else "k-1_r-1_t25.png")
        changed = int(row["flip"])
        status = "Best plan changes" if changed else "Best plan holds"
        section.suptitle(f"{title}     |     Query {query:02d}     |     {status}     |     "
                         f"Excess cost: {float(row['relative_loss']):.1%} of candidate range",
                         fontsize=12, fontweight="bold", x=.02, ha="left")
        axes = section.subplots(2, 7)
        for index, (role, key) in enumerate([("Mean winner", "point"), ("Alternative", "challenger")]):
            k = int(row[key])
            endpoints = data["z"][query,k].astype(float)
            mean = endpoints.mean(axis=0)
            m = ((mean-data["goal"][query])**2).sum()
            v = ((endpoints-mean)**2).sum(axis=-1).mean()
            files = [frame_dir / f"k{k}_r0_t00.png", frame_dir / f"k{k}_r0_t10.png"]
            files.extend(frame_dir / f"k{k}_r{branch}_t25.png" for branch in range(4))
            files.append(goal_path)
            for col, (ax, path) in enumerate(zip(axes[index], files)):
                with Image.open(path) as image:
                    ax.imshow(image)
                ax.set_xticks([])
                ax.set_yticks([])
                for spine in ax.spines.values():
                    spine.set_visible(False)
                if index == 0:
                    ax.set_title(labels[col], fontsize=9)
                if col == 0:
                    ax.set_ylabel(f"{role} / #{k}\nM {m:.2f}\nV {v:.2f}\nC {m+v:.2f}",
                                  rotation=0, ha="right", va="center", fontsize=8, labelpad=7)
    output = ROOT / "figures" / ("03-replay-" + task)
    for extension in (".png", ".pdf"):
        figure.savefig(output.with_suffix(extension), dpi=185, facecolor="white")
    plt.close(figure)


if __name__ == "__main__":
    summary = json.loads((ROOT / "summary.json").read_text())
    with (ROOT / "queries.csv").open(encoding="utf-8") as infile:
        rows = list(csv.DictReader(infile))
    for task, title in [("pusht","Push-T"), ("reacher","Reacher")]:
        render(task, title, summary, rows)
