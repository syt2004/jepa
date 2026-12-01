"""Paired finite-branch analysis. Execute after both teams' endpoint archives exist."""
import csv
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator, PercentFormatter

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "figures"
TASKS = {"pusht": "Push-T", "reacher": "Reacher"}
COLORS = {"fixed": "#8B989C", "alias": "#126C70"}


def wilson(k, n):
    z = 1.95996398454
    p = k / n
    denom = 1 + z*z/n
    center = (p + z*z/(2*n))/denom
    d = z*np.sqrt(p*(1-p)/n + z*z/(4*n*n))/denom
    return [max(0., center-d), min(1., center+d)]


def boot(x):
    rng = np.random.default_rng(94211)
    means = x[rng.integers(len(x), size=(10000, len(x)))].mean(axis=1)
    return np.percentile(means, [2.5, 97.5]).tolist()


def analyze(name, condition, endpoints, goals, predicted):
    z = endpoints.astype(np.float64)
    q, k, r, d = z.shape
    assert goals.shape == (q,d) and predicted.shape == (q,k,d) and k >= 2
    assert all(np.isfinite(x).all() for x in (z, goals, predicted))
    g = goals.astype(np.float64)[:,None,:]
    mu = z.mean(axis=2)
    m = ((mu-g)**2).sum(axis=-1)
    v = ((z-mu[:,:,None,:])**2).sum(axis=-1).mean(axis=2)
    c = ((z-g[:,:,None,:])**2).sum(axis=-1).mean(axis=2)
    err = float(np.abs(m+v-c).max())
    np.testing.assert_allclose(m+v,c,rtol=1e-10,atol=1e-10)
    p = ((predicted.astype(np.float64)-g)**2).sum(axis=-1)
    idx = np.arange(q)
    point = m.argmin(axis=1)
    full = c.argmin(axis=1)
    deployed = p.argmin(axis=1)
    corrected = (p+v).argmin(axis=1)
    spread = np.ptp(c, axis=1)
    tol = 1e-8*np.maximum(1, c.max(axis=1))
    denominator = np.where(spread > tol, spread, 1.)
    absolute = c[idx,point]-c.min(axis=1)
    flips = absolute > tol
    loss = np.where(flips, absolute/denominator, 0.)
    deployed_excess = c[idx,deployed]-c.min(axis=1)
    corrected_excess = c[idx,corrected]-c.min(axis=1)
    lewm_gain = (deployed_excess-corrected_excess)/denominator
    # Negative control: keep each query's dispersion values, sever plan identity.
    rng = np.random.default_rng(94730)
    shuffled_excess = np.zeros(q)
    for _ in range(1000):
        perm = rng.random(v.shape).argsort(axis=1)
        shuffled = (p+np.take_along_axis(v,perm,axis=1)).argmin(axis=1)
        shuffled_excess += (c[idx,shuffled]-c.min(axis=1))/1000
    vs_shuffled = (shuffled_excess-corrected_excess)/denominator
    other_c = c.copy()
    other_c[idx, point] = np.inf
    challenger = other_c.argmin(axis=1)
    margin = (m[idx,challenger]-m[idx,point])/denominator
    dispersion = (v[idx,point]-v[idx,challenger])/denominator
    rows = [dict(task=name,condition=condition,query=int(i),
                 point=int(point[i]),optimal=int(full[i]),challenger=int(challenger[i]),
                 deployed=int(deployed[i]),plus_oracle_variance=int(corrected[i]),
                 flip=int(flips[i]),relative_loss=float(loss[i]),raw_loss=float(absolute[i]),
                 point_gap=float(margin[i]),variance_gap=float(dispersion[i]),
                 deployed_relative_loss=float(deployed_excess[i]/denominator[i]),
                 deployed_correction_gain=float(lewm_gain[i]),
                 correction_gain_over_shuffle=float(vs_shuffled[i])) for i in idx]
    summary = dict(n=q,k=k,r=r,d=d,flips=int(flips.sum()),flip_rate=float(flips.mean()),
                   flip_ci=wilson(int(flips.sum()),q), loss=float(loss.mean()),loss_ci=boot(loss),
                   deployed_suboptimal=int((deployed_excess>tol).sum()),
                   changed_deployed=int((deployed!=corrected).sum()),
                   improved_deployed=int((deployed_excess-corrected_excess>tol).sum()),
                   worsened_deployed=int((corrected_excess-deployed_excess>tol).sum()),
                   deployed_gain=float(lewm_gain.mean()),deployed_gain_ci=boot(lewm_gain),
                   gain_over_shuffle=float(vs_shuffled.mean()),gain_over_shuffle_ci=boot(vs_shuffled),
                   identity_max_error=err)
    if flips.any():
        pool = idx[flips]
        summary["example"] = int(pool[np.abs(loss[pool]-np.median(loss[pool])).argmin()])
    else:
        summary["example"] = 0
    summary["nonflip_example"] = int(idx[~flips][0]) if (~flips).any() else None
    return rows,summary


def finish(fig, name):
    fig.savefig(OUT / (name+".png"),dpi=220,facecolor="white")
    fig.savefig(OUT / (name+".pdf"),facecolor="white")
    plt.close(fig)


def plot(summary, rows):
    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":10,"axes.spines.top":False,
                         "axes.spines.right":False,"pdf.fonttype":42,"axes.axisbelow":True})
    fig,axes=plt.subplots(1,2,figsize=(9.6,3.9),layout="constrained")
    for ax, metric, title in zip(axes,["flip_rate","loss"],
                                 ["A   Queries with a changed best plan","B   Mean excess goal cost"]):
        ax.set_title(title,loc="left",fontweight="bold",fontsize=12,pad=15)
        upper=.0
        for ti,task in enumerate(TASKS):
            for ci,cond in enumerate(["fixed","alias"]):
                s=summary[task][cond]
                ci_low,ci_high=s["flip_ci" if metric=="flip_rate" else "loss_ci"]
                y=s[metric]
                x=ti+(-.19 if ci==0 else .19)
                ax.bar(x,y,width=.31,color=COLORS[cond],label=("Fixed full state" if cond=="fixed" else "Hidden-velocity mixture") if ti==0 else None)
                ax.errorbar(x,y,yerr=[[max(0.,y-ci_low)],[max(0.,ci_high-y)]],fmt="_",color="#22353C",capsize=3)
                label=f"{s['flips']}/{s['n']}" if metric=="flip_rate" else f"{100*y:.2f}%"
                ax.annotate(label,(x,ci_high),xytext=(0,5),textcoords="offset points",ha="center",fontsize=9)
                upper=max(upper,ci_high)
        ax.set_ylim(0,max(.02,upper*1.3))
        ax.set_xlim(-.55,len(TASKS)-.45)
        ax.yaxis.set_major_formatter(PercentFormatter(1,decimals=1 if metric=="loss" else 0))
        ax.set_xticks(range(len(TASKS)),list(TASKS.values()))
        ax.grid(axis="y",alpha=.18)
        ax.set_ylabel("Queries" if metric=="flip_rate" else "Fraction of candidate cost range")
    axes[0].legend(loc="upper left",bbox_to_anchor=(0,-.12),ncol=2,frameon=False,fontsize=9)
    finish(fig,"01-decision-impact")

    fig,axes=plt.subplots(1,len(TASKS),figsize=(9.2,4.4),layout="constrained",squeeze=False)
    for ax,(task,label) in zip(axes[0],TASKS.items()):
        rs=[r for r in rows if r["task"]==task and r["condition"]=="alias"]
        x=np.array([r["point_gap"] for r in rs]); y=np.array([r["variance_gap"] for r in rs])
        xmax=max(.03,x.max()*1.10); ymax=max(.03,y.max()*1.18); ymin=min(-.01,y.min()*1.10)
        cut=min(xmax,ymax)
        ax.fill_between([0,cut],[0,cut],[ymax,ymax],color="#E2F1E8",zorder=0)
        ax.plot([0,cut],[0,cut],ls="--",lw=1,c="#55766D")
        for val,color,marker in [(0,"#717D86","o"),(1,"#AB472B","D")]:
            mask=np.array([r["flip"]==val for r in rs])
            ax.scatter(x[mask],y[mask],s=30,c=color,marker=marker,edgecolor="white",linewidth=.4,alpha=.85)
        ax.set(xlim=(-.02*xmax,xmax),ylim=(ymin,ymax),xlabel="Point-cost gap")
        ax.set_title(f"{label}   ·   {len(rs)} queries",loc="left",fontweight="bold")
        ax.axhline(0,lw=.6,color="#849093",zorder=0)
        ax.xaxis.set_major_locator(MaxNLocator(5)); ax.yaxis.set_major_locator(MaxNLocator(6))
    axes[0,0].set_ylabel("Difference in endpoint variance")
    fig.suptitle("Each point is one query; above the dashed line the best plan changes",
                 fontweight="bold",fontsize=12)
    finish(fig,"02-ranking-boundary")


def main():
    OUT.mkdir(exist_ok=True)
    summary={}
    rows=[]
    for name in TASKS:
        arrays=np.load(ROOT/name/"endpoints.npz",allow_pickle=False)
        summary[name]={}
        for condition,z in [("fixed",arrays["native"][:,:,None,:]),("alias",arrays["z"])]:
            data, s=analyze(name,condition,z,arrays["goal"],arrays["pred"])
            rows.extend(data); summary[name][condition]=s
    with (ROOT/"queries.csv").open("w",newline="",encoding="utf-8") as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)
    (ROOT/"summary.json").write_text(json.dumps(summary,indent=2),encoding="utf-8")
    plot(summary,rows)
    print(json.dumps(summary,indent=2))


if __name__=="__main__":
    main()
