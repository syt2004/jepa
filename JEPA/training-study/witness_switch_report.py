"""Reproduce goal-switch accuracy, oracle bounds and held-out physical intervention results."""
import sys
import numpy as np
from update_report import HERE,TASKS,SEEDS,load,improvement,label
from switch_report import table


def accuracy(r):
    return 100*np.sum(r["correct"])/np.sum(r["trials"])


def diff(rows,controls):
    n=np.asarray(rows[0]["trials"])
    for r in rows+controls:
        np.testing.assert_array_equal(r["trials"],n)
    d=np.mean([np.array(r["correct"])-q["correct"] for r,q in zip(rows,controls)],0)
    draws=np.random.default_rng(8012).multinomial(len(n),np.full(len(n),1/len(n)),5000)
    denominator=draws@n
    ci=np.quantile(100*(draws@d)[denominator>0]/denominator[denominator>0],[.025,.975])
    return f"{100*d.sum()/n.sum():+.2f} [{ci[0]:+.2f}, {ci[1]:+.2f}]"


def paired(data,k,b,tag=None):
    if tag is None:
        return [[v[key] for v in data["runs"].values()] for key in (k,b)]
    return [[r["arms"][key][tag] for r in data["splits"].values()] for key in (k,b)]


def risk(rows,controls):
    return label(improvement(np.array([r["regret"] for r in rows]),np.array([r["regret"] for r in controls])))


def report():
    summary,training,cycles,proxy=[],[],[],[]
    for task,name in TASKS.items():
        w=load(f"witness-switch-{task}.json")
        r=load(f"witness-repair-{task}.json")
        c=load(f"switch-capacity-{task}.json")
        cyc=load(f"choice-cycles-{task}.json")
        tr=load(f"cycle-training-{task}.json")
        assert all(w["ids"]==v["ids"] for v in (r,tr))
        for n in w["ids"]:
            assert w["ids"][n]==c[n]["ids"]==cyc[n]["ids"]
            np.testing.assert_allclose(w["native"][n]["correct"],c[n]["native"]["correct"])
        for n in ("follow","confirmation") if task=="cube" else ("follow",):
            title=name if n=="follow" else name+"，另外48个起点"
            rec=c[n]
            pct=lambda k,j:100*np.sum(rec[k][j])/np.sum(rec[k]["trials"])
            summary.append([title,int(np.sum(rec["native"]["trials"])),*[f"{pct(k,j):.1f}%" for k,j in
                    (("native","correct"),("middle","correct"),("end","correct"),("native","threshold"))]])
            training.append([title,*[diff(*paired(r,"repair",ctrl,n)) for ctrl in ("ordinary","matched_hinge","mirror")],
                             risk(*paired(r,"repair","ordinary",n))])
            v=cyc[n]["native"]
            cycles.append([title,*[sum(v[k]) for k in ("trials","pair_wrong","only_three")],
                           diff(*paired(tr,"cycle","pair",n))])
        v=w["geometry"]
        proxy.append([name,v["possible"],v["eligible"],v["non_clock_wrong_side"],
                      f"{100*v['native']/max(1,v['eligible']):.1f}%",f"{100*v['clock']/max(1,v['eligible']):.1f}%"])
    direct=load("fork-switch-fit-pusht.json")
    ridge=load("fork-ridge-pusht.json")
    z=load("cycle-training-logged.json")
    assert direct["groups"]["test"]==ridge["test"]==z["ids"]["logged"]
    base=direct["base"]
    n=sum(base["trials"])
    logged=[]
    for mode in ("ordinary","repair","matched_hinge","mirror","coupled","separate","slope","shuffled","physical"):
        rows,controls=paired(direct,mode,"ordinary")
        logged.append([mode,f"{np.mean([accuracy(q) for q in rows]):.2f}%",diff(rows,controls),risk(rows,controls)])
    simple=[[k,f"{accuracy(v):.2f}%",f"{np.mean(v['regret']):.4f}"] for k,v in ridge["rows"].items()]
    cube={k:load(f"witness-pixels-cube-117-{k}.json") for k in ("ordinary","repair","mirror","matched_hinge")}
    phys=load("transition-physics-cube.json")
    cube_rows=[]
    for k,v in cube.items():
        assert v["train"]==cube["ordinary"]["train"] and v["follow"]["ids"]==cube["ordinary"]["follow"]["ids"]
        assert v["encoder_change"]>0 and not set(v["train"])&set(v["follow"]["ids"])
        assert v["plans"]==phys["groups"]
        cost=np.asarray(v["scores"]["cost"])
        ties=cost==cost.min(1,keepdims=True)
        five=np.mean((ties*phys["error"]).sum(1)/ties.sum(1))
        cube_rows.append([k,f"{accuracy(v['follow']):.2f}%",diff([v["follow"]],[cube["ordinary"]["follow"]]),
                          f"{np.mean(v['follow']['regret']):.4f}",f"{five:.4f}"])
    with np.load(HERE/"logged-forks-pusht.npz") as d:
        group_count=len(d["groups"])
        same=(d["hashes"]==d["hashes"][:,:1]).all(1).sum()
        ratio=np.median(((d["start"]-d["start"].mean(1,keepdims=True))**2).mean((1,2))/np.maximum(((d["end"]-d["end"].mean(1,keepdims=True))**2).mean((1,2)),1e-15))
    raw={k:load(f"fork-pixels-pusht-117-{k}.json") for k in ("ordinary","repair","matched_hinge","mirror")}
    raw_rows=[]
    for k,v in raw.items():
        assert v["test"]==raw["ordinary"]["test"] and v["train"]==raw["ordinary"]["train"]
        assert v["encoder_change"]>0 and not set(v["test"])&set(v["train"])
        assert set(v["test"]).issubset(direct["groups"]["test"])
        s=v["scores"]
        raw_rows.append([k,f"{accuracy(s['pred']):.2f}%",diff([s["pred"]],[raw["ordinary"]["scores"]["pred"]]),
                         risk([s["pred"]],[raw["ordinary"]["scores"]["pred"]]),f"{accuracy(s['end']):.2f}%"])
    example=load("choice-cycles-pusht.json")["follow"]["example"]
    e=example["edges"]
    ref=paired(z,"cycle","pair","logged")
    body=[
        "# LeWM 面对两个相反目标时，应当怎样修正预测",
        "## 一个候选训练方法",
        "在同一个起点给出动作 A、B 和两个目标 g、h。若 A 更接近 g、B 更接近 h，模型必须两次都选对。定义动作代价差 m(g)=C(B,g)−C(A,g)，再令 s=[m(g)−m(h)]/2，b=[m(g)+m(h)]/2。两次都能以至少 γ 的优势选对，当且仅当 s≥γ+|b|。正数 s 衡量换目标能给动作选择带来多少变化，b 衡量模型对某个动作的固定偏好。单看 s 会放过总是偏好同一动作的模型，单改 b 又无法补足过小的 s。",
        "设预测终点差 d=pB−pA、中点 u=(pA+pB)/2、目标差 q=h−g、目标中点 t=(h+g)/2。平方距离下 s=dᵀq，b=2dᵀ(u−t)。每个真实反转给出一对训练目标。先把 d 沿 q 移到满足 dᵀq≥γ 的最近点 d′。再保持 d′，只将 u 沿 d′ 移动到满足 |2d′ᵀ(u′−t)|≤d′ᵀq−γ 的最近点。让两个预测分别回归 u′−d′/2 和 u′+d′/2；这些标签在该步停止梯度。代码用按维度平均的平方距离，同步缩放内积。γ 固定为两次真实优势中较小者的一半。",
        "第一步是到半空间的正交投影，解为 d′=d+[γ−dᵀq]₊q/‖q‖²。第二步是到两平行平面之间的正交投影。这个规则严格保证每个单独修正的预测对满足两项目标，并按顺序最小化先改动作差、再改共同位置的位移。多个训练样本共享网络，单个样本的保证不能直接外推到参数更新后的验证集。",
        "## 真实监督与判断标准",
        "普通日志的两段动作前缀给出两个实际达到的终点。用前缀之间的两张真实画面作目标，只有两帧的已观测距离偏好相反时才生成监督。这一路径的两个动作时长不同。另从原始 PushT 档案直接提取同一重置姿态的八条真实动作序列，每条执行 25 步。这里动作时长、起点姿态相同，两个目标都取自另外两条日志；不用预测未执行动作的结果。",
        "测试以任务原有物理距离判定正确动作，两个备选的距离差都须大于 0.01 个任务容差，且两个目标的正确动作必须相反。主指标是两个目标都选对的比例。物理误选损失另在整个候选集计算。百分比变化为物理误选的相对降幅；准确率差为百分点。区间按起点配对自举，不能将同一起点里的四元组当成独立重复。训练用图像编码的相对距离制定标签；只有明确注明的特权对照读取物理标签。",
        table(["任务","日志前缀比较数","图像偏好反转","时间规则至少一侧判反¹","部署模型两侧正确","时间规则两侧正确"],proxy),
        "¹ 帧时间正好居中时，时间规则打平并计半分。判反数仅计严格反向。",
        "## 先测方向和偏好分别可以解释多少错误",
        "在同一起点、同一动作对上固定预测终点差，允许知道全部测试物理标签的规则为这对动作选一个常数偏置。该偏置必须同时服务其他所有目标。枚举全部分界阈值可求出最多能同时选对多少次。不同动作对的最优偏置可能彼此不兼容，最后一列是事后容量上界。真实中间帧干预只更换中间状态，终点图像干预直接使用实际到达的图片编码。",
        table(["任务","物理反转比较数","部署预测","换入真实中间帧","换入真实终点图像","每个动作对的最优固定偏置"],summary),
        "## 在四个任务上训练",
        "每任务 112 条原日志，每次按轨迹划分 80 条拟合、32 条校准，三个划分种子。固定部署特征来训练预测头，测试时通过更新后的真实网络重新滚动。各条件使用同样的普通预测损失、样本和 64 次优化更新。匹配梯度对照朝最弱的一侧优势做普通梯度更新，每个样本的两个终点位移范数与候选方法一致。镜像对照交换两个动作收到的修正，保留共同平移和总位移范数。",
        table(["任务","两次都对，较普通","较等位移普通梯度","较镜像","全菜单物理误选较普通"],training),
        "## 直接用同起点、等时长的真实动作训练",
        f"原始 PushT 中核对 {group_count} 个初始姿态，每个姿态抽八条动作互异的日志，共 1,480 条。按姿态一次固定分为 100 个训练、25 个校准和 60 个测试，测试共有 {n:,} 个确实应当换动作的比较。八条起始图像逐字节完全相同的姿态有 {same} 个；组内起始编码方差相对于终点编码方差的中位数为 {100*ratio:.2f}%。主结果给所有候选输入同一张起始图。若改用各自原始图，两侧均正确率为 {accuracy(direct['own_image']):.2f}%，共同图为 {accuracy(base):.2f}%。要求参与比较的四条起始图逐字节相同只留下 {sum(base['exact_trials'])} 例，不足以另作强结论。",
        f"部署模型为 {accuracy(base):.2f}%，使用实际终点图像为 {accuracy(direct['true_images']):.2f}%。以下条件各用 96 次等预算预测头更新、三个训练种子；目标图像对照的标签由部署编码器产生。ordinary 为普通终点回归，repair 为候选方法，coupled 为较弱一侧的间隔损失，separate 逐侧处罚，slope 只约束两侧差，shuffled 打乱方向，physical 换用原日志物理状态给出两侧符号。",
        table(["条件","两侧均正确","较普通，百分点","物理误选较普通"],logged),
        "再用闭式岭回归充分拟合一个末端校正量。hidden 使用最后一层特征，actions 使用整个已知动作序列，joint 合并两种输入。ordinary 拟合实际终点残差，contrast 去掉每个姿态各分支的平均残差后拟合。该对照只在终点应用一次校正，与更新后递归滚动的预测头是两种实现。",
        table(["闭式拟合","两侧均正确","全菜单物理误选"],simple),
        "## 从原始像素随机初始化",
        "Cube 用 64 条原始轨迹进行 24 次全网更新，使用完整的五步自由预测、真实历史预测与 SIGReg；43 个训练外起点检验后续动作，57 个检验五步动作计划。PushT 另抽 112 个姿态各 6 条原日志，所有动作轨迹均与之前 1,480 条分离；64 个训练姿态、16 个预留、32 个测试。测试姿态是上次测试姿态的子集，此次复核更换了动作序列。PushT 每次从六个不同姿态计算 SIGReg，并在一个姿态补入五条实际同起点计划用于训练。所有条件均从相同随机初值、同一批样本训练 24 次，种子为 117。它们是短预算方法筛查，未进行原论文全量训练或官方闭环成功率评估。",
        table(["Cube 条件","两侧均正确","较普通，百分点","后续物理误选","五步物理误差"],cube_rows),
        table(["PushT 条件","两侧均正确","较普通，百分点","物理误选较普通","真实终点编码两侧均正确"],raw_rows),
        "## 三个动作的反例和训练对照",
        "即使每对动作都可以单独调偏置，三个调整也可能彼此矛盾。设 bᵢ 为动作 i 的修正，当目标 g 的物理结果要求动作 j 胜过 i 时，必须有 bᵢ−bⱼ≥C(j,g)−C(i,g)。将若干条约束首尾相连，若右边的和为正，左边恒等于零，任何一组动作偏置均无法满足。每条边取要求最强的目标。对三个动作，只需检查三个二边环及两个三边环；最大正平均环权等于允许选择所有 b 后仍不可避免的最小统一松弛量。这是经典差分约束的应用。",
        f"PushT 起点 {example['episode']} 的三个实际约束如下。右边相加等于 {sum(x['offset_i_minus_j_at_least'] for x in e):.6f}。每对动作单独比较时均无正的二边环。",
        table(["动作 i","应优先的动作 j","目标分支","i 到目标物理距离","j 到目标物理距离","bᵢ−bⱼ 至少为"],
              [[x["i"],x["j"],x["goal"],f"{x['physical_i']:.3f}",f"{x['physical_j']:.3f}",f"{x['offset_i_minus_j_at_least']:.6f}"] for x in e]),
        table(["任务","有效三动作组","二边环已检出","仅三边环检出","用三边环训练较只用二边环，百分点"],cycles),
        f"在等时长真实 PushT 日志上，三边环对二边环的两侧正确率变化为 {diff(*ref)} 个百分点。原始动作和目标记录中确有该矛盾，但它在不同任务中的发生率与训练收益要分开判断。[Karp 的平均环权结果](https://www2.eecs.berkeley.edu/Pubs/TechRpts/1977/ERL-m-77-47.pdf) · [加权 Voronoi 图](https://epubs.siam.org/doi/10.1137/0216006)",
        "## 方法定位",
        "本轮依照 ICLR skill 的机制模式，用等位移、打乱动作方向和从头训练区分训练方法与替代解释。半空间投影、顺序约束和平均环权本身都有先例。这里检验的具体设计是从同起点两个真实目标的反转，分别求出动作相对位移及共同位置所需的最小修正。[局部顺序嵌入](https://proceedings.mlr.press/v32/terada14.html)",
        "[解析修正](training-study/switch_repair.py) · [跨任务训练](training-study/witness_switch.py) · [原日志读取](training-study/logged_forks.py) · [同起点训练](training-study/fork_switch_fit.py) · [等时长像素训练](training-study/fork_pixels.py) · [容量上界](training-study/switch_capacity.py) · [三动作训练](training-study/cycle_training.py)",
    ]
    (HERE.parent/"LeWM-真实目标切换与动作修正.md").write_text("\n\n".join(body)+"\n",encoding="utf-8")
    print(training,logged,raw_rows,sep="\n")


if __name__=="__main__":
    report()
