"""Score physical horizons and rebuild the backcast experiment from held-start observations."""
import json
from pathlib import Path

import numpy as np

from single_center_report import diff,rate,table
from coordinate_handoff_summary import relative


HERE=Path(__file__).resolve().parent
SEEDS=(117,941,2027)
TASKS=(('tworooms','TwoRoom'),('pusht','PushT'),('reacher','Reacher'),('cube','Cube'))


def load(stem):
    return json.loads((HERE/(stem+'.json')).read_bytes())


def horizon_results(stem):
    from witness_switch import pair_metrics
    packs=[]
    with np.load(HERE/'short-fork-distances.npz') as f:
        ids,dist=f['groups'],f['dist']
    for seed in SEEDS:
        name=f'{stem}-pixels-pusht-{seed}'
        pack=load(name)
        path=HERE/f'{stem}-pixels-costs-{seed}.npz'
        samples=[(pack['warm'],pack['test'])]
        for row in pack['arms'].values():
            samples.extend([(row,pack['test']),(row['extra'],pack['extra_test'])])
        if not all('horizons' in row for row,_ in samples):
            with np.load(path) as archive:
                for row,group in samples:
                    pick=np.flatnonzero(np.isin(ids,group))
                    np.testing.assert_array_equal(ids[pick],group)
                    prefix=row['cost_key']
                    scores={}
                    for t in (1,2,3,4,5):
                        predicted=archive[f'{prefix}-{t}-rollout']
                        goals=archive[f'{prefix}-{t}-images']
                        scores[str(t)]={k:pair_metrics(v,dist[t,pick]) for k,v in [
                            ('rollout',predicted),('shuffle',np.roll(predicted,1,axis=1)),('images',goals)]}
                    for key in ('rollout','shuffle','images'):
                        for metric in ('correct','trials'):
                            np.testing.assert_array_equal(scores['5'][key][metric],row[key][metric])
                    row['horizons']=scores
            temp=HERE/(name+'.tmp')
            temp.write_text(json.dumps(pack,allow_nan=False),encoding='utf8')
            temp.replace(HERE/(name+'.json'))
            assert 'horizons' in load(name)['warm']
        if path.is_file():
            assert path.parent==HERE and path.name==f'{stem}-pixels-costs-{seed}.npz'
            path.unlink()
        packs.append(pack)
    return packs


def aggregate(rows,k):
    return f'{np.mean([v[k] for v in rows])*100:.2f}'


def report():
    oracle,learned,coverage,controls,second,budget_rows=[],[],[],[],[],[]
    strip_diag,strip_train,strip_ext=[],[],[]
    for task,label in TASKS:
        state=load('backcast-radius-'+task)
        action=load('action-witness-radius-'+task)
        budget=load('action-witness-budget-'+task)
        conf=load('backcast-certificate-'+task)
        assert len(set(state['test']))==48 and len(set(state['train']))==112
        assert set(state['train']).isdisjoint(state['test'])
        assert all(v['test']==state['test'] and v['train']==state['train'] for v in (action,budget,conf))
        def rows(exp,k):
            assert set(exp['seeds'])==set(map(str,SEEDS))
            return [exp['seeds'][str(s)][k] for s in SEEDS]
        strips=load('backcast-strips-'+task)
        rotated=load('backcast-strips-rotation-'+task)
        entries=load('backcast-entries-'+task)
        assert strips['test']==rotated['test']==entries['test']==state['test']
        b=[strips['base']]
        for k,desc in [('state','起点'),('action','动作'),('identity','直接用上一帧')]:
            target=strips['arms'][k]
            matched=target['component']
            rotated_rows=list(rotated['arms'][k].values())
            strip_diag.append([label,desc,relative([matched['middle']],[b[0]['middle']]),
                             diff([matched],b),diff([target['maximum']],b),
                             diff(rotated_rows,b*3),diff([matched],[target['permuted']])])
        fit=rows(entries,'entries')
        raw=rows(entries,'ordinary')
        strip_train.append([label,diff(fit,raw),diff(fit,rows(entries,'permuted_entries')),
                            diff(fit,rows(entries,'identity_entries')),diff(fit,rows(entries,'undershoot')),
                            diff(rows(entries,'scaled_entries'),raw)])
        if entries['external']:
            strip_ext.append([label,len(entries['external']),diff([v['extra'] for v in fit],[v['extra'] for v in raw])])
        for desc,exp,truth in [('起点',state,state['geometry']['radius']),('动作',action,action['oracle'])]:
            oracle.append([label,desc,relative([truth['middle']],[exp['base']['middle']]),diff([truth],[exp['base']])])
            r,b=rows(exp,'radius'),rows(exp,'ordinary')
            learned.append([label,desc,f'{rate(b):.2f}',f'{rate(r):.2f}',diff(r,b),diff(r,rows(exp,'foreign')),
                            diff(r,rows(exp,'cycle' if desc=='起点' else 'zero'))])
            if exp['external']:
                assert set(exp['external']).isdisjoint(set(state['test'])|set(state['train']))
                e,c=[[o['extra'] for o in arr] for arr in (r,b)]
                second.append([label,desc,len(exp['external']),diff(e,c)])
        a,b=rows(budget,'radius'),rows(budget,'ordinary')
        budget_rows.append([label,diff(a,b),diff(a,rows(budget,'gated')),diff(a,rows(budget,'foreign')),
                            f"{np.mean([r['gradient_ratio'] for r in a]):.3f}"])
        def conditional(mode,panel,reader='backward'):
            return [conf['seeds'][str(s)][reader][mode][panel] for s in SEEDS]
        natural=conditional('conditional','factual')
        physical=conditional('conditional','physical')
        coverage.append([label,aggregate(natural,'group_coverage'),aggregate(physical,'coverage'),
                         aggregate(physical,'group_coverage'),aggregate(physical,'moved'),aggregate(physical,'worse'),
                         diff(physical,[conf['base']]*3)])
        controls.append([label,diff(physical,conditional('global','physical')),diff(physical,conditional('rescaled','physical')),
                         diff(physical,conditional('conditional','physical','identity'))])
    cold={stem:horizon_results(stem) for stem in ('backcast','action-witness','backcast-entries')}
    for i in range(len(SEEDS)):
        reference=cold['backcast'][i]['arms']['ordinary']
        for kind in ('action-witness','backcast-entries'):
            arm=cold[kind][i]['arms']['ordinary']
            for t in range(1,6):
                for ext in (False,True):
                    get=lambda v:(v['extra'] if ext else v)['horizons'][str(t)]['rollout']
                    for key in ('correct','trials'):
                        np.testing.assert_array_equal(get(arm)[key],get(reference)[key])
    native=load('short-fork-native')
    native_curves=[]
    for subset,group in ((slice(16,None),cold['backcast'][0]['test']),(slice(0,16),cold['backcast'][0]['extra_test'])):
        assert native['groups'][subset]==group
        def pick(row):
            return {k:v[subset] for k,v in row.items()}
        for t in (1,2,3,4,5):
            s=native['horizons'][str(t)]
            one=pick(s['rollout'])
            native_curves.append([len(group),t,f'{rate([one]):.2f}',diff([one],[pick(s['shuffle'])]),f"{rate([pick(s['images'])]):.2f}"])
    curves,ablation=[],[]
    for stem,packs in cold.items():
        other={'backcast':'起点总量','action-witness':'动作总量','backcast-entries':'起点逐坐标'}[stem]
        main='entries' if stem=='backcast-entries' else 'radius'
        for extra in (False,True):
            def series(mode,t,k='rollout'):
                rows=[p['arms'][mode] for p in packs]
                return [(r['extra'] if extra else r)['horizons'][str(t)][k] for r in rows]
            for t in (1,2,3,4,5):
                r,b=series(main,t),series('ordinary',t)
                curves.append([other,16 if extra else 32,t,int(sum(b[0]['trials'])),f'{rate(b):.2f}',f'{rate(r):.2f}',
                               diff(r,b),diff(b,series('ordinary',t,'shuffle')),f"{rate(series('ordinary',t,'images')):.2f}"])
            r=series(main,5)
            if stem=='backcast-entries':
                ablation.append([other,16 if extra else 32,' / '.join(f'{rate([v]):.2f}' for v in r),
                                 diff(r,series('permuted_entries',5)),diff(r,series('identity_entries',5)),
                                 diff(r,series('undershoot',5))])
                continue
            ablation.append([other,16 if extra else 32,' / '.join(f'{rate([v]):.2f}' for v in r),
                             diff(r,series('foreign',5)),diff(r,series('cycle' if stem=='backcast' else 'zero',5)),
                             diff(r,series('center' if stem=='backcast' else 'symmetric',5))])
    intro=r"""# LeWM 能否用已经知道的事实校正中间预测？

**结论。** 训练视频能告诉我们，某次动作实际允许多大的逆向误差。有真值时，逐坐标校正把 PushT 和 Cube 的下一步双目标动作选择正确率分别提高 2.05 和 4.12 个百分点。对同一批轨迹只提供一个总半径，收益降至 0.26 和 0.54 个百分点。把逐坐标约束作为训练损失后，四个部署模型相对普通两步的差值落在 −0.06 至 +0.02 个百分点。额外 25 个 PushT 起点的五步结果下降 0.99 个百分点。数学保证覆盖了中间潜变量的误差，实际训练尚未获得可用于规划的稳定增益。

前一轮发现，PushT 可以借用同起点另一动作的误差作校准，Cube 对自身误差的真实修正很敏感，但不能照搬另一动作的修正量。本轮问：只利用当前动作确实发生、起点确实已知这两件事，能否在已有训练日志中识别一部分修正方向和幅度？

## 一个能证伪预测的约束

令 \(p\) 为预测的中间状态，\(z\) 为训练视频中真实中间帧的编码，\(w\) 为事先已知的量。对固定的动作和历史，训练侧拟合关于候选中间状态的仿射函数 \(g(v)\)。分别检验两种读法。第一种从候选中间帧和实际动作回推起点；第二种从起点与候选中间帧反推已执行的动作。两种读出都只用真实训练转移拟合。

直接要求 \(g(p)=w\) 假设了读出能从真实后继精确恢复过去。我们改用本条真实转移作参照：记 \(r(v)=\|g(v)-w\|/\sqrt{\dim w}\)，仅当 \(r(p)>r(z)\) 时进行约束。这同时允许环境或表示丢失信息，也允许反向读出自身有误差。给定真实半径时，集合 \(\{v:r(v)\le r(z)\}\) 一定包含真实中间帧。

取 \(n=\nabla r(p)/\|\nabla r(p)\|\)，令 \(\ell=[r(p)-r(z)]_+/\|\nabla r(p)\|\)，并定义 \(p'=p-\ell n\)。若梯度为零则保持原预测。由于仿射函数的范数是凸函数，只要 \(\ell>0\)，就有 \(n^\top(p-z)\ge\ell\)，因此

\[
\|p'-z\|^2\le\|p-z\|^2-\|p'-p\|^2.
\]

这个不等式逐样本成立。它约束中间潜变量的欧氏误差；下一步的非线性预测和两个动作之间的物理排序不在结论之内。任意大于等于 \(r(z)\) 的半径也满足此结论。用测试真实中间帧提供半径的实验仅用于检验方向和幅度，用训练半径学习前向预测器时，原推理图不加模块。

## 真值半径的干预

四个部署模型各用 112 条原日志拟合反向读出，在独立 48 个起点、每起点六条真实动作分支上单独修正中间状态。后续预测器相同。动作分数要求一对候选动作对另外两个目标作出正确且相反的选择。下表正值表示误差下降或选择正确率提高；区间按起点配对重抽 5,000 次。

"""
    doc=intro+table(['任务','反推对象','中间误差降幅 (%)','动作选择变化 (pp)'],oracle)
    doc+="""

把所有坐标压成一个总量，可能让不同坐标的误差互相抵消。进一步对每个读出坐标限制其绝对误差不能超过真实转移在该坐标上的绝对误差。每个限制都是包含真实后继的两平行超平面之间的区域。按固定顺序逐个作正交投影，一次扫描中的每一步都不会拉远与真值的距离。逐坐标诊断每个候选用到了多个未来标量，信息量高于总半径诊断。下表还给出只透露一个最大标准化误差、将全部读出坐标正交旋转后再逐坐标校正（三个固定旋转取平均），以及打乱同一候选各坐标标准化容差的对照。

"""
    doc+=table(['任务','反推对象','逐坐标中间误差降幅 (%)','逐坐标减原模型 (pp)','单一最大值减原模型 (pp)','旋转后逐坐标减原模型 (pp)','逐坐标减错配坐标 (pp)'],strip_diag)
    doc+="""

为何逐坐标真值比一个半径强？一个半径只透露残差的长度。若对所有单位方向都透露真实残差投影的绝对值，要求每个预测投影均不超界，则预测残差必须落在真实残差和其相反数之间的线段上。证明只需先取与真实残差垂直的方向，再取平行方向。有限坐标只是这组约束的一部分，但已经透露了真实残差如何分布在各个方向。PushT 和 Cube 的增益在换随机正交基后仍可见，无法把它归因于原编码器某组坐标具有特定物理含义。
"""
    doc+="""

## 正式放进训练信号后

每组共用三种子、96 次更新、每批 24 条轨迹。训练时反向读出只在另一半轨迹上拟合。起点约束在普通两步损失上加入超过真实半径的距离平方；动作约束则将上式校正后的中间值停止梯度，作为前向预测头的辅助目标。部署模型仅微调最后一层。错配只打乱真实半径，零半径对照始终要求回到起点或恢复动作。这里的起点与动作两种读法用了不同的辅助梯度尺度，不能用列间差值归因于读出类型。

"""
    doc+=table(['任务','反推对象','普通两步 (%)','真实半径训练 (%)','减普通 (pp)','减错配半径 (pp)','减零半径 (pp)'],learned)
    doc+='\n\nPushT 的另 25 个起点使用原日志五步八候选；Cube 的另 48 个起点使用两步六候选。\n\n'
    doc+=table(['任务','反推对象','额外起点','减普通 (pp)'],second)
    doc+="""

对应的逐坐标训练辅助项为各坐标正超额平方的均值，即只对预测回推残差的绝对值超过真实回推残差绝对值的部分作惩罚。附加项使用原始训练视频，不在推理中添加投影。错配对照打乱样本的整组容差；方向反转对照惩罚回推残差过小。最后一列将附加梯度配至中间帧监督梯度范数的 25%，倍率最多 100。

"""
    doc+=table(['任务','逐坐标训练减普通 (pp)','减错配样本 (pp)','减直接用上一帧 (pp)','减反转方向 (pp)','匹配梯度后减普通 (pp)'],strip_train)
    doc+='\n\n'+table(['复核任务','额外起点','逐坐标训练减普通 (pp)'],strip_ext)
    doc+="""

再把各动作约束的辅助梯度，在预测头权重上配至同一中间帧普通 MSE 梯度范数的 25%，倍率最多 100。另设对照，对完全相同的触发样本直接监督整个中间误差。最后一列为实际达到的梯度比。这项对照检验微小训练差异是否仅由附加项过弱解释。

"""
    doc+=table(['任务','减普通 (pp)','减相同样本全误差 (pp)','减错配半径 (pp)','实测梯度比'],budget_rows)
    doc+="""

## 规划时能否取得可靠的半径？

使用分开的 48 条日志拟合反向读出、32 条拟合真实半径的对数线性尺度、32 条校准倍率。尺度输入只含预测时可见的回推误差、预测位移、上一段已观测回推误差、上一段实际位移和当前动作幅度。对每个校准轨迹取两个窗口的最大标准化误差，使用 split conformal 的有限样本 90% 分位次序统计量。其覆盖解释需要校准和测试轨迹可交换，不能自动延伸到每个起点的六个干预动作。按种子汇报平均实测比例；各组拟合数据量与上面的 112 条全量诊断不同。[Split conformal 的适用条件](https://arxiv.org/abs/1604.04173)

"""
    doc+=table(['任务','新日志两窗全覆盖 (%)','实测单分支覆盖 (%)','同起点六分支全覆盖 (%)','实际发生修正 (%)','修正后中间误差上升 (%)','动作选择减原模型 (pp)'],coverage)
    doc+='\n\n下表检验可见信息的条件半径相对单一全局半径、错配起点的条件半径，以及直接将上一帧当作回推预测的效果。\n\n'
    doc+=table(['任务','减全局半径 (pp)','减错配半径 (pp)','减复制上一帧对照 (pp)'],controls)
    doc+="""

## PushT 像素从头训练与按时距的物理选择

203,390 参数的紧凑 LeWM 使用 64 个训练姿态，每姿态六条原始轨迹。三个种子分别共享 768 步普通训练与优化器状态，每个训练臂再做 256 步。反向读出每 16 步用另一半训练姿态最近最多 24 批的真实编码重新拟合；读出和真值半径停止梯度。前向网络的参数全部参与普通训练。测试来自 32 个主姿态和另外 16 个姿态，每个候选从同一张起点图滚动到第 1–5 步。各时间点的物理距离直接读取原压缩数据的实测状态，核对了起点一致性和第五步与原终点表的一致性。不同时间点的合格动作比较数会变，不能把两行正确率的差直接归因为误差传播。32 个主姿态上，普通紧凑模型的第一步正确率为 5.12%，与打乱动作的差为 +0.67 个百分点，区间跨零；原部署模型在完全相同的第一步比较中为 43.26%，与打乱动作相差 +24.03 个百分点。由此可见，紧凑模型从第一步开始就难以分辨动作，该局限影响对小试验的解读。

"""
    doc+=table(['反推对象','测试起点','步数','合格比较','普通 (%)','真实半径 (%)','减普通 (pp)','普通减打乱动作 (pp)','真实图像 (%)'],curves)
    doc+='\n\n相同训练预算下的五步对照。对照 A 在两个总量实验中使用零半径，在逐坐标实验中直接使用上一帧。对照 B 分别为匹配完整回推向量、沿同方向监督有符号误差、反转惩罚方向。\n\n'
    doc+=table(['反推对象','起点','各训练种子正确率 (%)','减错配半径 (pp)','减对照 A (pp)','减对照 B (pp)'],ablation)
    doc+='\n\n同一批起点、动作、真实图像和物理判据下，原部署 PushT 检查点的结果如下。可据此判断小模型与原部署模型在这套试验中的动作辨别能力。\n\n'
    doc+=table(['测试起点','步数','原部署模型 (%)','减打乱动作 (pp)','真实图像 (%)'],native_curves)
    doc+="""

**与已有工作的区别。** PlayVirtual 已使用前向、反向动力学和循环一致性训练潜在表示。此处可单独检验的设想，是把真实转移自身的回推误差作为该样本的容许半径，并测试超出半径的预测能否获得有用修正。几何证明使用标准凸性，覆盖校准使用标准 split conformal。现有小试验没有覆盖原论文规模的训练、闭环规划成功率或与 SADL 的同条件比较。本项目的物理测试起点用于多轮探索，置信区间也不包含选题和训练种子的外推不确定性。[PlayVirtual](https://proceedings.neurips.cc/paper/2021/file/2a38a4a9316c49e5a833517c45d31070-Paper.pdf)

[起点约束训练](training-study/backcast_radius.py) · [动作约束训练](training-study/action_witness_radius.py) · [测试时可用的半径](training-study/backcast_certificate.py) · [从像素开始训练](training-study/protected_pixels.py) · [原数据各时距物理距离](training-study/short_fork_distances.py)
"""
    return doc


if __name__=='__main__':
    path=HERE.parent/'LeWM-用真实转移校准逆向一致性.md'
    path.write_text(report(),encoding='utf8')
    print(path)
