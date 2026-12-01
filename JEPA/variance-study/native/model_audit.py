"""Natural PushT outcomes and held-out residual calibration with fixed family split."""
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parents[1]/'le-wm'))
from local_cpu import DATA, load_model


def sq(x):
    return np.square(x.astype('float64')).sum(-1)


def calibrate(feature, error, train, test):
    cuts = np.quantile(feature[train], [1/3,2/3])
    bins = np.searchsorted(cuts,feature)
    average = error[train].mean()
    levels = np.array([error[train & (bins==j)].mean() for j in range(3)])
    estimated = levels[bins]
    se = (estimated[test]-error[test])**2
    baseline = (average-error[test])**2
    rng = np.random.default_rng(683)
    boot = rng.choice(len(se), size=(10000,len(se)))
    skill_boot = 1-se[boot].mean(1)/baseline[boot].mean(1)
    return dict(train=int(train.sum()),test=int(test.sum()),cutoffs=cuts.tolist(),train_bin_mean=levels.tolist(),
                test_bin_count=[int((test & (bins==j)).sum()) for j in range(3)],
                test_bin_mean=[float(error[test & (bins==j)].mean()) for j in range(3)],
                heldout_error_mean=float(error[test].mean()),heldout_estimate_mean=float(estimated[test].mean()),
                mse_skill=float(1-se.mean()/baseline.mean()),mse_skill_ci95=np.quantile(skill_boot,[.025,.975]).tolist())


@torch.inference_mode()
def main():
    before = time.perf_counter()
    torch.set_num_threads(4)
    model = load_model(DATA/'weights.pt').eval()
    raw = np.load(HERE/'pusht_family_frames.npz')
    rows, pics = raw['selected'], raw['pixels']
    reset, mid = raw['reset'], raw['mid']
    table = np.load(HERE.parent/'pusht/expert.npz')
    action = table['action']
    scaler = json.loads((HERE/'pusht_scaler.json').read_text())
    action = ((action - scaler['mean'])/scaler['std']).astype('float32')
    mean = torch.tensor([.485,.456,.406])[None,:,None,None]
    std = torch.tensor([.229,.224,.225])[None,:,None,None]
    codes = []
    for i in range(0,len(pics),12):
        x = torch.from_numpy(pics[i:i+12]).permute(0,3,1,2).float()/255
        codes.append(model.encode({'pixels':((x-mean)/std).unsqueeze(1)})['emb'][:,0].numpy())
    codes = np.concatenate(codes)

    def z(ind):
        at = np.searchsorted(rows, ind)
        assert (rows[at]==ind).all()
        return codes[at]

    def predictions(start, history, obs_start=None):
        obs_start = start if obs_start is None else obs_start
        context = z(obs_start[:,None]+np.arange(history)*5)
        controls = action[start[:,None]+np.arange(5*(history+4))].reshape(len(start),history+4,10)
        roll = []
        for i in range(0,len(start),24):
            inp = torch.tensor(context[i:i+24])
            acts = model.action_encoder(torch.tensor(controls[i:i+24]))
            steps = []
            for step in range(5):
                end = history+step
                pred = model.predict(inp[:,-3:], acts[:,max(0,end-3):end])[:,-1:]
                inp = torch.cat((inp,pred),1)
                steps.append(pred[:,0].numpy())
            roll.append(np.stack(steps,axis=1))
        return np.concatenate(roll)

    midpoint = predictions(mid,3)
    predicted = predictions(reset.flatten(),1)[:,-1].reshape(*reset.shape,-1)
    common = predictions(reset.flatten(),1,np.repeat(reset[:,0],reset.shape[1]))[:,-1].reshape(*reset.shape,-1)
    realized = z(reset+25)
    goal = realized[:,0:1]
    point = sq(predicted[:,1:]-goal)
    cost = sq(realized[:,1:]-goal)
    reset_hashes = [[hashlib.sha256(pics[i]).hexdigest() for i in family]
                    for family in np.searchsorted(rows,reset)]
    matched = np.array([len(set(h))==1 for h in reset_hashes])
    def ranking(points, costs, masks):
        suboptimal, frac, base, span = [], [], [], []
        for p,c,mask in zip(points,costs,masks):
            if sum(mask)<2:
                continue
            p,c = p[mask],c[mask]
            tol = 1e-8*max(1,c.max())
            delta = c[p.argmin()]-c.min()
            span.append(np.ptp(c))
            suboptimal.append(delta>tol)
            frac.append(delta/span[-1] if span[-1]>tol else 0.)
            base.append((c.mean()-c.min())/span[-1] if span[-1]>tol else 0.)
        return dict(n=len(span),model_suboptimal=int(sum(suboptimal)),normalized_regret=float(np.mean(frac)),
                    random_normalized_regret=float(np.mean(base)),median_cost_range=float(np.median(span)))
    allmasks=np.ones(cost.shape,bool)
    masks=[]
    for hashes in reset_hashes:
        candidates=np.array(hashes[1:])
        groups,counts=np.unique(candidates,return_counts=True)
        masks.append(candidates==groups[counts.argmax()])
    train = np.zeros(len(mid),bool)
    train[np.random.default_rng(1121).permutation(len(mid))[:len(mid)//2]] = True
    test = ~train
    summary = dict(n_pose_families=len(mid),n_rollouts=reset.size,n_distinct_rgb_indices=len(pics),
                   all_five_matched_reset_images=int(matched.sum()),
                   per_episode_initial_rgb=ranking(point,cost,allmasks),
                   common_reference_initial_rgb=ranking(sq(common[:,1:]-goal),cost,allmasks),
                   exactly_equal_candidate_rgb=ranking(point,cost,masks),
                   median_reset_model_squared_residual=float(np.median(sq(predicted-realized))),
                   checkpoint_sha256=hashlib.sha256((DATA/'weights.pt').read_bytes()).hexdigest())
    for horizon,step in [(5,0),(25,4)]:
        estimate = midpoint[:,step]
        endpoint = z(mid+10+horizon)
        error = sq(estimate-endpoint)
        feature = sq(estimate-z(mid+10))
        summary[f'calibration_{horizon}'] = calibrate(feature,error,train,test)
    np.savez_compressed(HERE/'pusht_model_audit.npz',rows=rows, codes=codes, reset=reset, mid=mid,
                        episodes=raw['episodes'], predicted=predicted,realized=realized, midpoint=midpoint,
                        point=point,cost=cost,common=common,exact_candidate_mask=masks,
                        matched_reset=matched,calibration_train=train)
    summary['cpu_wall_seconds'] = time.perf_counter()-before
    (HERE/'pusht_model_audit.json').write_text(json.dumps(summary,indent=2))
    print(json.dumps(summary),flush=True)


if __name__ == '__main__':
    main()
