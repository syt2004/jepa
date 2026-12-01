"""Does equal fractional repair on logs transfer to action comparisons at a common start?"""
import json
import sys

import numpy as np
import torch

from decision_path import shared, native_bank, model_for, HERE
from forecast_rotation import training_data
from spatial_current import scoring
from virtual_calls import predictor, setup, test_bank


def directions(model, h, a, weights):
    f, second = setup(model, h, a)
    mid = (f @ weights.T).float().detach().requires_grad_()
    g = second(mid)
    prediction = g @ weights.T
    residual = h[:, 3].double() - prediction.detach()
    upstream, = torch.autograd.grad(prediction, mid, residual)
    energy = residual.square().sum(1)
    assert energy.min() > 0
    left, right = upstream.double()/energy[:, None], residual/energy[:, None]
    g = g.detach()
    cross = (left @ right.T)*(f @ g.T)
    kernel = (left @ left.T)*(f @ f.T) + (right @ right.T)*(g @ g.T) + cross + cross.T
    inverse = torch.linalg.pinv(kernel, hermitian=True, rtol=1e-10)
    one = torch.ones_like(energy)
    targets = dict(fraction=one, distance=energy.rsqrt(), shuffled=(kernel @ energy).roll(1))
    coefficients = {k:inverse @ v for k,v in targets.items()}
    coefficients.update(ordinary=energy, log_error=one)
    steps = {k:(left*v[:,None]).T @ f + (right*v[:,None]).T @ g for k,v in coefficients.items()}
    fit = kernel @ coefficients['fraction']
    return steps, float((fit-1).abs().max())


def run(task):
    banks = {'eight': shared(task), 'twelve': native_bank(task)}
    ids,z,u = training_data(task, set().union(*(set(b[0]) for b in banks.values())))
    model = model_for(task,u.shape[-1]//5).eval().requires_grad_(False)
    head = model.pred_proj.net[-1]
    weights = torch.cat((head.weight,head.bias[:,None]),1).detach().double()
    tests = {k:test_bank(model,b,weights) for k,b in banks.items()}
    rows = []
    for seed in (1627,2999,4969,7481):
        random = torch.Generator().manual_seed(seed)
        order = torch.randperm(len(ids),generator=random)
        times = torch.randint(z.shape[1]-3,(len(ids),1),generator=random)+torch.arange(4)
        h,a = z[order[:,None],times],u[order[:,None],times[:,:3]]
        steps, deviation = directions(model,h[:64],a[:64],weights)
        cal = predictor(model,h[64:],a[64:],weights)
        row = dict(fit=ids[order[:64]].tolist(),cal=ids[order[64:]].tolist(),
                   fit_max_deviation=deviation,arms={})
        with torch.no_grad():
            old = cal(0,0)
            rms = lambda v:v.square().mean().sqrt()
            budget = .05*rms(old-h[64:,3])
            for name,step in steps.items():
                step = step / step.norm()
                for _ in range(4):
                    step = step * (budget/rms(cal(step,step)-old).clamp_min(1e-16))
                record = dict(cal_rms_ratio=float(rms(cal(step,step)-old)/budget))
                for tag,(_,y,phys,call) in tests.items():
                    native, pred = call(0,0), call(step,step)
                    residual = y-native
                    fraction = ((pred-native)*residual).sum(-1)/residual.square().sum(-1).clamp_min(1e-20)
                    err = pred-y
                    centered = err-err.mean(1,keepdim=True)
                    cost = (pred[:,:,None]-y[:,None]).square().mean(-1).numpy()
                    score = scoring(cost,phys)
                    for field in ('correct','count'):
                        score[field] = np.where(np.ptp(phys,axis=(1,2))>1e-10,score[field],0).tolist()
                    record[tag] = dict(score=score,mean=fraction.mean(1).tolist(),
                                      spread=fraction.std(1,unbiased=False).tolist(),
                                      contrast=centered.square().mean((1,2)).tolist())
                row['arms'][name] = record
        rows.append(row)
    result = dict(test={t:b[0] for t,b in tests.items()},splits=rows)
    (HERE/f'fractional-progress-{task}.json').write_text(json.dumps(result,allow_nan=False))


if __name__=='__main__':
    torch.set_num_threads(1)
    run(sys.argv[1])
