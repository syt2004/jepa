"""Measure temporal variance credit in the official one-step loss at training batch size."""
import json
import sys

import torch

from method_pilot import HERE
from protected_pixels import SIGReg
from temporal_batch_probe import collect


def gradients(model,cls,a,reg,mask_seed,regularizer_seed):
    torch.manual_seed(mask_seed)
    x = cls.detach().requires_grad_()
    z = model.projector(x.flatten(0,1)).reshape_as(x)
    state, y = z[:,:3], z[:,1:]
    p, q = (model.predict(state,a[:,:3]) for _ in range(2))
    same = ((p-y).square().mean()+(q-y).square().mean())/2
    noise = (p-q).square().mean()/2
    torch.manual_seed(regularizer_seed)
    loss = same+.09*reg(z.transpose(0,1))
    # Only upstream of the history input; the target's own derivative is unchanged.
    variance = torch.autograd.grad(noise,state,retain_graph=True)[0]
    params = [x,*model.projector.parameters()]
    remove = torch.autograd.grad(state,params,grad_outputs=variance.detach(),retain_graph=True)
    ordinary = torch.autograd.grad(loss,params)
    return {k:(values[0].detach().double().flatten(),torch.cat([v.detach().flatten() for v in values[1:]]).double())
            for k,values in [('removed',remove),('ordinary',ordinary)]}


def run(task):
    model,cls,actions,ids = collect(task)
    # The CLS and action features are cached at their deployed values, as in the other local probes.
    model.projector.train().requires_grad_(True)
    model.predictor.train()
    model.pred_proj.train()
    reg = SIGReg(num_proj=1024)
    logs = []
    for batch in range(6):
        ix = torch.randperm(len(ids),generator=torch.Generator().manual_seed(9267+batch))[:128]
        slots = torch.randint(2,(len(ix),1),generator=torch.Generator().manual_seed(5815+batch))+torch.arange(4)
        frames = cls[ix[:,None],slots]
        act = actions[ix[:,None],slots[:,:3]]
        pair = [gradients(model,frames,act,reg,21459+2*batch+j,31759+batch) for j in range(2)]
        row = {}
        for index,key in enumerate(('cls','projector')):
            r,s = [v['removed'][index] for v in pair]
            g,h = [v['ordinary'][index] for v in pair]
            row[key] = {'bias_product':float(r@s),'ordinary_product':float(g@h),
                        'removed_squared':float((r@r+s@s)/2),'ordinary_squared':float((g@g+h@h)/2)}
        logs.append(row)
    summary = {}
    for k in logs[0]:
        total = {j:sum(row[k][j] for row in logs) for j in logs[0][k]}
        summary[k] = {'systematic_energy_pct':100*total['bias_product']/total['ordinary_product'],
                      'two_draw_rms_pct':100*(total['removed_squared']/total['ordinary_squared'])**.5}
    out = {'batches':6,'batch_size':128,'summary':summary,'moments':logs}
    (HERE/f'dropout-native-batch-{task}.json').write_text(json.dumps(out,allow_nan=False))
    print(task,summary,flush=True)


if __name__=='__main__':
    torch.set_num_threads(2)
    for task in sys.argv[1:]:
        run(task)
