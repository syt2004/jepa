"""Four-frame pixel pilot of weighting action exchanges by their assignment odds."""
import json
import sys

import numpy as np
import torch

from action_frame_coordinates import run as render
from assignment_credit import extra,fit_law,get_stats,predict_with_stats,weights
from channel_reference import prepare
from elapsed_action_pilot import assess
from method_pilot import HERE,ROOT
from protected_pixels import images,make_model,resize,SIGReg


def run(task,center=False,turn=False):
    px,raw,ids,old,old_bank=prepare(task)
    x=resize(px[:64])
    if turn:
        from turn_credit import attach,held_forecast
        test_frames=resize(px[64:])
    del px
    previous=json.loads((HERE/f'contrast-credit-pixels-{task}.json').read_bytes())
    prior=json.loads((HERE/f'bracket-repeat-{task}.json').read_bytes())
    blocked=set(ids[:64])|set(old)|set(previous['new'])|set(prior['held'])
    held,start,_,end,cmd,dist=render(task,True,blocked,return_images=True,
             replay_source=ROOT/'timing'/task/'observations.npz',menu_seed=311039)
    assert set(held).isdisjoint(blocked)
    cmd=torch.from_numpy(cmd)
    torch.testing.assert_close(cmd[:,:,0],cmd[:,:1,0].expand_as(cmd[:,:,0]))
    torch.testing.assert_close(cmd[:,:,1],cmd[:1,:,1].expand_as(cmd[:,:,1]))
    bank=(resize(torch.from_numpy(start)[:,None]),cmd[:,0,:1],cmd[0,:,1],resize(torch.from_numpy(end)),
          torch.from_numpy(dist))
    del start,end
    folds=(torch.arange(64)>=32).long()
    laws=[fit_law(raw[:64][folds!=i]) for i in (0,1)]
    pair=torch.arange(16)^1
    seeds=(509,1433,2503,4253)
    methods=('orthogonal','marginal') if center else ('native','two_step','balanced','uniform','wrong_weight')
    if turn:
        methods=('two_step','turn','shuffle','erase')
    result={m:[] for m in methods}
    probability=[]
    for seed in seeds:
        gen=torch.Generator().manual_seed(seed+137)
        batches=[]
        for _ in range(48):
            ii=torch.cat((torch.randperm(32,generator=gen)[:8],32+torch.randperm(32,generator=gen)[:8]))
            t=torch.randint(3,(16,1),generator=gen)+torch.arange(4)
            a=raw[ii[:,None],t[:,:3]]
            w=weights(laws,folds[ii],a[:,1],a[:,2],pair)
            torch.testing.assert_close(w,w[pair])
            probability.extend(w[::2].tolist())
            batches.append((ii,t,w))
        for mode in methods:
            monitor=[]
            torch.manual_seed(seed)
            model=make_model(raw.shape[-1])
            opt=torch.optim.AdamW(model.parameters(),lr=4e-4,weight_decay=.001)
            reg=SIGReg(num_proj=128)
            for j,(ii,t,w) in enumerate(batches):
                torch.manual_seed(seed*379+j)
                model.train()
                visual,pred=model.projector.net,model.pred_proj.net
                vs,ps=get_stats(visual),get_stats(pred)
                frames=images(x[ii[:,None],t]).flatten(0,1)
                token=model.encoder(frames,interpolate_pos_encoding=True).last_hidden_state[:,0]
                v=visual[0](token)
                z=visual[1:](v).reshape(16,4,-1)
                raw_batch=raw[ii[:,None],t[:,:3]]
                u=model.action_encoder(raw_batch)
                p=model.predict(z[:,:3],u)
                loss=(p-z[:,1:]).square().mean()+.09*reg(z.transpose(0,1))
                if mode=='two_step' or turn:
                    model.pred_proj.eval()
                    mid=model.predict(z[:,:2],u[:,:2])[:,-1:]
                    if turn and mode!='two_step':
                        attach(model,z,u,mid,mode,monitor)
                    end=model.predict(torch.cat((z[:,:2],mid),1),u)[:,-1]
                    loss=loss+(end-z[:,3]).square().mean()
                elif mode!='native':
                    frozen=predict_with_stats(visual,v,vs).reshape_as(z)
                    loss=loss+extra(model,frozen,u,w,pair,ps,mode,raw_batch)
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
                opt.step()
            row=dict(old=assess(model,old_bank),new=assess(model,bank))
            if turn:
                row.update(forecast=held_forecast(model,test_frames,raw[64:]),gradient_change=monitor)
            result[mode].append(row)
        print(task,seed,flush=True)
    result=dict(seeds=seeds,train=ids[:64].tolist(),old=old.tolist(),new=list(held),steps=48,runs=result,
                weight_quantiles=np.quantile(probability,[0,.1,.5,.9,1]).tolist(),mean_weight=np.mean(probability))
    stem='assignment-orthogonal' if center else 'assignment-pixels'
    if turn:
        stem='turn-credit-pixels'
        result['forecast_ids']=ids[64:].tolist()
    (HERE/f'{stem}-{task}.json').write_text(json.dumps(result,allow_nan=False))


if __name__=='__main__':
    torch.set_num_threads(1)
    run(sys.argv[1],'--center' in sys.argv[2:],'--turn' in sys.argv[2:])
