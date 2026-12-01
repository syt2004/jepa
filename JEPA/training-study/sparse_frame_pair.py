"""All frames participate in prediction. Only a sampled pair retains visual activations."""
from itertools import combinations

import torch


PAIRS = torch.tensor(list(combinations(range(4),2)))


def patch_features(model, frames):
    return model.encoder(frames,interpolate_pos_encoding=True).last_hidden_state[:,0]


def route(features, pair, mode):
    n,t,_ = features.shape
    ids = torch.arange(n,device=features.device)
    i,j = pair.unbind(1)
    detached = features.detach()
    di = features[ids,i]-detached[ids,i]
    dj = features[ids,j]-detached[ids,j]
    mask_i = torch.nn.functional.one_hot(i,t)[:,:,None]
    mask_j = torch.nn.functional.one_hot(j,t)[:,:,None]
    if mode=="uniform":
        change = t/2*(mask_i*di[:,None]+mask_j*dj[:,None])
    else:
        change = ((di+dj)/2)[:,None]
        if mode=="pair":
            change = change+((t-1)/2)*(mask_i-mask_j)*(di-dj)[:,None]
        elif mode!="pooled":
            raise ValueError(mode)
    return detached+change


def encode(model,px,pair,mode):
    n,t = px.shape[:2]
    if mode=="full":
        f = patch_features(model,px.flatten(0,1)).reshape(n,t,-1)
    else:
        active = (t*torch.arange(n,device=px.device)[:,None]+pair).flatten()
        flat = px.flatten(0,1)
        missing = torch.ones(len(flat),device=px.device,dtype=torch.bool)
        missing[active] = False
        with torch.no_grad():
            no_graph = patch_features(model,flat[missing])
        keep = patch_features(model,flat[active])
        order = torch.cat((active,missing.nonzero().flatten())).argsort()
        f = torch.cat((keep,no_graph))[order].reshape(n,t,-1)
        f = route(f,pair,mode)
    return model.projector(f.flatten(0,1)).reshape(n,t,-1)
