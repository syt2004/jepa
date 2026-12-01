"""Exact Gaussian counterexample with a normalized one-dimensional observation encoder."""
from itertools import product
import json

import numpy as np


def covariance(signs,gain):
    # X_(t+1) = gain*a_t*X_(t-1) + independent noise of variance 1-gain**2.
    mat=np.eye(4)
    mat[0,2]=mat[2,0]=gain*signs[1]
    mat[1,3]=mat[3,1]=gain*signs[2]
    return mat


def paths(angles,gain=.99,persistent=.9):
    angles=np.asarray(angles)
    c,s=np.cos(angles)[:,None,None],np.sin(angles)[:,None,None]
    nuisance=persistent**np.abs(np.arange(4)[:,None]-np.arange(4))
    result=np.zeros((len(angles),3,3))
    for signs in product((-1,1),repeat=3):
        signal=covariance(signs,gain)
        gram=c*c*signal+s*s*nuisance
        cross=c*s*(nuisance-signal)
        for j in range(3):
            hist=slice(2-j,3)
            beta=np.linalg.solve(gram[:,hist,hist],gram[:,hist,3,None])[:,:,0]
            gain_term=(beta*cross[:,hist,3]).sum(1)
            risk=1-(beta*gram[:,hist,3]).sum(1)
            context=2*(np.einsum('bi,bij,bj->b',beta,cross[:,hist,hist],beta)-gain_term)
            target=-2*gain_term
            result[:,j]+=np.stack((risk,context,target),1)/8
    return result


if __name__=='__main__':
    angles=np.linspace(0,np.pi/2,2001)
    result=paths(angles)
    risk=result[:,:,0].mean(1)
    deriv=result[:,:,1:].sum(2).mean(1)
    np.testing.assert_allclose(deriv[2:-2],np.gradient(risk,angles)[2:-2],atol=.0002,rtol=.002)
    out={'coordinate_risks':{'action':result[0,:,0].tolist(),'nuisance':result[-1,:,0].tolist()},
         'global_risk_minimum_action_fraction':float(np.cos(angles[risk.argmin()])**2),'basins':{}}
    for name,field in [('ordinary',deriv),('long',result[:,:,1].mean(1)+result[:,-1,2]),
                       ('short',result[:,:,1].mean(1)+result[:,0,2])]:
        # Interior equilibria and descent signs on the grid, with the isolated
        # source/target cotangents evaluated at the exact optimal predictor.
        change=np.flatnonzero(np.sign(field[1:-2])!=np.sign(field[2:-1]))+1
        out['basins'][name]={'interior_equilibria_degrees':np.rad2deg(angles[change]).tolist(),
                            'initial_angles_descending_toward_action_pct':float(100*np.mean(field[1:-1]>0))}
    from pathlib import Path
    (Path(__file__).parent/'history-target-example.json').write_text(json.dumps(out,indent=2,allow_nan=False))
    print(out)
