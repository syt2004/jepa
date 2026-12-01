"""Native one-step training with factual residual transfer calibrated on independent logged episodes."""
import sys
import torch

from action_residual_reliability import calibrate,logged
from factual_action_anchor_dynamics import run


def prepare(model,z,u):
    x,r=logged(model,z,u)
    rate,witness,_=calibrate(x,r)
    intercept,slope=witness
    def objective(m,states,controls,arm):
        ac=m.action_encoder(controls)
        p=m.predict(states[:,:3],ac)
        counter=torch.cat((ac[:,:2],ac[:,2:].roll(1,0)),1)
        alt=m.predict(states[:,:3],counter)[:,-1]
        err=p-states[:,1:]
        native=err.square().mean()
        residual=err[:,2].detach()
        if arm=='one':
            return native+0*alt.mean()
        # Move a fraction of the last factual gradient to the counterfactual action.
        # Independent target construction cannot send gradients through its own residual.
        strength=.5 if arm=='half' else rate
        if arm=='wrong_start':
            borrowed=residual.roll(1,0)
        elif arm=='witness':
            borrowed=(intercept+slope*(p[:,1]-states[:,2]).detach().double()).to(p)
        else:
            borrowed=residual
        if arm=='witness':
            # Variance-reduction control. Remove and restore the identical pre-action signal.
            delta=((alt-p[:,2])*borrowed).mean()
        else:
            delta=(alt*borrowed-p[:,2]*residual).mean()
        return native+2/3*(strength/(1+strength))*delta
    return objective


if __name__=='__main__':
    torch.set_num_threads(2)
    for task in sys.argv[1:]:
        run(task,modes=('one','fitted','half','wrong_start','witness'),
            output_name='action-residual-native-train',prepare_split=prepare)
