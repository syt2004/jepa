"""Regenerate selected physical replays and verify all terminal states."""
from run import D, PushT, configure, execute, save_frame
import json
import numpy as np

f=np.load(D/'endpoints.npz')
env=PushT()
for case in json.loads((D/'selection.json').read_text()):
    q=case['q']
    reset=lambda vel: configure(env,f['seed'][q],f['start'][q],vel)
    initial=reset(None)
    goal_s,goal_img,_=execute(env,f['reference'][q])
    np.testing.assert_array_equal(goal_s,f['goal_state'][q])
    save_frame(q,-1,-1,25,goal_img)
    for k in (case['point'],case['challenger']):
        for r,velocity in enumerate(f['branch_velocity']):
            start=reset(velocity)
            np.testing.assert_array_equal(start,initial)
            end,_,movie=execute(env,f['actions'][q,k],True)
            np.testing.assert_array_equal(end,f['states'][q,k,r+1])
            save_frame(q,k,r,0,start)
            for t,img in enumerate(movie,1):
                save_frame(q,k,r,t*5,img)
print('Verified all selected terminal states')
