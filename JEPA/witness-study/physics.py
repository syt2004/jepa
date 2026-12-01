"""Endpoint-only replay of the logged plan and the model's selected alternative.

Cube needs the contents of the ogbench 1.2.2 wheel in witness-study/runtime/og
for MuJoCo assets. The extracted runtime can be removed after replay.
"""
from pathlib import Path
import json
import sys
import importlib.util
import numpy as np
HERE=Path(__file__).resolve().parent
ROOT=HERE.parent

def load(path,key):
    spec=importlib.util.spec_from_file_location(key,path)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    return module

def environment(task):
    push=None
    if task=='reacher':
        env=load(ROOT/'variance-study/reacher/simulate.py','rsim').wrapper()
    elif task=='cube':
        import types
        load(ROOT/'variance-study/reacher/simulate.py','paths')
        sys.path.append(str(ROOT/'variance-study/pusht/deps'))
        sys.path.insert(0,str(HERE/'runtime/og'))
        for pkg in ('ogbench','ogbench.manipspace','ogbench.manipspace.envs','stable_worldmodel','stable_worldmodel.envs'):
            mod=types.ModuleType(pkg)
            root=HERE/'runtime/og' if pkg.startswith('ogbench') else ROOT/'variance-study/reacher/swm'
            mod.__path__=[str(root.joinpath(*pkg.split('.')))];sys.modules[pkg]=mod
        import stable_worldmodel.utils
        env=load(ROOT/'variance-study/reacher/swm/stable_worldmodel/envs/ogbench/cube_env.py','cube_env').CubeEnv(env_type='single',ob_type='states',multiview=False,visualize_info=False,terminate_at_goal=True)
    else:
        push=load(ROOT/'variance-study/pusht/run.py','psim')
        if task=='pusht': env=push.PushT()
        else: env=load(ROOT/'variance-study/pusht/source/stable_worldmodel/envs/two_room/env.py','twoenv').TwoRoomEnv()
    return env,push

def main(task,cem=False,intervention=None,prospective=False,centered=False,matched=None,timing=False,repeat=False,task_units=False):
    p=HERE/('timing' if timing else 'prospective')/task if prospective else HERE/task
    if task_units:p=HERE/'task-units'/task
    data=np.load(p/'observations.npz'); rows=json.loads((p/('scores.json' if prospective else 'queries.json')).read_text())
    env,push=environment(task)
    out=[]
    if matched is not None:
        candidates=np.load(p/'matched-actions.npy')[:,matched]
    else:
        action_file='repeat-actions.npy' if repeat else 'centered-actions.npy' if centered else 'cem-actions.npy'
        candidates=np.load(p/action_file) if cem else data['candidate']
    if intervention:
        candidates = corrected_plans(data, intervention)
    for q,row in enumerate(rows[:len(candidates)]):
        endpoints=[]
        for actions in [data['actions'][q],candidates[q]]:
            if task=='reacher':
                env.reset(seed=911+q);env.set_state(data['qpos'][2*q],data['qvel'][2*q])
                for a in actions: env.step(a)
                state=env.info['qpos'].copy();goal=data['qpos'][2*q+1]
            elif task=='pusht':
                start=data['state'][2*q];goal=data['state'][2*q+1]
                push.configure(env,911+q,start,None)
                state,_,_=push.execute(env,actions)
            elif task=='cube':
                env.reset(seed=911+q)
                pos=data['qpos'][2*q+1]
                adr=int(env._model.jnt_qposadr[env._model.joint('object_joint_0').id])
                goal=pos[adr:adr+3]
                env.set_state(data['qpos'][2*q],data['qvel'][2*q])
                env.set_target_pos(0,goal,pos[adr+3:adr+7])
                for a in actions: env.step(a)
                state=env._data.joint('object_joint_0').qpos[:3].copy()
            else:
                env.reset(seed=911+q);env._set_state(data['proprio'][2*q]);goal=data['proprio'][2*q+1];env._set_goal_state(goal)
                for a in actions: env.step(a)
                state=env.agent_position.numpy().copy()
            endpoints.append(state)
        ref,alt=endpoints
        if task=='pusht':
            accepted=lambda z:bool(env.eval_state(goal,z)[0])
            dist=lambda z:float(np.linalg.norm(z[:4]-goal[:4]))
        elif task=='reacher':
            accepted=lambda z:bool((abs(z-goal)<.05).all())
            dist=lambda z:float(np.linalg.norm(z-goal))
        elif task=='cube':
            accepted=lambda z:bool(np.linalg.norm(z-goal)<=.04)
            dist=lambda z:float(np.linalg.norm(z-goal))
        else:
            accepted=lambda z:bool(np.linalg.norm(z-goal)<16)
            dist=lambda z:float(np.linalg.norm(z-goal))
        chosen=alt if cem or intervention or matched is not None or row['rank']>1 else ref
        out.append(dict(logged=dist(ref),chosen=dist(chosen),logged_success=accepted(ref),chosen_success=accepted(chosen),q=q))
        if timing:
            field={'pusht':'state','reacher':'qpos','tworooms':'proprio','cube':'qpos'}[task]
            offset=2*len(rows)+6*q
            recorded=data[field][offset:offset+6]
            if task=='cube':
                recorded=recorded[:,adr:adr+3]
            assert accepted(recorded[-1])
            out[-1]['prior_hits']=sum(accepted(z) for z in recorded[:-1])
    name = intervention + '-replay.json' if intervention else ('cem-physics.json' if cem else 'physics.json')
    if centered:
        name='centered-physics.json'
    if repeat:
        name='repeat-physics.json'
    if matched is not None:
        name=f'matched-{matched}-physics.json'
    (p/name).write_text(json.dumps(out))
    print(task,len(out),sum(v['logged_success'] for v in out),sum(v['chosen_success'] for v in out),float(np.median([v['logged'] for v in out])),flush=True)

def corrected_plans(data, intervention):
    forecasts, goals, actions = data['pred'], data['goal'], data['actions']
    selected = []
    for q, plans in enumerate(forecasts):
        residual = plans[0] - goals[q]
        basis = np.linalg.svd(plans[1:16] - plans[0], full_matrices=False)[2][:8]
        parallel = basis.T @ (basis @ residual)
        normal = residual - parallel
        drop = .9 * min(parallel @ parallel, normal @ normal)
        direction = {'parallel': parallel, 'normal': normal, 'original': np.zeros_like(normal)}[intervention]
        correction = direction * (1 - np.sqrt(max(0., 1 - drop / max(1e-18, direction @ direction))))
        candidates = plans[np.r_[0,47:63]]
        costs = np.sum((candidates - correction - goals[q])**2, axis=1)
        best = int(costs.argmin())
        donor_ids = np.random.default_rng(751+q).choice(np.delete(np.arange(len(actions)), q), 31, replace=False)
        plan = actions[q] if best == 0 else actions[q] + .25 * (actions[donor_ids[14+best]] - actions[q])
        selected.append(plan)
    return selected

if __name__=='__main__':
    if '--matched' in sys.argv:
        for idx in range(4):
            main(sys.argv[1],prospective=True,matched=idx)
    elif '--interventions' in sys.argv:
        for condition in ('original', 'parallel', 'normal'):
            main(sys.argv[1], intervention=condition)
    else:
        main(sys.argv[1],'--cem' in sys.argv,prospective='--prospective' in sys.argv,centered='--centered' in sys.argv,timing='--timing' in sys.argv,repeat='--repeat' in sys.argv,task_units='--task-units' in sys.argv)
