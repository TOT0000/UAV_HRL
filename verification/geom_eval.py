import sys, os, json, atexit
import numpy as np
out=sys.argv[1]; sys.argv=["run_experiment.py"]+sys.argv[2:]
sys.path.insert(0, os.getcwd())
import HRL_task_aware as H, centralized_movement as C, run_experiment as X
orig=H.movement_constraint_penalties; rows=[]
def wrap(env):
    r=orig(env)
    for uid in range(env.num_UAV):
        g=C._tasks_by_type(env,uid)
        for t in g["FOV"]:
            q=C.fov_task_geometry(env,uid,t); p=np.asarray(env.uav_dict[uid].get_position(),float); tgt=np.asarray(env.gts[C._target_object_id(t,"FOV")].get_position(),float)
            d=float(np.linalg.norm(p[:2]-tgt[:2])); iq=q.image_quantity
            rows.append((uid,len(g["COM"]),d,p[2],float(bool(q.sensing_valid_now)),float(q.coverage_ratio or 0),float(iq) if iq is not None else 0.0))
    return r
H.movement_constraint_penalties=wrap
atexit.register(lambda: np.save(out,np.asarray(rows,np.float32)))
raise SystemExit(X.main())
