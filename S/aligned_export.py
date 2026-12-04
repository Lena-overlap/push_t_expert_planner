"""Record actual float32 action execution for consistent exported observations."""
import numpy as np
import json
from pathlib import Path
from dataset import DemoRecorder,exact_yaw_reset,reseed
from calibrate_s import pose,wrap
from forward_expert import Runner

def record_actions(env,seed,angle,actions,tags,max_steps,dtype=np.float32,heading_mode='equivalent'):
    from s_heading_mode import configure,reset as heading_reset
    configure(env,heading_mode)
    def reset():
        return heading_reset(env,seed,angle,heading_mode)
    r=Runner(env,reset,10,max_steps)
    init=r.start();r.expected_initial=init.sig.copy();rec=DemoRecorder()
    rec.observe(r.obs,env,r.m,env._check_success());r.recording=rec
    for action,tag in zip(actions,tags):r.step(np.asarray(action,dtype=dtype),tuple(tag))
    r.recording=None
    if not r.reached():raise RuntimeError('Saved-precision action replay is not stable successful')
    if len(rec.obs)!=len(rec.actions)+1 or not all(rec.success[-10:]):raise RuntimeError('Invalid export alignment')
    return rec,r.node(True),r

def save_lossless(rec,path,metadata):
    """Keep the actual upstream float64 actions; do not round contact-sensitive control."""
    if len(rec.obs)!=len(rec.actions)+1:raise ValueError('T+1 observations required')
    arrays={}
    for key in sorted(rec.obs[0]):
        values=np.stack([o[key] for o in rec.obs])
        if not np.isfinite(values).all():raise ValueError('Nonfinite observation')
        arrays['obs/'+key]=values
    actions=np.asarray(rec.actions,np.float64)
    if actions.ndim!=2 or actions.shape[1]!=7 or not np.isfinite(actions).all() or np.max(abs(actions))>1.00001:raise ValueError('Invalid actions')
    metadata=dict(metadata,export_precision='float64_as_executed')
    arrays.update(actions=actions,stage=np.array([p[0] for p in rec.phases]),phase=np.array([p[1] for p in rec.phases]),
        success=np.array(rec.success),iou=np.array(rec.ious),task_target_xy_yaw=np.array(rec.target),metadata_json=np.array(json.dumps(metadata)))
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True);tmp=path.with_suffix('.lossless.tmp.npz')
    np.savez_compressed(tmp,**arrays);tmp.replace(path);return str(path)
