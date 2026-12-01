import numpy as np
import json
from pathlib import Path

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
