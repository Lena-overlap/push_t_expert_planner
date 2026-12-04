import json
from pathlib import Path
import numpy as np
from a_environment import make_env,SHAPE
from a_adapter import install,verify
ROOT=Path(__file__).parent

def main():
    model=json.loads((ROOT/'config/contact_response_model.json').read_text());install(model)
    checks=verify()
    import geometry as g,contact_planner as cp,joint_lookahead as jl
    from dataset import exact_yaw_reset,reseed
    from forward_expert import pose
    env=make_env(False);errors=[]
    try:
        for i,angle in enumerate((0.,10.,35.,90.,150.,180.)):
            exact_yaw_reset(env,62010+i,angle,reseed);q=pose(env)[3];actual=env.task_metrics()['iou']
            for fn in (g.predict_iou,cp.predict_iou,cp.ContactDynamics.predict_iou,cp.CalibratedPlanner.predict_iou,jl.predict_iou):
                error=abs(fn(q)-actual);errors.append(error);assert error<1e-8,(angle,fn,error)
        assert g.predict_iou(np.array([0.,0.,np.pi]))<.85,'R must not have S pi symmetry'
        for name,entry in model['routes']['standard'].items():
            assert abs(np.asarray(entry['median'])[:2]@g.NORMALS[name]-1)<1e-8
        checks.update(holes_retained=len(SHAPE.interiors),max_geometry_prediction_error=max(errors),
            centered_180_iou=g.predict_iou(np.array([0.,0.,np.pi])),
            canonical_samples={k:v['n'] for k,v in model['routes']['standard'].items()},
            rotation_response_count=len(model['standalone_rotation']))
    finally:env.close()
    (ROOT/'validation/model_check.json').write_text(json.dumps(checks,indent=2));print(json.dumps(checks,indent=2))

if __name__=='__main__':main()
