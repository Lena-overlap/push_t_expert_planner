"""Check physical footprint, overlap, replay determinism and contact coverage."""
import json
import numpy as np
from shapely.geometry import Polygon
from shapely.ops import unary_union
from s_environment import make_env, PARTS, SHAPE, contacts, polygon
from dataset import exact_yaw_reset, reseed

def main():
    assert SHAPE.is_valid and SHAPE.geom_type == 'Polygon'
    assert abs(SHAPE.area-sum(4*hx*hy for x,y,hx,hy in PARTS))<1e-10
    assert SHAPE.symmetric_difference(polygon([0,0],np.diag([-1,-1,1]))).area<1e-10
    assert len(contacts())>=4
    env=make_env(False)
    try:
        exact_yaw_reset(env,7200,10,reseed)
        target=env.sim.data.body_xpos[env.target_body_id].copy()
        yaw=env.target_yaw
        env.sim.data.set_joint_qpos(env.cube.joints[0],np.r_[target[:2],.815,np.cos(yaw/2),0,0,np.sin(yaw/2)])
        env.sim.forward()
        assert abs(env.task_metrics()['iou']-1)<1e-8
        assert env._check_success()
        # Measure actual simulator collision boxes, not only shape constants.
        polygons=[]
        for i in range(len(PARTS)):
            gid=env.sim.model.geom_name2id(f'letter_s_stroke_{i}')
            p=env.sim.data.geom_xpos[gid]
            R=env.sim.data.geom_xmat[gid].reshape(3,3)
            hx,hy=env.sim.model.geom_size[gid,:2]
            corners=np.array([[-hx,-hy],[hx,-hy],[hx,hy],[-hx,hy]])
            polygons.append(Polygon(corners@R[:2,:2].T+p[:2]))
        actual=unary_union(polygons)
        ideal=polygon(target[:2],env.sim.data.body_xmat[env.target_body_id].reshape(3,3))
        assert actual.symmetric_difference(ideal).area<1e-9
        ends=[]
        for _ in range(2):
            exact_yaw_reset(env,7200,10,reseed)
            for _ in range(20):env.step(np.r_[np.zeros(6),1.])
            ends.append(np.r_[env.sim.data.qpos,env.sim.data.qvel].copy())
        np.testing.assert_allclose(ends[0],ends[1],atol=1e-7,rtol=1e-6)
        print(json.dumps(dict(geometry_matches_physics=True,aligned_iou=1,
            replay_consistent=True,contact_candidates=len(contacts()),area_m2=SHAPE.area)))
    finally:env.close()

if __name__=='__main__':main()
