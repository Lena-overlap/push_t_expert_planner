import json
from pathlib import Path
import numpy as np
from shapely.geometry import Point
from r_environment import SHAPE,COM,PARTS,contacts,CONTACT_SPECS,make_env
ROOT=Path(__file__).parent

def main():
    out=ROOT/'validation';out.mkdir(exist_ok=True)
    assert SHAPE.is_valid and SHAPE.geom_type=='Polygon' and len(SHAPE.interiors)==1
    assert abs(sum(4*hx*hy for _,_,hx,hy in PARTS)-SHAPE.area)<1e-8
    for p,n in contacts():
        assert SHAPE.boundary.distance(Point(p))<1e-8
        assert SHAPE.contains(Point(p+.001*n))
        assert not SHAPE.intersects(Point(p-.024*n).buffer(.010))
    env=make_env(True)
    try:
        env.reset();sim_com=env.sim.model.body_ipos[env.cube_body_id,:2].copy()
        np.testing.assert_allclose(sim_com,COM,atol=1e-8)
        from dataset import exact_yaw_reset,reseed
        exact_yaw_reset(env,62000,35.,reseed)
        from PIL import Image
        frame=env.sim.render(camera_name='agentview',width=640,height=480,depth=False)
        Image.fromarray(np.asarray(frame)[::-1]).save(out/'scene.png')
    finally:env.close()
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.patches import Polygon
    fig,ax=plt.subplots(figsize=(6,6))
    ax.add_patch(Polygon(np.array(SHAPE.exterior.coords)*1000,color='#cf343c'))
    for ring in SHAPE.interiors:ax.add_patch(Polygon(np.array(ring.coords)*1000,color='white'))
    for i,(p,n) in enumerate(contacts()):
        ax.plot(*(p*1000),'ko',ms=4);ax.annotate(str(i),p*1000+np.array([3,3]),fontsize=9)
        ax.arrow(*(p*1000-n*16),*(n*12),head_width=2,color='navy',length_includes_head=True)
    ax.plot(*(COM*1000),'*',color='gold',ms=12,label='Center of mass')
    ax.set(xlim=(-85,85),ylim=(-85,85),aspect='equal',xlabel='x (mm)',ylabel='y (mm)',title='R: collision shape, hole, exterior contacts')
    ax.legend();fig.savefig(out/'geometry.png',dpi=150);plt.close(fig)
    report=dict(shape='R',cells=len(PARTS),area_m2=SHAPE.area,holes=len(SHAPE.interiors),
        center_of_mass_m=COM.tolist(),mujoco_center_of_mass_m=sim_com.tolist(),contacts=len(contacts()),
        contact_geometry_valid=True)
    (out/'geometry_check.json').write_text(json.dumps(report,indent=2));print(json.dumps(report))

if __name__=='__main__':main()
