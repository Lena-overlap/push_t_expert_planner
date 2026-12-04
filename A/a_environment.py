"""Independent A experiment; shared robot setup is imported read-only from ../src."""
from pathlib import Path
import sys
import numpy as np
from shapely.geometry import box
from shapely.ops import unary_union

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from environment import PandaPushTRandom, base_metadata
from robosuite.environments.manipulation.manipulation_env import ManipulationEnv
from robosuite.models.arenas import TableArena
from robosuite.models.objects import CompositeObject
from robosuite.models.tasks import ManipulationTask
from robosuite.utils.mjcf_utils import new_body, new_geom

# Six-by-six connected block A. Cells touch at faces and never overlap.
GRID = ['011110','110011','100001','111111','100001','100001']
PARTS = [(-.05+.02*x,.05-.02*y,.01,.01) for y,row in enumerate(GRID)
         for x,cell in enumerate(row) if cell=='1']
SHAPE = unary_union([box(x-hx,y-hy,x+hx,y+hy) for x,y,hx,hy in PARTS]).buffer(1e-10).buffer(-1e-10)
assert SHAPE.geom_type=='Polygon' and len(SHAPE.interiors)==1
OUTLINE = np.asarray(SHAPE.exterior.coords)[:-1]
COM = np.array([SHAPE.centroid.x, SHAPE.centroid.y])

def polygon(xy, rotation):
    from shapely.affinity import affine_transform
    r=rotation[:2,:2]
    return affine_transform(SHAPE,[r[0,0],r[0,1],r[1,0],r[1,1],xy[0],xy[1]])


CONTACT_SPECS=[
 ('xp_center',(-.06,0.),(1.,0.)),('xn_center',(.06,.02),(-1.,0.)),
 ('yp_bar_near',(-.05,-.06),(0.,1.)),('yp_stem_mid',(.05,-.06),(0.,1.)),
 ('yn_bar_near',(-.03,.06),(0.,-1.)),('yn_stem_mid',(.03,.06),(0.,-1.)),
 ('xp_upper',(-.06,.03),(1.,0.)),('xp_lower',(-.06,-.04),(1.,0.)),
 ('xn_upper',(.06,.03),(-1.,0.)),('xn_lower',(.06,-.05),(-1.,0.)),
 ('yn_center',(0.,.06),(0.,-1.)),('yn_shoulder',(.05,.04),(0.,-1.))]

def contacts():
    return [(np.array(p),np.array(n)) for _,p,n in CONTACT_SPECS]

def all_contacts(): return contacts()


class PandaPushA(PandaPushTRandom):
    def _load_model(self):
        ManipulationEnv._load_model(self)
        offset = self.robots[0].robot_model.base_xpos_offset['table'](self.table_full_size[0])
        self.robots[0].robot_model.set_base_xpos(offset)
        arena = TableArena(table_full_size=self.table_full_size,
                           table_friction=self.table_friction, table_offset=self.table_offset)
        arena.set_origin([0,0,0])
        self.cube = CompositeObject(name='letter_a', total_size=[.06,.06,.015],
            geom_types=['box']*len(PARTS), geom_sizes=[[hx,hy,.015] for x,y,hx,hy in PARTS],
            geom_locations=[[x,y,0] for x,y,hx,hy in PARTS],
            geom_names=[f'stroke_{i}' for i in range(len(PARTS))],
            rgba=[.9,.12,.12,1], geom_frictions=[[.35,.005,.0001]]*len(PARTS),
            density=400, locations_relative_to_center=True)
        self.clutter = []
        for i in range(self.clutter_count):
            hx,hy=.012+.004*(i%3),.010+.003*((i+1)%3)
            self.clutter.append(CompositeObject(name=f'clutter_{i}',total_size=[hx,hy,.012],
                geom_types=['box'],geom_sizes=[[hx,hy,.012]],geom_locations=[[0,0,0]],
                geom_names=['body'],rgba=[.15,.35,.95,1],geom_frictions=[[.45,.005,.0001]],
                density=300,locations_relative_to_center=True))
        target = new_body(name='push_t_target',pos=[0,0,.8005])
        for i,(x,y,hx,hy) in enumerate(PARTS):
            target.append(new_geom(name=f'a_target_{i}',type='box',pos=[x,y,0],
                size=[hx,hy,.0004],rgba=[.1,.8,.2,.65],contype='0',conaffinity='0',group='1'))
        arena.worldbody.append(target)
        self.model=ManipulationTask(mujoco_arena=arena,
            mujoco_robots=[r.robot_model for r in self.robots],mujoco_objects=[self.cube,*self.clutter])

    def task_metrics(self):
        d=self.sim.data
        p=d.body_xpos[self.cube_body_id]; R=d.body_xmat[self.cube_body_id].reshape(3,3)
        g=d.body_xpos[self.target_body_id]; G=d.body_xmat[self.target_body_id].reshape(3,3)
        obj,goal=polygon(p[:2],R),polygon(g[:2],G)
        yaw=np.arctan2(R[1,0],R[0,0]); target=np.arctan2(G[1,0],G[0,0])
        delta=np.arctan2(np.sin(yaw-target),np.cos(yaw-target))
        return dict(iou=float(obj.intersection(goal).area/obj.union(goal).area),
            coverage=float(obj.intersection(goal).area/goal.area),
            position_error=float(np.linalg.norm(p[:2]-g[:2])),
            yaw_error_degrees=float(abs(np.rad2deg(delta))),
            upright=bool(R[2,2]>.95),on_table=bool(abs(p[2]-.815)<.012))

def make_env(render=False):
    kw=base_metadata()['env_kwargs']
    kw.update(horizon=400,ignore_done=True,has_renderer=False,
        has_offscreen_renderer=render,use_camera_obs=False,hard_reset=False,clutter_count=8)
    return PandaPushA(**kw)
