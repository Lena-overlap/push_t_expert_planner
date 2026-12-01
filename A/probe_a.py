"""Reproducible, resumable A contact probes; no T response priors."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from scipy.spatial.transform import Rotation
import mujoco
import robosuite
from a_environment import make_env, contacts, PARTS
from dataset import reseed
from geometry import tee_robot_contact
from rotation_controller import RepositioningPushTExpert

ROOT = Path(__file__).resolve().parent

def wrap(a): return float(np.arctan2(np.sin(a), np.cos(a)))
def rot(a): return np.array([[np.cos(a),-np.sin(a)],[np.sin(a),np.cos(a)]])

def atomic_json(path, value):
    tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(value,indent=2,allow_nan=False),encoding='utf-8')
    tmp.replace(path)

def pose(env):
    d=env.sim.data
    R=d.body_xmat[env.cube_body_id].reshape(3,3)
    return d.body_xpos[env.cube_body_id].copy(),float(np.arctan2(R[1,0],R[0,0]))

def obstacle_hit(env):
    for i in range(env.sim.data.ncon):
        c=env.sim.data.contact[i]
        names=[env.sim.model.geom_id2name(int(g)) or '' for g in (c.geom1,c.geom2)]
        if any('letter_a' in n for n in names) and any('clutter_' in n for n in names):return True
    return False

def probe(env, job, distance, trace_path):
    reseed(env,job['seed']); obs=env.reset()
    p,_=pose(env); yaw=job['yaw_rad']
    env.sim.data.set_joint_qpos(env.cube.joints[0],np.r_[p[:2],.815,np.cos(yaw/2),0,0,np.sin(yaw/2)])
    env.sim.data.set_joint_qvel(env.cube.joints[0],np.zeros(6)); env.sim.forward()
    obs=env._get_observations(force_update=True)
    frames=[]; phase='settle'; n=rot(yaw)@np.array(job['normal'])
    wrist=RepositioningPushTExpert.wrist_rotation(SimpleNamespace(environment=env),n)
    contact_frames=0; clutter=False; invalid=False
    def step(action):
        nonlocal obs,contact_frames,clutter,invalid
        obs,_,_,_=env.step(action)
        p,a=pose(env); m=env.task_metrics(); _,hit=tee_robot_contact(env)
        if phase in ('seek','push'):contact_frames+=int(hit)
        clutter |= obstacle_hit(env)
        invalid |= not(m['upright'] and m['on_table'])
        frames.append([phase,*p,a,*np.asarray(obs['robot0_eef_pos']),int(hit),int(clutter),*action])
    def command(target,cap=.5):
        eef=np.asarray(obs['robot0_eef_pos'])
        current=env.sim.data.site_xmat[env.robots[0].eef_site_id['right']].reshape(3,3)
        omega=np.clip(Rotation.from_matrix(wrist@current.T).as_rotvec()/.5,-.5,.5)
        return np.r_[np.clip((target-eef)*18,-cap,cap),omega,1.]
    def move(target,budget):
        for _ in range(budget):
            step(command(target))
            if invalid:return False
            if np.linalg.norm(np.asarray(obs['robot0_eef_pos'])-target)<.006:return True
        return False
    for _ in range(24):step(np.r_[np.zeros(6),1.])
    start,start_yaw=pose(env)
    point=start[:2]+rot(start_yaw)@np.array(job['point'])
    phase='approach'; reached=move(np.r_[point-.024*n,.91],60)
    phase='descend'
    reached=reached and move(np.r_[point-.024*n,.824],45)
    status='approach_failed'; anchor=None; before=None; push_end=None; travel=0.
    if reached and not invalid:
        phase='seek'; seek_start=np.asarray(obs['robot0_eef_pos'])[:2].copy()
        for _ in range(35):
            a=command(np.r_[np.asarray(obs['robot0_eef_pos'])[:2],.824]);a[:2]=n*.10;step(a)
            if tee_robot_contact(env)[1]:
                anchor=np.asarray(obs['robot0_eef_pos'])[:2].copy();before=pose(env);break
            if invalid or (np.asarray(obs['robot0_eef_pos'])[:2]-seek_start)@n>.045:break
        status='no_contact'
        if anchor is not None:
            phase='push'; status='stroke_timeout'
            for _ in range(65):
                travel=float((np.asarray(obs['robot0_eef_pos'])[:2]-anchor)@n)
                if travel>=distance-.001:status='stroke_complete';break
                if invalid:status='invalid_pose';break
                a=command(np.r_[np.asarray(obs['robot0_eef_pos'])[:2],.824])
                a[:2]=n*np.clip((distance-travel)*18,.05,.24);step(a)
            push_end=pose(env)
    phase='retreat'; eef=np.asarray(obs['robot0_eef_pos']);move(np.r_[eef[:2]-.016*n,eef[2]],18)
    phase='lift';move(np.r_[np.asarray(obs['robot0_eef_pos'])[:2],.95],40)
    phase='settle'
    for _ in range(15):step(np.r_[np.zeros(6),1.])
    final,final_yaw=pose(env)
    delta=rot(-start_yaw)@(final[:2]-start[:2]); turn=wrap(final_yaw-start_yaw)
    response=None
    if before is not None:
        bp,ba=before;ep,ea=push_end
        response=[*(rot(-ba)@(ep[:2]-bp[:2])),wrap(ea-ba)]
    valid=bool(status=='stroke_complete' and not invalid and not clutter and contact_frames>=3 and response is not None and np.linalg.norm(response[:2])>=.001)
    with trace_path.open('w',newline='',encoding='utf-8') as f:
        writer=csv.writer(f);writer.writerow(['phase','object_x','object_y','object_z','yaw_rad','eef_x','eef_y','eef_z','robot_contact','clutter_contact',*[f'action_{i}' for i in range(7)]]);writer.writerows(frames)
    return dict(**job,status=status,valid=valid,steps=len(frames),contact_frames=contact_frames,
        obstacle_contact=bool(clutter),invalid_pose=bool(invalid),requested_stroke_m=distance,
        actual_eef_stroke_m=travel,net_local_delta=[*delta,turn],
        stroke_local_delta=response,initial_xyz=start.tolist(),final_xyz=final.tolist(),
        actual_start_yaw_rad=start_yaw,trace=str(trace_path))

def summarize(out,jobs,config):
    rows=[json.loads(p.read_text(encoding='utf-8')) for p in sorted((out/'probes').glob('*.json'))]
    flat=[]; entries=[]
    for r in rows:
        flat.append({k:v for k,v in r.items() if not isinstance(v,(list,dict))})
    if flat:
        fields=sorted(set().union(*(r.keys() for r in flat)))
        with (out/'probes.csv').open('w',newline='',encoding='utf-8') as f:
            w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(flat)
    for cid in range(len(contacts())):
        for bin_id in range(4):
            group=[r for r in rows if r['contact_id']==cid and r['yaw_bin']==bin_id]
            good=[r for r in group if r.get('valid')]
            e=dict(contact_id=cid,yaw_bin=bin_id,trials=len(group),effective=len(good),
                contact_successes=sum(r.get('contact_frames',0)>0 for r in group),reliable=False)
            if good:
                # Normalize only by measured tool travel AFTER verified contact.
                v=np.array([np.array(r['stroke_local_delta'])/r['actual_eef_stroke_m'] for r in good])
                median=np.median(v,axis=0); mad=np.median(abs(v-median),axis=0)
                turns=v[:,2]; active=abs(turns)>.2
                consistency=float(max(np.mean(turns[active]>0),np.mean(turns[active]<0))) if active.any() else None
                e.update(response_per_m_eef=median.tolist(),mad_per_m_eef=mad.tolist(),
                    rotation_sign_consistency=consistency,
                    reliable=bool(len(good)>=3 and len(good)/max(1,len(group))>=.6 and np.linalg.norm(mad[:2])<.4 and mad[2]<4))
            entries.append(e)
    atomic_json(out/'response_model.json',dict(version=1,shape='A',config=config,
        normalization='local SE2 change per measured metre of tool travel after verified contact',
        completed=len(rows),planned=len(jobs),valid_probes=sum(r.get('valid',False) for r in rows),
        held_out_validated=False,entries=entries))
    return len(rows)

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--repeats',type=int,default=5)
    ap.add_argument('--distance-mm',type=float,default=25);ap.add_argument('--seed',type=int,default=31000)
    ap.add_argument('--max-probes',type=int);ap.add_argument('--output',type=Path,default=ROOT/'calibration'/'round_01')
    a=ap.parse_args()
    if a.repeats<1 or not 2<=a.distance_mm<=50:ap.error('Invalid repeat count or distance')
    out=a.output;out.mkdir(parents=True,exist_ok=True)
    for d in ('probes','traces'):(out/d).mkdir(exist_ok=True)
    config=dict(seed=a.seed,repeats=a.repeats,distance_mm=a.distance_mm,parts=PARTS,
        mujoco=mujoco.__version__,robosuite=robosuite.__version__,control_hz=20,clutter_count=8,
        script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    if (out/'config.json').exists():
        if json.loads((out/'config.json').read_text())!=json.loads(json.dumps(config)):
            raise RuntimeError('Configuration changed; choose a new output directory')
    else:atomic_json(out/'config.json',config)
    rng=np.random.default_rng(a.seed);jobs=[]
    for repeat in range(a.repeats):
        for bin_id in range(4):
            for cid,(point,normal) in enumerate(contacts()):
                i=len(jobs);jobs.append(dict(id=i,seed=a.seed+i,repeat=repeat,yaw_bin=bin_id,
                    yaw_rad=float(rng.uniform(-np.pi+bin_id*np.pi/2+.03,-np.pi+(bin_id+1)*np.pi/2-.03)),
                    contact_id=cid,point=point.tolist(),normal=normal.tolist()))
    atomic_json(out/'manifest.json',jobs)
    env=make_env(False);count=0
    try:
        for job in jobs:
            path=out/'probes'/f"{job['id']:04d}.json"
            if path.exists():continue
            try:r=probe(env,job,a.distance_mm/1000,out/'traces'/f"{job['id']:04d}.csv")
            except Exception as exc:r=dict(**job,status='error',valid=False,error=repr(exc))
            atomic_json(path,r);count+=1;done=summarize(out,jobs,config)
            print(f"{done}/{len(jobs)} contact={job['contact_id']} bin={job['yaw_bin']} status={r['status']} valid={r['valid']}",flush=True)
            if a.max_probes and count>=a.max_probes:break
    finally:env.close()

if __name__=='__main__':main()
