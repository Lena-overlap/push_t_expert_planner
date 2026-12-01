"""Supplement S outer-edge eccentric contacts; retain all original evidence."""
import argparse
import copy
import hashlib
import json
from pathlib import Path
import numpy as np
from s_environment import make_env
from rotation_contacts import all_contacts,coverage
from calibrate_s import probe,atomic_json

ROOT=Path(__file__).resolve().parent

def estimate(rows,cid,b):
    good=[r for r in rows if r.get('valid')]
    e=dict(contact_id=cid,yaw_bin=b,trials=len(rows),effective=len(good),reliable=False)
    if good:
        values=np.array([np.array(r['stroke_local_delta'])/r['actual_eef_stroke_m'] for r in good])
        median=np.median(values,axis=0);mad=np.median(abs(values-median),axis=0)
        consistency=float(max(np.mean(values[:,2]>0),np.mean(values[:,2]<0)))
        e.update(response_per_m_eef=median.tolist(),mad_per_m_eef=mad.tolist(),rotation_sign_consistency=consistency,
            reliable=bool(len(good)>=3 and len(good)/len(rows)>=.6 and np.linalg.norm(mad[:2])<.4 and mad[2]<4 and consistency>=.8))
    return e

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--max-repeats',type=int,default=10)
    ap.add_argument('--output',type=Path,default=ROOT/'calibration/rotation_round_02');a=ap.parse_args()
    a.output.mkdir(parents=True,exist_ok=True)
    for d in ['probes','traces']:(a.output/d).mkdir(exist_ok=True)
    source=ROOT/'calibration/round_01/response_model.json';base=json.loads(source.read_text())
    config=dict(source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),max_repeats=a.max_repeats,
        distance_mm=25,contacts=[dict(id=i,point=p.tolist(),normal=n.tolist()) for i,(p,n) in enumerate(all_contacts())],
        script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    existing=a.output/'config.json'
    if existing.exists() and json.loads(existing.read_text())!=config:raise RuntimeError('Config mismatch')
    atomic_json(existing,config);entries=copy.deepcopy(base['entries']);env=make_env(False)
    try:
        for cid in range(12,16):
            p,n=all_contacts()[cid]
            for b in range(4):
                rows=[]
                for repeat in range(a.max_repeats):
                    seed=51000+cid*100+b*10+repeat
                    rng=np.random.default_rng(seed);yaw=float(rng.uniform(-np.pi+b*np.pi/2+.06,-np.pi+(b+1)*np.pi/2-.06))
                    job=dict(id=f'{cid}_{b}_{repeat}',seed=seed,contact_id=cid,yaw_bin=b,repeat=repeat,yaw_rad=yaw,point=p.tolist(),normal=n.tolist())
                    path=a.output/'probes'/f'{cid}_{b}_{repeat}.json'
                    if path.exists():r=json.loads(path.read_text())
                    else:
                        r=probe(env,job,.025,a.output/'traces'/f'{cid}_{b}_{repeat}.csv');atomic_json(path,r)
                    rows.append(r);e=estimate(rows,cid,b)
                    print(f'contact={cid} bin={b} attempts={len(rows)} valid={e["effective"]} reliable={e["reliable"]}',flush=True)
                    if e['reliable']:break
                entries.append(e)
                model=dict(version=2,shape='S',entries=entries,source_config=config,coverage=coverage(entries),held_out_validated=False,
                    normalization=base['normalization'],completed=240+len(list((a.output/'probes').glob('*.json'))),supplement_complete=False)
                atomic_json(a.output/'response_model.json',model)
        model['supplement_complete']=True;model['coverage_complete']=all(x['ccw'] and x['cw'] for x in coverage(entries))
        atomic_json(a.output/'response_model.json',model);print(json.dumps(model['coverage']),flush=True)
        if not model['coverage_complete']:raise RuntimeError('Missing measured clockwise/counterclockwise coverage')
    finally:env.close()

if __name__=='__main__':main()
