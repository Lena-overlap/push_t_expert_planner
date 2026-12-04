"""Parallel 12-contact x 4-heading x 5-repeat physical response measurements."""
import argparse,csv,hashlib,json,os
from pathlib import Path
import numpy as np
from a_environment import contacts,make_env,PARTS,COM
from probe_a import probe,atomic_json,summarize
ROOT=Path(__file__).parent
ENV=None

def initialize():
    global ENV
    ENV=make_env(False);ENV.horizon=400

def one(job,out):
    path=Path(out)/'probes'/f"{job['id']:04d}.json"
    if path.exists():return json.loads(path.read_text())
    try:row=probe(ENV,job,.025,Path(out)/'traces'/f"{job['id']:04d}.csv")
    except Exception as exc:row=dict(**job,valid=False,status='error',error=repr(exc))
    atomic_json(path,row);return row

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--output',type=Path,default=ROOT/'calibration/round_01');ap.add_argument('--workers',type=int,default=3);ap.add_argument('--repeats',type=int,default=5);a=ap.parse_args()
    out=a.output;out.mkdir(parents=True,exist_ok=True)
    for d in ('probes','traces'):(out/d).mkdir(exist_ok=True)
    config=dict(shape='A',parts=PARTS,center_of_mass=COM.tolist(),repeats=a.repeats,distance_mm=25,seed=61000,
        code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    if (out/'config.json').exists() and json.loads((out/'config.json').read_text())!=json.loads(json.dumps(config)):raise RuntimeError('Config changed')
    atomic_json(out/'config.json',config);jobs=[];rng=np.random.default_rng(61000)
    for repeat in range(a.repeats):
        for b in range(4):
            for cid,(p,n) in enumerate(contacts()):
                i=len(jobs);jobs.append(dict(id=i,seed=61000+i,repeat=repeat,yaw_bin=b,
                    yaw_rad=float(rng.uniform(-np.pi+b*np.pi/2+.06,-np.pi+(b+1)*np.pi/2-.06)),contact_id=cid,point=p.tolist(),normal=n.tolist()))
    atomic_json(out/'manifest.json',jobs)
    from concurrent.futures import ProcessPoolExecutor,as_completed
    import multiprocessing as mp
    for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[key]='1'
    rows=[]
    with ProcessPoolExecutor(a.workers,mp_context=mp.get_context('spawn'),initializer=initialize) as pool:
        for future in as_completed([pool.submit(one,j,str(out)) for j in jobs]):
            row=future.result();rows.append(row)
            print(f"{len(rows)}/{len(jobs)} contact={row['contact_id']} bin={row['yaw_bin']} {row['status']} valid={row['valid']}",flush=True)
            if len(rows)%24==0:summarize(out,jobs,config)
    summarize(out,jobs,config)
    from a_adapter import build_model
    model=build_model(ROOT/'config')
    coverage=[]
    for b in range(4):
        good=[]
        for cid in range(len(contacts())):
            group=[r for r in rows if r['contact_id']==cid and r['yaw_bin']==b and r.get('valid')]
            if len(group)>=3:
                turns=np.array([r['stroke_local_delta'][2] for r in group]);sign=float(np.sign(np.median(turns)))
                if max(np.mean(turns>0),np.mean(turns<0))>=.8 and abs(np.median(turns))>np.deg2rad(1):good.append((cid,sign))
        coverage.append(dict(yaw_bin=b,cw=[i for i,s in good if s<0],ccw=[i for i,s in good if s>0]))
    atomic_json(out/'coverage.json',dict(valid=sum(r.get('valid',False) for r in rows),total=len(rows),bins=coverage,
        coverage_complete=all(c['cw'] and c['ccw'] for c in coverage)))
    print('MODEL_BUILT',json.dumps(coverage),flush=True)

if __name__=='__main__':main()
