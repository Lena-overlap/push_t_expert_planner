"""Use upstream T algorithms in a dedicated A process, replacing shape data.

No upstream file is edited. Global adapters are process-local; never use this
process for a T experiment after install().
"""
from pathlib import Path
import hashlib
import json
import numpy as np
from shapely.geometry import Point,Polygon
from a_environment import OUTLINE,SHAPE,COM
from a_environment import all_contacts

ROOT=Path(__file__).resolve().parent
ROLE_IDS={'xp_center':0,'xn_center':1,'yp_bar_near':2,'yp_stem_mid':3,'yn_bar_near':4,'yn_stem_mid':5}
EXTRA_IDS={'xp_upper':6,'xp_lower':7,'xn_upper':8,'xn_lower':9,'yn_center':10,'yn_shoulder':11}
INSTALLED=False

def build_model(output):
    """Re-estimate from raw probes, rather than relabel tool-normalized rates."""
    probes=[]
    for directory in ('round_01',):
        for path in sorted((ROOT/'calibration'/directory/'probes').glob('*.json')):
            row=json.loads(path.read_text());row['_source']=str(path);probes.append(row)
    faces=all_contacts();rates={};data={};rotation_entries=[];standalone={}
    for index,(name,cid) in enumerate(ROLE_IDS.items()):
        normal=faces[cid][1];rows=[r for r in probes if r['contact_id']==cid]
        good=[r for r in rows if r.get('valid') and r.get('stroke_local_delta') is not None]
        samples=[]
        for row in good:
            delta=np.asarray(row['stroke_local_delta'],float);travel=float(delta[:2]@normal)
            if travel>.006:samples.append((delta/travel).tolist())
        if len(samples)<3:raise RuntimeError(f'Insufficient actual object-motion samples: {name}')
        rates[name]=np.median(samples,axis=0)
        data[name]=dict(n=len(samples),median=rates[name].tolist(),samples=samples,
            first_attempts=len(rows),first_no_motion=sum(r.get('status') in ('no_contact','approach_failed') for r in rows))
        moving=[r for r in good if np.linalg.norm(r['stroke_local_delta'][:2])>.003]
        if moving:
            standalone[f'{name}:all']=[float(np.median([r['stroke_local_delta'][2]/np.linalg.norm(r['stroke_local_delta'][:2]) for r in moving])),
                np.median([np.array(r['stroke_local_delta'][:2])/np.linalg.norm(r['stroke_local_delta'][:2]) for r in moving],axis=0).tolist()]
        for b in range(4):
            group=[r for r in good if r['yaw_bin']==b]
            if not group:continue
            # Small-angle inherited wrist strokes use tool distance.
            rr=[r['stroke_local_delta'][2]/r['actual_eef_stroke_m'] for r in group]
            signs=max(np.mean(np.asarray(rr)>0),np.mean(np.asarray(rr)<0))
            rotation_entries.append(dict(contact=index,yaw_bin=b,trials=sum(r['yaw_bin']==b for r in rows),
                effective=len(group),reliable=bool(len(group)>=3 and signs>=.8),
                rate_rad_per_m=float(np.median(rr)),translation_per_stroke=float(np.median([
                    np.linalg.norm(r['stroke_local_delta'][:2])/r['actual_eef_stroke_m'] for r in group])),
                sign_consistency=float(signs)))
            # Actual upstream standalone rotation learns turn per object path length.
            turns=[];directions=[]
            for r in group:
                delta=np.asarray(r['stroke_local_delta']);length=np.linalg.norm(delta[:2])
                if length>.003:
                    turns.append(delta[2]/length);directions.append(delta[:2]/length)
            if len(turns)>=3:
                standalone[f'{name}:{b}']=[float(np.median(turns)),np.median(directions,axis=0).tolist()]
    extras={}
    for index,(name,cid) in enumerate(EXTRA_IDS.items(),start=len(ROLE_IDS)):
        point,normal=faces[cid];good=[r for r in probes if r['contact_id']==cid and r.get('valid')]
        samples=[];angular=[];directions=[]
        for row in good:
            delta=np.asarray(row['stroke_local_delta']);travel=float(delta[:2]@normal);length=np.linalg.norm(delta[:2])
            if travel>.006:samples.append((delta/travel).tolist())
            if length>.003:angular.append(delta[2]/length);directions.append(delta[:2]/length)
        if len(samples)<3:continue
        extras[name]=dict(contact_id=cid,point=point.tolist(),normal=normal.tolist(),
            median=np.median(samples,axis=0).tolist(),n=len(samples))
        if angular:standalone[f'{name}:all']=[float(np.median(angular)),np.median(directions,axis=0).tolist()]
        for b in range(4):
            group=[r for r in good if r['yaw_bin']==b and np.linalg.norm(r['stroke_local_delta'][:2])>.003]
            if group:
                rr=[r['stroke_local_delta'][2]/r['actual_eef_stroke_m'] for r in group]
                signs=float(max(np.mean(np.array(rr)>0),np.mean(np.array(rr)<0)))
                rotation_entries.append(dict(contact=index,yaw_bin=b,trials=sum(r['yaw_bin']==b for r in probes if r['contact_id']==cid),
                    effective=len(group),reliable=bool(len(group)>=3 and signs>=.8),rate_rad_per_m=float(np.median(rr)),
                    translation_per_stroke=float(np.median([np.linalg.norm(r['stroke_local_delta'][:2])/r['actual_eef_stroke_m'] for r in group])),sign_consistency=signs))
            if len(group)>=3:
                standalone[f'{name}:{b}']=[float(np.median([r['stroke_local_delta'][2]/np.linalg.norm(r['stroke_local_delta'][:2]) for r in group])),
                    np.median([np.array(r['stroke_local_delta'][:2])/np.linalg.norm(r['stroke_local_delta'][:2]) for r in group],axis=0).tolist()]
    payload=dict(version=1,shape='A',normalization='local SE2 per positive object-normal travel',
        routes={'standard':data,'wide':data},role_ids=ROLE_IDS,standalone_rotation=standalone,
        forward_extra=extras,
        note='standard/wide share A evidence: no separate route-conditioned A calibration exists',
        sources={d:hashlib.sha256((ROOT/'calibration'/d/'response_model.json').read_bytes()).hexdigest()
                 for d in ('round_01',)})
    output.mkdir(parents=True,exist_ok=True)
    (output/'contact_response_model.json').write_text(json.dumps(payload,indent=2),encoding='utf-8')
    (output/'contact_model.json').write_text(json.dumps(dict(version=1,yaw_bins=4,environment=None,
        shape='A',entries=rotation_entries,normalization='turn per measured tool travel'),indent=2),encoding='utf-8')
    return payload

def install(model):
    global INSTALLED
    if INSTALLED:return
    import geometry as g
    # These are data replacements, not a copy/reimplementation of the algorithms.
    g.OUTLINE=OUTLINE.copy();g.TARGET=SHAPE
    from shapely.affinity import affine_transform
    def predict_iou(q):
        r=g.rot(q[2]);obj=affine_transform(SHAPE,[r[0,0],r[0,1],r[1,0],r[1,1],q[0],q[1]])
        inter=obj.intersection(SHAPE).area
        return float(inter/(obj.area+SHAPE.area-inter))
    g.predict_iou=predict_iou
    faces=all_contacts()
    g.POINTS={name:tuple(faces[cid][0]) for name,cid in ROLE_IDS.items()}
    g.NORMALS={name:np.array(faces[cid][1]) for name,cid in ROLE_IDS.items()}
    for name,item in model['forward_extra'].items():
        g.POINTS[name]=tuple(item['point']);g.NORMALS[name]=np.array(item['normal'])
    g.PRIORS={name:np.asarray(model['routes']['standard'][name]['median']) for name in ROLE_IDS}
    g.FACES=tuple(g.FaceCandidate(name,('+' if name[1]=='p' else '-')+name[0],g.POINTS[name],
        tuple(g.NORMALS[name]),'a_outer_edge') for name in g.POINTS)
    g.FACE_BY_NAME={f.name:f for f in g.FACES}
    # Keep the original 115mm X / 90mm Y caps.
    g.CAPS={name:.115 if name.startswith('x') else .09 for name in ROLE_IDS}
    for name in model['forward_extra']:g.CAPS[name]=.065 if name.startswith('x') else .075
    for f in g.FACES:
        p=np.array(f.xy);n=np.array(f.normal)
        if SHAPE.boundary.distance(Point(p))>1e-8 or not SHAPE.contains(Point(p+.001*n)):
            raise RuntimeError(f'Contact is not on A exterior: {f.name}')

    import contact_planner as cp
    cp.predict_iou=g.predict_iou
    cp.ContactDynamics.predict_iou=staticmethod(g.predict_iou)
    cp.CalibratedPlanner.predict_iou=staticmethod(g.predict_iou)
    cp.POINTS=g.POINTS;cp.NORMALS=g.NORMALS;cp.CAPS=g.CAPS
    cp.SHORT_PRIORS=g.PRIORS;cp.LONG_SAMPLES={};cp.WIDE_SAMPLES={}
    cp.standard_priors={k:v.copy() for k,v in g.PRIORS.items()};cp.wide_priors={k:v.copy() for k,v in g.PRIORS.items()}
    cp.standard=cp.ContactDynamics(cp.standard_priors,16.,.0027,4)
    cp.wide=cp.ContactDynamics(cp.wide_priors,28.,.004,8)
    import rotation_controller as rc
    rc.RepositioningPushTExpert.contacts=np.asarray([[g.POINTS[k],g.NORMALS[k]] for k in g.POINTS])
    rc.RepositioningPushTExpert.center_of_mass=COM.copy();rc.COM=COM.copy()
    rotation_faces=[rc.Contact(k,g.POINTS[k],tuple(g.NORMALS[k])) for k in ROLE_IDS]
    rotation_faces += [rc.Contact(k,tuple(v['point']),tuple(v['normal'])) for k,v in model['forward_extra'].items()
                       if True]
    rc.CONTACTS=tuple(rotation_faces)
    OriginalContinuous=rc.ContinuousRotation;OriginalArc=rc.ArcRotation
    class SeedResponses:
        def reset(self):
            super().reset()
            d=self.environment.sim.data
            R=d.body_xmat[self.environment.cube_body_id].reshape(3,3)
            yaw=np.arctan2(R[1,0],R[0,0]);b=min(3,int(((yaw+np.pi)%(2*np.pi))/(np.pi/2)))
            for c in rc.CONTACTS:
                measured=model['standalone_rotation'].get(f'{c.name}:{b}',model['standalone_rotation'].get(f'{c.name}:all'))
                if measured:self.response[c.name]=(measured[0],np.array(measured[1]))
    class AContinuous(SeedResponses,OriginalContinuous):pass
    class AArc(SeedResponses,OriginalArc):pass
    rc.ContinuousRotation=AContinuous;rc.ArcRotation=AArc

    import translation_controller as tc
    tc.FACES=g.FACES;tc.FACE_BY_NAME=g.FACE_BY_NAME;tc.NORMALS=g.NORMALS;tc.CAPS=g.CAPS
    tc.YAW_PRIORS={k:v[2] for k,v in g.PRIORS.items() if k.startswith('y')}
    tc.YAW_PRIORS.update({k:v['median'][2] for k,v in model['forward_extra'].items() if k.startswith('y')})
    tc.RATES=tc.YAW_PRIORS.copy()
    import baseline as baseline
    baseline.ContinuousRotation=AContinuous;baseline.ArcRotation=AArc
    import joint_lookahead as jl
    jl.CAPS=g.CAPS; jl.predict_iou=g.predict_iou
    # Original extras are unmeasured T lever locations. Do not invent A measurements.
    jl.ADDED={}
    import forward_expert as fe
    fe.FACE_BY_NAME=g.FACE_BY_NAME;fe.CAPS=g.CAPS;fe.EXTRA={}
    def measured_augmentation(priors,faces):
        rates={k:np.array(v).copy() for k,v in priors.items()};fs=dict(faces)
        for name,item in model['forward_extra'].items():
            rates[name]=np.array(item['median']);fs[name]=jl.Face(tuple(item['point']),tuple(item['normal']))
            g.CAPS[name]=.065 if name.startswith('x') else .075
        return rates,fs
    fe.augmented=measured_augmentation
    INSTALLED=True

def verify():
    import forward_expert as fe,rotation_controller as rc,joint_lookahead as jl,geometry as g
    assert fe.run_forward.__module__=='forward_expert'
    assert fe.push.__module__=='forward_expert'
    assert jl.Lattice.__module__=='joint_lookahead'
    assert abs(g.predict_iou(np.zeros(3))-1)<1e-10
    assert {c.name for c in rc.CONTACTS} == set(g.FACE_BY_NAME) and set(ROLE_IDS) <= set(g.FACE_BY_NAME)
    assert any(rc.local_lever(c)>0 for c in rc.CONTACTS) and any(rc.local_lever(c)<0 for c in rc.CONTACTS)
    return dict(upstream_runner=True,upstream_rotation_fsm=True,upstream_staged_planner=True,
        upstream_lookahead=True,upstream_push=True,shape='A',translation_faces=len(g.FACES),rotation_faces=len(rc.CONTACTS),
        measured_forward_extras=len(g.FACES)-len(ROLE_IDS))

