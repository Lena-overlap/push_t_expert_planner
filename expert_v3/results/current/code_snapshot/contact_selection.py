import numpy as np
import forward_expert as fw

class ContactSelection:
    """Original four-contact forecast and local failed-contact suppression."""
    def __init__(self, angle, model):
        priors=dict(fw.CalibratedPlanner('wide' if abs(angle)>60.05 else 'standard',model).PRIORS)
        for k,(base,turn) in fw.EXTRA.items(): priors[k]=np.r_[priors[base][:2],turn]
        priors,self.faces=fw.augmented(priors,fw.FACE_BY_NAME)
        self.memory=fw.LocalMemory(priors,self.faces)
    def choose(self,r,stagnant):
        q=fw.pose(r.env)[3]; yaw=abs(np.rad2deg(q[2])); remaining=r.limit-len(r.actions)
        rotations=[fw.Proposal('rotation:'+k,0.,0.,'rotation') for k in
                   (('arc','continuous') if yaw>60 else ('continuous','arc'))]
        rotations=[p for p in rotations if remaining>=80 and yaw>4.5 and not self.memory.blocked(q,p)]
        if yaw>18 and rotations: return rotations[0]
        if np.linalg.norm(q[:2]) < .005 and yaw < 5:
            best = self.terminal_trim(r, q, remaining)
            if best is not None:
                return best
        options=self.memory.options(q,r.obs['robot0_eef_pos'],remaining,r.env.target_xy,r.env.target_yaw)
        if rotations and (not options or (yaw>6 and stagnant>=2)): return rotations[0]
        return options[0] if options else None

    def terminal_trim(self, r, q, remaining):
        from geometry import predict_iou
        from joint_lookahead import Lattice
        lattice = Lattice(self.memory.rates, self.faces)
        states, _, _, costs, lengths, ids = lattice.expand(
            q, np.asarray(r.obs['robot0_eef_pos'])[:2], [remaining-7],
            r.env.target_xy, r.env.target_yaw)
        best = None
        score = predict_iou(q)
        for i in np.flatnonzero(np.isfinite(costs[0])):
            face = lattice.names[ids[i]]
            for fraction in (.25, .5, .75, 1.):
                distance = lengths[0,i] * fraction
                if not .001 <= distance <= .006:
                    continue
                child = q + fraction * (states[0,i]-q)
                iou = predict_iou(child)
                if iou <= score:
                    continue
                candidate = fw.Proposal(face, distance, 1-iou, 'trim', predicted_iou=iou)
                if not self.memory.blocked(q,candidate):
                    best, score = candidate, iou
        return best

