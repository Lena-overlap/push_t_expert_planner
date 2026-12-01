from dataclasses import replace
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
        options=self.translation_options(r, q, remaining)
        if rotations and (not options or (yaw>6 and stagnant>=2)): return rotations[0]
        if not options:
            return None
        proposal = options[0]
        last_stalled = self.memory.history and self.memory.history[-1].stalled
        if (stagnant >= 2 or last_stalled) and yaw < 5 and .020 < np.linalg.norm(q[:2]) < .070 and proposal.distance > .035:
            shorter = replace(proposal, distance=.022)
            if not self.memory.blocked(q, shorter):
                return shorter
        return proposal

    def translation_options(self, r, q, remaining, *, recovering=False):
        eef = r.obs['robot0_eef_pos']
        options = self.memory.options(q, eef, remaining, r.env.target_xy, r.env.target_yaw)
        pos_error = np.linalg.norm(q[:2])
        yaw_error = abs(q[2])

        def safe_first_step(child):
            next_pos = np.linalg.norm(child[:2])
            next_yaw = abs(fw.wrapped(child[2]))
            if recovering:
                return next_pos < pos_error - .002
            return (next_pos <= pos_error + .012
                    and (pos_error >= .065 or next_yaw <= yaw_error + np.deg2rad(7)))

        def predict(p):
            rate = self.memory.rates[p.face]
            return q + np.r_[fw.rot(q[2]) @ rate[:2], rate[2]] * p.distance

        safe = [p for p in options if safe_first_step(predict(p))]
        near_position = pos_error < .020 and yaw_error > np.deg2rad(10)
        if safe and not near_position:
            return safe

        # The multi-contact search keeps only the best route for each face.
        # Compare shorter first strokes when none of those routes starts safely.
        from joint_lookahead import Lattice
        lattice = Lattice(self.memory.rates, self.faces)
        children, _, _, costs, lengths, ids = lattice.expand(
            q, np.asarray(eef)[:2], [remaining-7], r.env.target_xy, r.env.target_yaw)
        choices = []
        for i in np.flatnonzero(np.isfinite(costs[0])):
            child = children[0,i]
            if not safe_first_step(child):
                continue
            if near_position and not recovering:
                if lengths[0,i] > .018 or abs(fw.wrapped(child[2])) >= yaw_error:
                    continue
                if np.linalg.norm(child[:2]) > max(.009, pos_error+.006):
                    continue
            score = float(np.linalg.norm(child[:2]) if recovering else fw.loss(child))
            if score >= (pos_error if recovering else fw.loss(q)):
                continue
            proposal = fw.Proposal(lattice.names[ids[i]], lengths[0,i], score, 'push')
            if not self.memory.blocked(q, proposal):
                choices.append(proposal)
        return sorted(choices, key=lambda p:p.estimate) or safe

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

