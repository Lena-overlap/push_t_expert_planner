"""Shared rotation FSM; generated once by build_rotation.py, editable and auditable.
Short/arc differ only in selection and continuation policy. Upstream src is untouched.
"""
from rotation_controller import *
class UnifiedRotation:
    """Standalone closed-gripper rotation, with feedback through all phases.

    Contact is not switched in the middle of a stroke. During servo, the local
    material contact target and push normal rotate with the measured Tee pose.
    If the current contact is ineffective, retreat/lift before trying a new one.
    """
    def __init__(self, environment, *, goal_deg=2.5, budget_steps=240, max_attempts=5,
                 close_steps=24, configuration="arc", response_seed=None):
        if not 0 < goal_deg < 15 or budget_steps < 80 or max_attempts < 1 or close_steps < 1:
            raise ValueError('Invalid rotation limits')
        self.configuration = configuration
        self.response_seed = response_seed or {}
        self.environment = environment
        self.goal_deg = float(goal_deg)
        self.budget_steps = int(budget_steps)
        self.max_attempts = int(max_attempts)
        self.close_steps = int(close_steps)
        self.reset()

    def reset(self):
        self.phase = 'raise'
        self.phase_steps = 0
        self.steps = 0
        self.closed = False
        self.close_count = 0
        self.done = False
        self.completed = False
        self.exit_reason = ''
        self.attempts = 0
        self.samples = []
        self.blocked = set()
        self.response = {k:(v[0], np.array(v[1]).copy()) for k,v in self.response_seed.items()}
        self.active = None
        self.initial_xy = None
        self.best_error_deg = float('inf')
        self._abort = ''

    def _phase(self, phase):
        self.phase, self.phase_steps = phase, 0

    def _goal(self):
        return self.environment.sim.data.body_xpos[self.environment.target_body_id, :2].copy()

    def _error(self, yaw):
        return wrapped(self.environment.target_yaw-yaw)

    def _move(self, eef, desired, wrist=None, cap=.65, gripper=1.):
        xyz = np.clip((np.asarray(desired)-eef)*18., -cap, cap)
        rot = np.zeros(3)
        if wrist is not None:
            site = self.environment.robots[0].eef_site_id['right']
            current = self.environment.sim.data.site_xmat[site].reshape(3,3)
            rot = np.clip(Rotation.from_matrix(wrist @ current.T).as_rotvec()/.5, -.5, .5)
        return np.r_[xyz, rot, gripper]

    def _finish(self, reason, error, valid):
        self.completed = bool(valid and abs(np.rad2deg(error)) <= self.goal_deg)
        self.exit_reason = 'aligned' if self.completed else reason
        self.done = True
        self._phase('done')

    def _retreat(self, eef, yaw, reason):
        a = self.active
        if a is not None:
            a['stop_reason'] = reason
            if 'servo_start_path' in a:
                a['servo_path_at_stop_m'] = float(a['eef_path_m']-a['servo_start_path'])
            _, n = face_world(a['contact'], a['start_xy'], yaw)
            a['retreat_target'] = np.r_[eef[:2]-.015*n, eef[2]]
        self._phase('retreat' if a is not None and eef[2]<.885 else 'lift')

    def _finalize_attempt(self, pos, yaw, eef):
        a = self.active
        if a is None:
            return
        angle = self._error(yaw)
        turn = wrapped(yaw-a['start_yaw'])
        delta = pos-a['start_xy']
        dist = float(np.linalg.norm(delta))
        progress = abs(a['start_error'])-abs(angle)
        goal = self._goal()
        before, after = np.linalg.norm(goal-a['start_xy']), np.linalg.norm(goal-pos)
        name = a['contact'].name
        # Only learn when there was measurable motion; no-contact is not a
        # zero-rate calibration. Use complete stroke incl. retreat for ranking.
        if dist >= .001 and abs(turn) >= np.deg2rad(.25):
            local_dir = rotation_2d(-a['start_yaw']) @ delta / dist
            rate = float(np.clip(turn/dist, -80, 80))
            if name in self.response:
                old_rate, old_dir = self.response[name]
                rate, local_dir = .25*old_rate+.75*rate, .25*old_dir+.75*local_dir
            self.response[name] = (rate, local_dir)
        if progress < np.deg2rad(.75) or after-before > .035:
            self.blocked.add(name)
        else:
            # Keep the same effective contact eligible on the next stroke.
            self.blocked.discard(name)
        self.samples.append(dict(attempt=self.attempts, contact=name,
            geometric_lever_m=local_lever(a['contact']),
            initial_signed_error_deg=float(np.rad2deg(a['start_error'])),
            final_signed_error_deg=float(np.rad2deg(angle)),
            net_turn_deg=float(np.rad2deg(turn)),
            net_progress_deg=float(np.rad2deg(progress)),
            net_translation_m=dist, goal_distance_before_m=float(before),
            goal_distance_after_m=float(after),
            contact_api_available=a['contact_api_available'],
            contact_frames=a['contact_frames'], motion_evidence=a['motion_evidence'],
            seek_steps=a['seek_steps'], servo_steps=a['servo_steps'],
            contact_acquired=a['contact_acquired'], stop_reason=a.get('stop_reason',''),
            steps_used=self.steps-a['start_step'],
            object_path_m=a['object_path_m'], eef_path_m=a['eef_path_m'],
            servo_path_at_stop_m=float(a.get('servo_path_at_stop_m',0.)),
            continuation_used=bool(a.get('continuation_used',False)),
            servo_path_cap_m=float(a.get('servo_path_cap_m',.105)),
            forecast_x_error_m=a.get('forecast_x_error_m'),forecast_y_error_m=a.get('forecast_y_error_m'),
            forecast_workspace_ok=a.get('forecast_workspace_ok'),forecast_cost=a.get('forecast_cost'),
            continuation_forecast_ok=a.get('continuation_forecast_ok'),
            continuation_y_error_m=a.get('continuation_y_error_m'),
            continuation_path_needed_m=a.get('continuation_path_needed_m')))
        self.active = None

    def action(self, observation):
        env = self.environment
        eef = np.asarray(observation['robot0_eef_pos'], float)
        pos, yaw = angular_pose(env)
        angle = self._error(yaw)
        err = abs(float(np.rad2deg(angle)))
        m = env.task_metrics()
        valid = bool(m['upright'] and m['on_table'])
        if self.initial_xy is None:
            self.initial_xy = pos.copy()
        self.best_error_deg = min(self.best_error_deg,err)
        if self.done:
            return np.r_[np.zeros(6), 1. if self.closed else -1.]
        self.steps += 1
        self.phase_steps += 1
        a = self.active
        if a is not None:
            a['object_path_m'] += float(np.linalg.norm(pos-a['last_xy']))
            a['eef_path_m'] += float(np.linalg.norm(eef[:2]-a['last_eef']))
            a['last_xy'], a['last_eef'] = pos.copy(), eef[:2].copy()
            if self.phase in ('descend','seek','servo'):
                available, hit = tee_robot_contact(env)
                a['contact_api_available'] |= bool(available)
                a['contact_frames'] += int(hit)
            else:
                hit = False
        else:
            hit = False
        if not valid:
            self._abort = 'invalid_pose'
        # Reserve time to disengage rather than stop while loaded against T.
        if self.steps >= self.budget_steps-20 and not self._abort:
            self._abort = 'rotation_budget'
        if self.phase in ('approach','descend','seek','servo'):
            if self._abort or err <= self.goal_deg-0.5:
                self._retreat(eef,yaw,self._abort or 'yaw_goal')
        if self.phase in ('raise','close','plan') and self._abort and self.active is None:
            if eef[2] >= .896 or self.steps >= self.budget_steps:
                self._finish(self._abort,angle,valid and eef[2]>=.896)
                return np.r_[np.zeros(6),1. if (self.closed or self.close_count) else -1.]
            return self._move(eef,np.r_[eef[:2],HIGH_Z],gripper=1. if (self.closed or self.close_count) else -1.)
        if self.phase == 'raise':
            if eef[2] < .900:
                return self._move(eef,np.r_[eef[:2],HIGH_Z],gripper=-1.)
            self._phase('close')
        if self.phase == 'close':
            if eef[2] < .896:
                return self._move(eef,np.r_[eef[:2],HIGH_Z],gripper=1. if self.close_count else -1.)
            self.close_count += 1
            if self.close_count >= self.close_steps:
                self.closed = True
                self._phase('plan')
            return np.r_[np.zeros(6),1.]
        if self.phase == 'plan':
            if eef[2] < .896:
                return self._move(eef,np.r_[eef[:2],HIGH_Z])
            if err <= self.goal_deg or self._abort or self.attempts >= self.max_attempts:
                self._finish(self._abort or 'attempt_limit',angle,valid)
                return np.r_[np.zeros(6),1.]
            from rotation_lookahead import pick
            choice = pick(pos,yaw,angle,eef,self._goal(),self.blocked,self.response,env.target_yaw)
            if choice is None:
                self._finish('no_feasible_contact',angle,valid)
                return np.r_[np.zeros(6),1.]
            _, c, approach, forecast = choice
            _, normal = face_world(c,pos,yaw)
            self.attempts += 1
            self.active = a = dict(contact=c, start_xy=pos.copy(),start_yaw=yaw,start_error=angle,
                start_step=self.steps, approach=approach.copy(),
                wrist=RepositioningPushTExpert.wrist_rotation(self,normal),
                last_xy=pos.copy(),last_eef=eef[:2].copy(),object_path_m=0.,eef_path_m=0.,
                contact_frames=0,contact_api_available=False,motion_evidence=False,
                contact_acquired=False,seek_steps=0,servo_steps=0,**forecast)
            self._phase('approach')
        if self.phase == 'approach':
            a = self.active
            desired = np.r_[a['approach'],HIGH_Z]
            site = env.robots[0].eef_site_id['right']
            current = env.sim.data.site_xmat[site].reshape(3,3)
            orient_error = Rotation.from_matrix(a['wrist'] @ current.T).magnitude()
            if np.linalg.norm(eef-desired)<.009 and orient_error<.12:
                self._phase('descend')
            elif self.phase_steps>=45:
                self._retreat(eef,yaw,'approach_timeout')
            else:
                return self._move(eef,desired,a['wrist'])
        if self.phase == 'descend':
            a = self.active
            desired = np.r_[a['approach'],PUSH_Z]
            if np.linalg.norm(eef-desired)<.006 or hit:
                a['seek_start_xy'], a['seek_start_yaw'] = pos.copy(), yaw
                a['seek_start_eef'] = eef[:2].copy()
                self._phase('seek')
            elif self.phase_steps>=30:
                self._retreat(eef,yaw,'descend_timeout')
            else:
                return self._move(eef,desired,a['wrist'],cap=.45)
        if self.phase in ('seek','servo'):
            a = self.active
            p, n = face_world(a['contact'],pos,yaw)
            tangent = np.array([-n[1],n[0]])
            offset = eef[:2]-p
            # Contact is physical collision or separately labelled motion
            # evidence after seeking, not merely crossing a geometric plane.
            moved = (np.linalg.norm(pos-a['seek_start_xy'])>.0006 or
                     abs(wrapped(yaw-a['seek_start_yaw']))>np.deg2rad(.3))
            a['motion_evidence'] |= bool(moved)
            if self.phase=='seek':
                a['seek_steps'] += 1
                if hit or moved or a['contact_frames']>0:
                    a['contact_acquired'] = True
                    a['tangent_offset'] = float(np.clip(offset@tangent,-.012,.012))
                    a['servo_start_error'] = err
                    a['best_servo_error'] = err
                    a['last_progress_step'] = self.steps
                    a['servo_start_path'] = a['eef_path_m']
                    self._phase('servo')
                elif a['seek_steps']>=26 or np.linalg.norm(eef[:2]-a['seek_start_eef'])>.052:
                    self._retreat(eef,yaw,'no_contact')
                else:
                    xy = .24*n + np.clip(-8.*float(offset@tangent),-.15,.15)*tangent
                    return np.r_[xy,np.clip((PUSH_Z-eef[2])*18.,-.25,.25),self._move(eef,eef,a['wrist'])[3:6],1.]
            if self.phase=='servo':
                a['servo_steps'] += 1
                if err<a['best_servo_error']-.35:
                    a['best_servo_error'] = err
                    a['last_progress_step'] = self.steps
                overshoot = angle*a['start_error'] < 0 and err>self.goal_deg
                wrong = err>a['best_servo_error']+2.0
                stalled = self.steps-a['last_progress_step']>=10
                drift = np.linalg.norm(pos-self._goal())-np.linalg.norm(a['start_xy']-self._goal())>.035
                outside = np.any(pos<[-.22,-.23]) or np.any(pos>[.18,.23])
                if self.configuration == 'arc':
                    # At the old 105mm cutoff, estimate the remaining arc from
                    # the current measured progress and path. Continue if it fits
                    # within the bounded continuation/workspace and time bounds. No seed/angle
                    # lookup, and the original physical vetoes remain active.
                    path = a['eef_path_m']-a['servo_start_path']
                    progress = a['servo_start_error']-err
                    # Integrate body-frame displacement per radian, using recent
                    # observed pose increments rather than a fixed world direction.
                    prev=a.get('arc_prev')
                    if prev is not None:
                        prev_pos,prev_yaw=prev
                        dtheta=wrapped(yaw-prev_yaw)
                        if dtheta*a['start_error']>0 and abs(dtheta)>np.deg2rad(.15):
                            local=rotation_2d(-prev_yaw-dtheta/2)@(pos-prev_pos)/abs(dtheta)
                            if np.linalg.norm(local)<.25:
                                a['arc_local_per_rad']=.75*a.get('arc_local_per_rad',local)+.25*local
                    a['arc_prev']=(pos.copy(),yaw)
                    if path>=.105 and progress>=25. and err>self.goal_deg and not a.get('continuation_used'):
                        v=a.get('arc_local_per_rad',np.asarray(a['contact'].normal)*.080)
                        end,centers,tools=arc_forecast(pos,yaw,angle,v,a['contact'])
                        path_needed=path*(1.+err/max(progress,1.))*1.08
                        steps_needed=int(np.ceil(a['servo_steps']*err/max(progress,1.)*1.20))+8
                        residual=rotation_2d(-env.target_yaw)@(self._goal()-end)
                        good=arc_safe(centers,tools)
                        a.update(continuation_forecast_ok=good,continuation_y_error_m=float(residual[1]),continuation_path_needed_m=float(path_needed))
                        # Finish as much of the useful arc as possible without a
                        # needless reposition, even if another contact may be needed.
                        if (good and path_needed<=.285 and self.steps+steps_needed<self.budget_steps-20
                                and not(overshoot or wrong or stalled or drift or outside)):
                            a['continuation_used']=True
                    cap = .265 if a.get('continuation_used',False) else .105
                    a['servo_path_cap_m'] = cap
                    outside = outside or bool(np.any(eef[:2]<[-.29,-.28]) or np.any(eef[:2]>[.25,.28]))
                    too_far = path>cap or a['servo_steps']>=80
                else:
                    # Ordinary strokes retain the established 105 mm cap. A large
                    # first stroke that already corrected >35 deg, with <=15 deg
                    # remaining, can finish without another approach/descent.
                    # All original wrong-turn, stall, drift and workspace guards
                    # remain independent vetoes. Only a bounded extension is allowed.
                    path = a['eef_path_m']-a['servo_start_path']
                    if (path>=.105 and abs(np.rad2deg(a['start_error']))>=45.
                            and abs(np.rad2deg(a['start_error']))-err>=35.
                            and self.goal_deg<err<=15.
                            and not (overshoot or wrong or stalled or drift or outside)
                            and self.steps < self.budget_steps-20):
                        a['continuation_used'] = True
                    cap = .155 if a.get('continuation_used',False) else .105
                    a['servo_path_cap_m'] = cap
                    too_far = path>cap or a['servo_steps']>=65
                if overshoot or wrong or stalled or drift or outside or too_far:
                    reason = ('yaw_crossed' if overshoot else 'wrong_turn' if wrong else 'no_yaw_progress' if stalled else 'away_drift' if drift else 'workspace' if outside else 'stroke_limit')
                    self._retreat(eef,yaw,reason)
                else:
                    # Update the normal AND material contact's tangential position
                    # with measured yaw. Keep the gripper closed and rotate wrist
                    # with the object within one continuous contact segment.
                    speed = float(np.clip(.018*err,.08,.36))
                    correction = np.clip(12.*(a['tangent_offset']-float(offset@tangent)),-.20,.20)
                    xy = speed*n + correction*tangent
                    rz = np.eye(3); rz[:2,:2] = rotation_2d(wrapped(yaw-a['start_yaw']))
                    wrist = rz@a['wrist']
                    return np.r_[np.clip(xy,-.55,.55),np.clip((PUSH_Z-eef[2])*18.,-.25,.25),self._move(eef,eef,wrist)[3:6],1.]
        if self.phase == 'retreat':
            a = self.active
            if np.linalg.norm(eef-a['retreat_target'])<.005 or self.phase_steps>=12:
                self._phase('lift')
            else:
                return self._move(eef,a['retreat_target'],cap=.45)
        if self.phase == 'lift':
            if eef[2]<.896:
                # No sideways repositioning or opening after a lift timeout.
                if self.phase_steps>=24:
                    self._abort='lift_timeout'
                    self._finalize_attempt(pos,yaw,eef)
                    self._finish(self._abort,angle,False)
                return self._move(eef,np.r_[eef[:2],HIGH_Z])
            self._phase('settle')
        if self.phase == 'settle':
            if self.phase_steps>=4:
                self._finalize_attempt(pos,yaw,eef)
                if err<=self.goal_deg or self._abort:
                    self._finish(self._abort or 'aligned',angle,valid)
                else:
                    self._phase('plan')
            return np.r_[np.zeros(6),1.]
        return np.r_[np.zeros(6),1. if self.closed else -1.]
