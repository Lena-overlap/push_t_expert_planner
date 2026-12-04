import numpy as np
import forward_expert as fw
from contracts import Status,TaskResult
from state import SafeHandoff
from telemetry import ContactReports
from controller_factory import make_translation

class TranslationTask:
    """Keep staged plans and lookahead contacts inside one translation task.

    Legacy fine-angle servo is retained inside the compatibility controller;
    independent Continuous/Arc sessions are requested from the task manager.
    """
    def __init__(self,r,args,rotation=None,skip_staged=False):
        self.c=None if skip_staged else make_translation(r.env,args)
        self.r=r;self.handoff=rotation is not None;self.exhausted=skip_staged;self.idle=0
        self.rotation=rotation
        self.reports=ContactReports(r,self.c,'translation')
        if rotation is not None and self.c is not None:
            self.c.grip_mode='closed' if rotation.controller.closed else 'open'
            self.c.mode='translate';self.c.rotate_completed=rotation.controller.completed
            self.c.rotate_budget_steps=0;self.c.large_route=True
            self.c.wide_angle_route=rotation.kind=='arc'
    def run(self,manager):
        """Own both planning phases; yield only a rotation request or termination."""
        if not self.exhausted:
            result=self.run_staged()
            if result.status==Status.TERMINAL:return result
            if result.reason == 'staged_repeated_cancel':
                manager.transitions.append(dict(step=len(self.r.actions),
                    task='translation_contact_selection', reason=result.reason))
        if manager.contacts is None:
            from contact_selection import ContactSelection
            if self.c is None:
                safe=SafeHandoff.rotation(self.rotation.controller,self.r.obs)
                closed=self.rotation.controller.closed
            else:
                safe=SafeHandoff.staged(self.c,self.r.obs)
                closed=self.c.grip_mode=='closed'
            if not safe:return TaskResult(Status.TERMINAL,'unsafe_handoff')
            if not self.r.prepare(closed):return TaskResult(Status.TERMINAL,'prepare_failed')
            manager.contacts=ContactSelection(manager.angle,manager.model)
            manager.best_loss=float(fw.loss(fw.pose(self.r.env)[3]))
            manager.best_iou=float(self.r.m['iou'])
        return self.run_lookahead(manager)
    def run_staged(self):
        r=self.r;c=self.c
        cancel_count = 0
        cancel_pose = None
        while len(r.actions)<r.limit and fw.valid(r.m) and not r.reached():
            safe=SafeHandoff.staged(c,r.obs)
            before=fw.pose(r.env)[3];eef=np.asarray(r.obs['robot0_eef_pos']).copy()
            request_handoff = (cancel_count >= 2 and not fw.ok(r.m,r.env)
                and np.linalg.norm(before[:2]) < .001
                and fw.close_pose(cancel_pose,before,.0002,.2))
            if safe and request_handoff:
                # Hold the raised gripper for one control tick before replanning.
                hold = np.zeros(7)
                hold[-1] = 1. if c.grip_mode == 'closed' else -1.
                r.step(hold, ('translation', 'handoff_settle'))
                if not fw.valid(r.m) or r.reached() or len(r.actions) >= r.limit:
                    return TaskResult(Status.TERMINAL, 'episode_end')
                self.exhausted = True
                return TaskResult(Status.BLOCKED,'staged_repeated_cancel')
            exhausted=getattr(c,'joint_terminal',False) or (getattr(c,'large_route',False) and getattr(c,'joint_attempts',0)>=3) or getattr(c,'_v5_terminal',False)
            if not fw.ok(r.m,r.env) and safe and exhausted:
                self.exhausted=True;return TaskResult(Status.BLOCKED,'staged_exhausted')
            c.pause_after_retreat = request_handoff
            aborts_before = c.feedback_pre_push_aborts
            cmd=c.action(r.obs);self.reports.flush()
            if c.feedback_pre_push_aborts > aborts_before:
                if cancel_pose is None or not fw.close_pose(cancel_pose,before,.0002,.2):
                    cancel_pose = before.copy()
                    cancel_count = 0
                cancel_count += 1
            elif cancel_pose is not None and not fw.close_pose(cancel_pose,before,.0002,.2):
                cancel_pose = None
                cancel_count = 0
            r.step(cmd,('translation' if self.handoff else 'small_'+str(c.mode),str(c.phase)))
            after=fw.pose(r.env)[3]
            quiet=np.linalg.norm(cmd[:6])<.025 and fw.close_pose(before,after,.0002,.2) and np.linalg.norm(r.obs['robot0_eef_pos']-eef)<.0005
            self.idle=self.idle+1 if quiet and SafeHandoff.staged(c,r.obs) else 0
            if self.idle>=15 and not fw.ok(r.m,r.env):
                self.exhausted=True;return TaskResult(Status.BLOCKED,'staged_idle')
        return TaskResult(Status.TERMINAL,'episode_end')
    @staticmethod
    def run_lookahead(manager):
        r=manager.r
        while r.limit-len(r.actions)>=35 and fw.valid(r.m):
            if fw.ok(r.m,r.env):r.release()
            if r.reached():return TaskResult(Status.TERMINAL,'success')
            if not r.prepare(True):return TaskResult(Status.TERMINAL,'prepare_failed')
            if r.reached():return TaskResult(Status.TERMINAL,'success')
            if manager.recovering:
                from recovery import rotation_ready
                if manager.recovery_contacts and rotation_ready(r) and r.m['position_error'] < .075:
                    manager.recovering=False
                    manager.recovery_events.append(dict(step=len(r.actions),event='ready',contacts=manager.recovery_contacts))
                    if manager.state.yaw>2.5:
                        kind='arc' if manager.state.yaw>60 else 'continuous'
                        return TaskResult(Status.ROTATE,'position_recovered',fw.Proposal('rotation:'+kind,0.,0.,'rotation'))
                if manager.recovering:
                    options=manager.contacts.translation_options(r,fw.pose(r.env)[3],r.limit-len(r.actions),recovering=True)
                    proposal=options[0] if options else None
                else:proposal=manager.contacts.choose(r,manager.stagnant)
            else:proposal=manager.contacts.choose(r,manager.stagnant)
            if manager.recovering and proposal is None:return TaskResult(Status.TERMINAL,'no_recovery_contact')
            if proposal is None:return TaskResult(Status.TERMINAL,'no_new_contact')
            if proposal.mode=='rotation':return TaskResult(Status.ROTATE,'rotation_requested',proposal)
            result=manager.execute_contact(proposal,lambda:fw.push(r,proposal,manager.contacts.faces))
            if manager.recovering:
                manager.recovery_contacts+=1
                manager.recovery_events.append(dict(step=len(r.actions),event='translation_contact',face=proposal.face))
            if result is not None:return result
        return TaskResult(Status.TERMINAL,'step_cap')

