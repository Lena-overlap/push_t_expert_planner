import numpy as np
import forward_expert as fw
from contracts import Status,TaskResult
from state import SafeHandoff
from telemetry import ContactReports

class RotationTask:
    """A task owns all contact retries until the original rotation session ends."""
    def __init__(self,r,kind,initial=False,response=None):
        from rotation_controller import ArcRotation,ContinuousRotation
        from unified_rotation import UnifiedRotation
        self.r=r; self.kind=kind; self.initial=initial
        cls=ArcRotation if kind=='arc' else ContinuousRotation
        seed=cls(r.env).response.copy()
        if response:seed.update(response)
        remaining=r.limit-len(r.actions)
        budget=240 if initial else min(240 if kind=='arc' else 150,remaining)
        attempts=5 if initial else (3 if kind=='arc' else 2)
        self.controller=UnifiedRotation(r.env,configuration=kind,response_seed=seed,
            goal_deg=2.5,budget_steps=budget,max_attempts=attempts)
        if not initial:self.controller.closed=True;self.controller._phase('plan')
        self.reports=ContactReports(r,self.controller,'rotation_'+kind)
        self.recovery_reason=None
    def check_position(self):
        from recovery import position_exceeded
        if position_exceeded(self.r):
            self.recovery_reason='position_limit'
            self.controller._abort='position_recovery'
    def run(self):
        r=self.r;c=self.controller
        if not self.initial:
            while not c.done and len(r.actions)<r.limit and fw.valid(r.m):
                if fw.ok(r.m,r.env):return r.release()
                self.check_position()
                command=c.action(r.obs);self.reports.flush()
                if not r.step(command,('loop','rotate_'+c.phase)):return False
            if fw.ok(r.m,r.env):return r.release()
            return fw.valid(r.m) and r.prepare(True)
        while len(r.actions)<r.limit and fw.valid(r.m) and not r.reached():
            self.check_position()
            if c.done:
                if SafeHandoff.rotation(c,r.obs):
                    if self.recovery_reason:return TaskResult(Status.RECOVER,self.recovery_reason)
                    if not fw.ok(r.m,r.env) and not c.completed:
                        return TaskResult(Status.BLOCKED,'staged_exhausted')
                    return TaskResult(Status.COMPLETE,'rotation_finished')
                eef=np.asarray(r.obs['robot0_eef_pos'],float)
                command=c._move(eef,np.r_[eef[:2],.91],gripper=1. if(c.closed or c.close_count)else -1.)
            else:command=c.action(r.obs)
            self.reports.flush();r.step(command,('initial_rotation',c.phase))
        return TaskResult(Status.TERMINAL,'episode_end')

