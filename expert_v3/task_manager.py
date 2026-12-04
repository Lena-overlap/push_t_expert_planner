import numpy as np
import forward_expert as fw
from contracts import Status,TaskResult
from state import StateEvaluator
from rotation_task import RotationTask
from translation_task import TranslationTask

class TaskManager:
    def __init__(self,r,args,angle,model):
        self.r=r;self.args=args;self.angle=angle;self.model=model
        self.state=StateEvaluator(r);self.events=[];self.transitions=[]
        self.contacts=None;self.stagnant=0
        self.recovering=False;self.recovery_contacts=0;self.rotation_response={}
        self.recovery_events=[]
    def request_recovery(self,rotation):
        # Preserve baseline behavior until recovery actually requires a resume.
        if rotation.recovery_reason or self.rotation_response:
            self.rotation_response.update(rotation.controller.response)
        if rotation.recovery_reason:
            self.recovering=True;self.recovery_contacts=0
            self.recovery_events.append(dict(step=len(self.r.actions),event='requested',reason=rotation.recovery_reason))
    def execute_contact(self,p,execute):
        r=self.r;q=fw.pose(r.env)[3];t=len(r.actions);iou=float(r.m['iou'])
        clear=execute();end=fw.pose(r.env)[3];elapsed=len(r.actions)-t
        moved_during_recovery = (self.recovering and fw.valid(r.m)
                                 and np.linalg.norm(end[:2]-q[:2]) >= .004)
        self.contacts.memory.record(q,end,p,clear or moved_during_recovery,elapsed)
        self.events.append(dict(trial=len(self.events)+1,mode=p.mode,face=p.face,distance_m=p.distance,
            parent_steps=t,steps=len(r.actions),elapsed=elapsed,parent_iou=iou,iou=r.m['iou'],
            yaw_deg=r.m['yaw_error_degrees'],position_m=r.m['position_error'],clear=clear,success=r.reached(),
            predicted_terminal_iou=p.predicted_iou,actual_yaw_change_deg=np.rad2deg(fw.wrapped(end[2]-q[2]))))
        if r.reached():return TaskResult(Status.TERMINAL,'success')
        if not fw.valid(r.m):return TaskResult(Status.TERMINAL,'invalid_pose')
        if not clear and not r.prepare(True):return TaskResult(Status.TERMINAL,'disengage_failed')
        value=float(fw.loss(fw.pose(r.env)[3]));current_iou=float(r.m['iou'])
        improved=value<self.best_loss-.002 or current_iou>self.best_iou+.015
        self.best_loss=min(self.best_loss,value);self.best_iou=max(self.best_iou,current_iou)
        self.stagnant=0 if improved else self.stagnant+1
        if self.stagnant>=6:
            from recovery import position_exceeded
            if p.mode == 'rotation' and position_exceeded(r):
                # Let the exit from an out-of-bounds rotation reach its recovery path.
                return None
            return TaskResult(Status.TERMINAL,'no_progress_6_contacts')
    def run(self):
        r=self.r;init=r.start();r.expected_initial=init.sig.copy()
        r.initial_node = init
        rec = getattr(r, "recorder_factory", fw.DemoRecorder)()
        rec.observe(r.obs,r.env,r.m,fw.ok(r.m,r.env));r.recording=rec;r.best_forward=init
        rotation=None;translation=None;proposal=None;reason='step_cap'
        task='rotation' if self.state.yaw>=15 else 'translation'
        initial=True
        while not self.state.terminal():
            self.transitions.append(dict(step=len(r.actions),task=task,yaw_deg=self.state.yaw))
            if task=='rotation' and initial:
                rotation=RotationTask(r,'arc' if self.state.yaw>60.05 else 'continuous',True)
                result=rotation.run()
                self.request_recovery(rotation)
                if result.status==Status.TERMINAL:reason=result.reason;break
                translation=TranslationTask(r,self.args,rotation,skip_staged=result.status in (Status.BLOCKED,Status.RECOVER))
                task='translation';initial=False
            elif task=='translation':
                if translation is None:translation=TranslationTask(r,self.args)
                initial=False
                result=translation.run(self)
                if result.status==Status.ROTATE:
                    proposal=result.proposal;task='rotation';continue
                reason=result.reason;break
            else:
                rot=RotationTask(r,proposal.face.split(':')[1],response=self.rotation_response)
                result=self.execute_contact(proposal,rot.run)
                self.request_recovery(rot)
                if result is not None:reason=result.reason;break
                task='translation';continue
            reason=result.reason
            if self.state.terminal():break
        if self.contacts is not None and fw.ok(r.m,r.env) and not r.reached():r.release()
        if r.reached():reason='success'
        elif not fw.valid(r.m):reason='invalid_pose'
        elif self.state.remaining<=0 and self.contacts is None:reason='step_cap'
        elif self.state.remaining<35 and reason=='step_cap':reason='insufficient_protection_budget'
        r.recording=None
        return r.node(True),rec,self.events,reason

def run(r,args,angle,model,rotation_seed=None,goal_deg=2.5):
    if goal_deg!=2.5:raise ValueError('v3 compatibility baseline uses original 2.5 degree rotation goal')
    manager=TaskManager(r,args,angle,model)
    result=manager.run();r.v3_transitions=manager.transitions
    r.v3_recovery_events=manager.recovery_events
    return result
