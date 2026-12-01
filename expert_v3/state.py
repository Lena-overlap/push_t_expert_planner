import numpy as np
import forward_expert as fw

class StateEvaluator:
    def __init__(self, runner): self.r=runner
    @property
    def remaining(self): return self.r.limit-len(self.r.actions)
    @property
    def yaw(self): return abs(float(np.rad2deg(fw.pose(self.r.env)[3][2])))
    def terminal(self): return self.r.reached() or not fw.valid(self.r.m) or self.remaining<=0

class SafeHandoff:
    @staticmethod
    def staged(controller, obs):
        return (float(obs['robot0_eef_pos'][2])>=.896 and controller.phase in ('plan','four_lift','release')
                and controller._four_active is None and controller._four_planned is None)
    @staticmethod
    def rotation(controller, obs):
        return controller.done and float(obs['robot0_eef_pos'][2])>=.896

