from dataset import controller_args
from translation_controller import StagedTranslationController

def make_translation(env,args):
    """Original low-level parameters, without constructing a baseline scheduler."""
    c=controller_args(args)
    return StagedTranslationController(env,response_model=args.response_model,model_path=c.rotation_model,
        face_model_path=None,gripper_change_steps=c.close_steps,
        feedback_stop_margin_m=c.stop_margin_mm/1000,feedback_max_buffer_m=c.max_buffer_mm/1000,
        feedback_lookahead_steps=c.lookahead_steps,feedback_slowdown_start_m=c.slowdown_start_mm/1000,
        feedback_slow_command=c.slow_command,feedback_fast_command=c.fast_command,
        feedback_yaw_guard_deg=0.,y_guard_enabled=True,y_guard_max_error_deg=c.y_guard_limit_deg,
        y_guard_worsening_deg=c.y_guard_worsen_deg,motion_evidence_enabled=True)
