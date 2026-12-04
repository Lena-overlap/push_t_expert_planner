"""Explicit symmetry-aware or directed-heading evaluation for S."""
import numpy as np


def configure(env, mode='equivalent', tolerance_deg=5.):
    import forward_expert as fw
    if not hasattr(fw, '_s_original_ok'):
        fw._s_original_ok = fw.ok
    original = fw._s_original_ok
    if mode == 'directed':
        fw.ok = lambda m, e: original(m, e) and m['yaw_error_degrees'] <= tolerance_deg
        env._check_success = lambda: fw.ok(env.task_metrics(), env)
    else:
        fw.ok = original


def reset(env, seed, angle, mode='equivalent'):
    from dataset import exact_yaw_reset, reseed
    obs = exact_yaw_reset(env, seed, angle, reseed)
    if mode == 'equivalent':
        from calibrate_s import pose, wrap
        _, yaw = pose(env)
        env.target_yaw = float(yaw + .5 * wrap(2 * (env.target_yaw-yaw)))
    return obs


def directed_cases():
    # Adjacent signed cases use independent scene seeds. No per-seed tuning.
    return [(10200+i, sign*angle)
            for i, (angle, sign, repeat) in enumerate(
                (a, s, r) for a in (60., 90., 120., 150., 165., 180.)
                for s in (1., -1.) for r in range(2))]
