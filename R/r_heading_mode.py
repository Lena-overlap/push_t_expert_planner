def configure(env,mode='directed',tolerance_deg=5.):
    import forward_expert as fw
    if not hasattr(fw,'_r_original_ok'): fw._r_original_ok=fw.ok
    original=fw._r_original_ok
    fw.ok=lambda m,e: original(m,e) and m['yaw_error_degrees']<=tolerance_deg
    env._check_success=lambda: fw.ok(env.task_metrics(),env)

def directed_cases():
    # Adjacent signed cases use independent scene seeds. No per-seed tuning.
    return [(10200+i, sign*angle)
            for i, (angle, sign, repeat) in enumerate(
                (a, s, r) for a in (60., 90., 120., 150., 165., 180.)
                for s in (1., -1.) for r in range(2))]
