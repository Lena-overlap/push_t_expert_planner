"""Render actual recorded S actions and verify final state, for success or failure."""
import argparse,json,sys
from pathlib import Path
from types import SimpleNamespace
import numpy as np
ROOT=Path(__file__).parent.parent
sys.path[:0]=[str(ROOT/'S'),str(ROOT/'expert_v3'),str(ROOT/'src')]
from t_aligned_adapter import install
from s_environment import make_env

def main():
    ap=argparse.ArgumentParser();ap.add_argument('batch',type=Path);ap.add_argument('--seed',type=int,required=True);ap.add_argument('--arm',default='v3_lookahead');a=ap.parse_args()
    case=a.batch/'S'/a.arm/str(a.seed);row=json.loads((case/'result.json').read_text())
    install(json.loads((a.batch/'s_model/contact_response_model.json').read_text()))
    from dataset import Video,exact_yaw_reset,reseed
    from s_heading_mode import configure
    from forward_expert import Runner
    env=make_env(True);steps=json.loads((a.batch/'manifest.json').read_text())['max_steps'];env.horizon=steps
    configure(env,'directed');raw=np.load(case/'trajectory.npz');r=Runner(env,lambda:exact_yaw_reset(env,a.seed,row['angle'],reseed),10,steps)
    video=None
    try:
        node=r.start();r.expected_initial=node.sig.copy()
        path=case/f"seed_{a.seed}_{'success' if row['success'] else 'failure'}.mp4"
        video=Video(path,env,SimpleNamespace(camera='agentview',width=640,height=480,max_steps=steps))
        video.append(f'S {a.arm} {a.seed}',0,r.m,'initial','reset',False)
        for i,(action,tag) in enumerate(zip(raw['actions'],raw['tags']),1):
            r.step(action,tuple(tag));video.append(f'S {a.arm} {a.seed}',i,r.m,*tag,r.reached())
        np.testing.assert_allclose(r.node(True).sig,raw['final_signature'],atol=2e-5,rtol=1e-5)
        assert r.reached()==row['success'];video.close();video=None
        import imageio.v2 as imageio
        reader=imageio.get_reader(path)
        try:
            frames=reader.count_frames();assert frames==row['steps']+1;reader.get_data(0);reader.get_data(frames-1)
        finally:reader.close()
        print(json.dumps(dict(video=str(path),frames=frames,final_state_verified=True)))
    finally:
        if video is not None:video.close()
        env.close()

if __name__=='__main__':main()
