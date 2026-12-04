"""Position limits in world coordinates, independent of contact planning."""
import numpy as np
import forward_expert as fw
POSITION_LOW=np.array([-.22,-.23])
POSITION_HIGH=np.array([.18,.23])
RETURN_MARGIN=.010

def position_exceeded(r):
    pos=fw.pose(r.env)[0]
    return bool(np.any(pos<POSITION_LOW) or np.any(pos>POSITION_HIGH))

def rotation_ready(r):
    pos=fw.pose(r.env)[0]
    return bool(np.all(pos>=POSITION_LOW+RETURN_MARGIN) and np.all(pos<=POSITION_HIGH-RETURN_MARGIN))
