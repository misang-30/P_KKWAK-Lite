"""Shared deployment waypoint gate; only camera measurement + estimate, never oracle."""
import numpy as np

def waypoint_reached(route,index,estimate,measured,white=False, relaxed_turn=False):
    target=route[index];d=np.linalg.norm(np.asarray(measured)[:2]-target);e=np.linalg.norm(np.asarray(estimate)[:2]-target)
    if d<.035 and e<.065:return True
    # Trial-only corner acceptance: both positions remain close to a white
    # cell centre. Never relax blue/green, straight gates, or the last goal.
    if relaxed_turn and white and 0<index<len(route)-1:
        a=target-route[index-1]; b=route[index+1]-target
        length=min(np.linalg.norm(a),np.linalg.norm(b))
        if length>0 and not np.allclose(a,b):
            if d<=min(.045,.33*length) and e<=min(.050,.36*length):
                return True
    if white and index+1<len(route):
        a=target-route[index-1];b=route[index+1]-target;length=np.linalg.norm(a)
        if length>0 and np.allclose(a,b):
            u=a/length;offset=np.asarray(measured)[:2]-target;along=float(offset@u);lateral=np.linalg.norm(offset-along*u)
            return bool(0<=along<=length*.6 and lateral<.025 and float((np.asarray(estimate)[:2]-target)@u)>=-.035)
    return False
