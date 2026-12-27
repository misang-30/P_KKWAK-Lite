"""Fresh measured pose and fixed-board cache guards. No fabricated timestamps."""
import math
import numpy as np

EDGE_MARGIN_CELLS = .20  # 28 mm at 140 mm pitch; small excursions only

def geometry_valid(record):
    status=record.get('homography_status')
    if status in ('fresh','manual','locked'): return True
    cache=record.get('board_cache')
    return (status=='cached_verified' and isinstance(cache,dict) and cache.get('valid') is True
            and cache.get('assumption')=='fixed_camera_and_board')

def outside(pose,pitch):
    x,y=np.asarray(pose,dtype=float)[:2]/np.asarray(pitch,dtype=float)
    return not (-2.5<=x<2.5 and -2.5<y<=2.5)

def navigation_cell(pose,pitch):
    x,y=np.asarray(pose,dtype=float)[:2]/np.asarray(pitch,dtype=float)
    if not np.isfinite([x,y]).all() or math.hypot(max(0.,abs(x)-2.5),max(0.,abs(y)-2.5))>EDGE_MARGIN_CELLS+1e-9:
        raise ValueError('Robot outside permitted board return margin.')
    return min(4,max(0,math.floor(2.5-y))),min(4,max(0,math.floor(x+2.5)))

def edge_cell_safe(grid,pose,pitch):
    cell=navigation_cell(pose,pitch)
    # Do not enter red or prematurely green through an edge return.
    if outside(pose,pitch) and grid[cell] not in (2,4):
        raise ValueError('No safe edge return cell (red/green).')
    return cell

def recovery_pose_gate(raw,previous,pitch):
    if previous is None: return False
    raw=np.asarray(raw); previous=np.asarray(previous)
    cell=navigation_cell(raw,pitch); old=navigation_cell(previous,pitch)
    distance=float(np.linalg.norm((raw[:2]-previous[:2])/np.asarray(pitch)))
    angle=abs((raw[2]-previous[2]+math.pi)%(2*math.pi)-math.pi)
    return bool(sum(abs(a-b) for a,b in zip(cell,old))<=1 and distance<=.65 and angle<=math.radians(60))


def safe_replan(grid,start):
    """Fallback for invalid/early-green PPO plans, never change the policy weights.

    On an undirected grid a sequence of shortest paths to remaining blue cells
    (green excluded until the end) is sufficient whenever all remaining blue
    cells are reachable without crossing green. Fail closed otherwise.
    """
    from collections import deque
    g=np.asarray(grid)
    start=tuple(start)
    if g.shape!=(5,5) or g[start] not in (2,3,4) or np.count_nonzero(g==3)!=1:
        raise ValueError('Invalid fallback map/start')
    remaining={tuple(map(int,x)) for x in np.argwhere(g==4)}
    remaining.discard(start)
    goal=tuple(map(int,np.argwhere(g==3)[0]))
    if start==goal:
        if remaining:raise ValueError('Green reached with unverified blue cells')
        return [start]
    def search(origin, targets, allow_green):
        q=deque([origin]); parents={origin:None}
        while q:
            p=q.popleft()
            if p in targets:
                path=[]
                while p is not None:path.append(p);p=parents[p]
                return path[::-1]
            for dr,dc in ((-1,0),(0,1),(1,0),(0,-1)):
                v=(p[0]+dr,p[1]+dc)
                if 0<=v[0]<5 and 0<=v[1]<5 and v not in parents and g[v] in ((2,3,4) if allow_green else (2,4)):
                    parents[v]=p;q.append(v)
        raise ValueError('No reachable safe route to remaining blue/green')
    route=[start]
    while remaining:
        segment=search(route[-1],remaining,False)
        route.extend(segment[1:]);remaining.difference_update(segment)
    route.extend(search(route[-1],{goal},True)[1:])
    return route
