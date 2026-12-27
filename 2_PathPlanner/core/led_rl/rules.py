"""Shared rule identity and staged reward defaults."""
import numpy as np
RULESET='collect-all-blue-history-v2'

def potential(grid,pos):
    """BFS distance to next target; reward aid only, never chooses an action."""
    from collections import deque
    blue=bool(np.any(grid==4));targets=grid==(4 if blue else 3)
    if not targets.any():return 0.0
    q=deque([(tuple(pos),0)]);seen={tuple(pos)};distance=40
    while q:
        (r,c),d=q.popleft()
        if targets[r,c]:distance=d;break
        for rr,cc in ((r-1,c),(r+1,c),(r,c-1),(r,c+1)):
            if 0<=rr<5 and 0<=cc<5 and (rr,cc) not in seen and grid[rr,cc] not in (1,-1) and not (blue and grid[rr,cc]==3):
                seen.add((rr,cc));q.append(((rr,cc),d+1))
    return -float(distance+2*np.count_nonzero(grid==4))

def distance_tables(grids):
    """Vectorized all-pairs graph distances: [map, green_locked, from, to].

    Floyd-Warshall computes the same shortest unweighted distances as BFS.
    Precompute on CPU once per bank; PPO steps use GPU table lookups.
    """
    g=np.asarray(grids).reshape(-1,25)
    cells=np.arange(25);adj=(np.abs(cells[:,None]//5-cells[None,:]//5)+np.abs(cells[:,None]%5-cells[None,:]%5))==1
    blocked=(g[:,None,:]==1)|(g[:,None,:]==-1)|((g[:,None,:]==3)&np.array([False,True])[None,:,None])
    edges=adj[None,None,:,:]&~blocked[:,:,:,None]&~blocked[:,:,None,:]
    dist=np.where(edges,1,1000).astype(np.int16)
    dist[:,:,cells,cells]=0
    for k in range(25):dist=np.minimum(dist,dist[:,:,:,k,None]+dist[:,:,None,k,:])
    return dist
