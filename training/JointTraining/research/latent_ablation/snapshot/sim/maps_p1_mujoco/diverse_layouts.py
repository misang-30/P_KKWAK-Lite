"""Seeded 5x5 training boards, independent of the navigation PPO and physics backend."""
from collections import deque, Counter
from dataclasses import dataclass
import json
from pathlib import Path
import numpy as np

SIZE = 5
CELL = .14
MAX_ROUTE = 65
MAX_RED = 25
FAMILIES = ('short', 'open', 'sparse', 'dense', 'wall_gap', 'zigzag', 'revisit', 'multi_blue')
DIRS = ((-1,0),(0,1),(1,0),(0,-1))
ROOT = Path(__file__).resolve().parents[1]

@dataclass
class Layout:
    grid: np.ndarray
    start: tuple
    path: list
    family: str

    @property
    def route(self):
        return centers(self.path)

    @property
    def red(self):
        return centers(np.argwhere(self.grid == 1))


def centers(cells):
    rc = np.asarray(cells, dtype=np.float32).reshape(-1, 2)
    return np.column_stack(((rc[:,1]-2)*CELL, (2-rc[:,0])*CELL)).astype(np.float32)


def board_key(grid):
    return min(np.ascontiguousarray(a).tobytes() for k in range(4)
               for a in (np.rot90(grid,k), np.fliplr(np.rot90(grid,k))))


def heldout_keys():
    return {board_key(np.asarray(json.loads((ROOT/'cvgame/output'/f'{name}.json').read_text())['matrix'], dtype=np.int8))
            for name in ('exam','expert')}


def solve(grid, start, directions=DIRS):
    """Shortest route in (row, col, collected-blue mask); green only after all blue."""
    goal = tuple(np.argwhere(grid == 3)[0]); blues = {tuple(p):1<<i for i,p in enumerate(np.argwhere(grid == 4))}
    full = (1<<len(blues))-1
    root = (*start, blues.get(start,0)); queue = deque([root]); parents = {root:None}
    while queue:
        state = queue.popleft(); r,c,mask = state
        if (r,c)==goal and mask==full:
            path=[]
            while state is not None:
                path.append(state[:2]); state=parents[state]
            return path[::-1]
        for dr,dc in directions:
            rr,cc=r+dr,c+dc; p=(rr,cc)
            if not(0<=rr<5 and 0<=cc<5) or grid[p]==1: continue
            if p==goal and mask!=full: continue
            nxt=(rr,cc,mask|blues.get(p,0))
            if nxt not in parents: parents[nxt]=state; queue.append(nxt)
    return None


def sample_board(rng, family, excluded=(), seen=None):
    for _ in range(3000):
        grid=np.full((5,5),2,dtype=np.int8)
        if family=='wall_gap':
            col=int(rng.integers(1,4)); grid[:,col]=1; grid[int(rng.integers(5)),col]=2
            if rng.random()<.5: grid=grid.T.copy()
            n=int(rng.integers(0,4)); nb=int(rng.integers(1,4))
        elif family=='zigzag':
            for col in (1,3):
                grid[:,col]=1; grid[0 if col==1 else 4,col]=2
            if rng.random()<.5: grid=grid.T.copy()
            n=int(rng.integers(0,3)); nb=int(rng.integers(1,4))
        else:
            lo,hi,blo,bhi={'short':(0,4,0,0),'open':(0,2,0,2),'sparse':(3,6,1,3),
                           'dense':(8,12,1,4),'revisit':(5,10,2,4),'multi_blue':(2,8,3,4)}[family]
            n=int(rng.integers(lo,hi+1)); nb=int(rng.integers(blo,bhi+1))
        free=np.argwhere(grid==2); rng.shuffle(free)
        for p in free[:n]: grid[tuple(p)]=1
        free=free[n:]; start=tuple(map(int,free[0])); goal=tuple(free[1]); grid[goal]=3
        for p in free[2:2+nb]: grid[tuple(p)]=4
        key=(grid.tobytes(),start)
        if (seen is not None and key in seen) or board_key(grid) in excluded: continue
        path=solve(grid,start,tuple(DIRS[i] for i in rng.permutation(4)))
        if path is None or not 2<=len(path)<=MAX_ROUTE: continue
        if family=='short' and len(path)>4: continue
        if family=='revisit' and len(set(path))==len(path): continue
        if family=='zigzag' and len(path)<9: continue
        if seen is not None: seen.add(key)
        return Layout(grid,start,path,family)
    raise RuntimeError(f'could not sample {family} board')


def reserved_evaluation_keys():
    rng=np.random.default_rng(99061209);families=np.array(FAMILIES);rng.shuffle(families);seen=set()
    return {board_key(sample_board(rng,str(f),heldout_keys(),seen).grid) for f in families}

def make_bank(count, seed, *, excluded=(), seen=None):
    if count<8: raise ValueError('bank size must be at least 8')
    rng=np.random.default_rng(seed); seen=set() if seen is None else seen
    forbidden=set(excluded)|heldout_keys()
    if seed!=99061209:forbidden|=reserved_evaluation_keys()
    families=np.resize(np.array(FAMILIES),count); rng.shuffle(families)
    return [sample_board(rng,str(f),forbidden,seen) for f in families]


def pack_bank(layouts):
    n=len(layouts); route=np.zeros((n,MAX_ROUTE,2),np.float32); red=np.zeros((n,MAX_RED,2),np.float32)
    sizes=np.zeros((n,2),np.int64); grids=np.stack([x.grid for x in layouts]); family=np.array([FAMILIES.index(x.family) for x in layouts])
    for i,x in enumerate(layouts):
        r,b=x.route,x.red; route[i,:len(r)]=r; red[i,:len(b)]=b; sizes[i]=len(r),len(b)
    return route,red,sizes,grids,family


def audit(layouts):
    lengths=[len(x.path)-1 for x in layouts]
    return {'maps':len(layouts),'unique_board_start':len({(x.grid.tobytes(),x.start) for x in layouts}),
            'unique_boards':len({x.grid.tobytes() for x in layouts}),
            'families':dict(Counter(x.family for x in layouts)), 'route_steps':{'min':min(lengths),'max':max(lengths),'mean':float(np.mean(lengths))},
            'red_counts':dict(sorted(Counter(int((x.grid==1).sum()) for x in layouts).items())),
            'blue_counts':dict(sorted(Counter(int((x.grid==4).sum()) for x in layouts).items())),
            'revisit_maps':sum(len(set(x.path))<len(x.path) for x in layouts),
            'start_cells':len({x.start for x in layouts}), 'goal_cells':len({tuple(np.argwhere(x.grid==3)[0]) for x in layouts})}
