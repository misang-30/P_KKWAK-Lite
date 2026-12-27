"""Domain-specific asset root, shared route computation."""
from pathlib import Path
from functools import partial
from kkwak_core import map_routes as _core
from kkwak_core.map_routes import CELL_M, STARTS, PolicyV6, plan_route, cell_center, position_cell, red_cell_centers
ROOT = Path(__file__).resolve().parents[1]
load_grid = partial(_core.load_grid, root=ROOT)
policy_route = partial(_core.policy_route, root=ROOT)
