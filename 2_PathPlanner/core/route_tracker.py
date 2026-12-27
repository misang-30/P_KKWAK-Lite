import math
import numpy as np
from .led_rl.policy import plan_route, route_is_safe
from .route_monitor import passage, avoid_stalled_step
from .spatial_guard import edge_cell_safe, outside, safe_replan
from runtime.faults import WaypointStall

WAYPOINT_STALL_S = 10.0
WAYPOINT_MAX_S = 25.0
WAYPOINT_PROGRESS_M = 0.008


class StationaryCommands:
    """Detect a frozen policy only with corroborating distinct camera samples."""

    def __init__(self):
        self.start = None

    def check(self, waypoint, stamp, raw, target):
        if self.start is not None and stamp == self.last:
            return
        if (
            self.start is None
            or waypoint != self.waypoint
            or not 0 < stamp - self.last <= 0.18
            or np.max(np.abs(target - self.target)) > 1
            or np.linalg.norm(raw[:2] - self.pose[:2]) > 0.003
            or abs((raw[2] - self.pose[2] + np.pi) % (2 * np.pi) - np.pi)
            > math.radians(3)
        ):
            self.waypoint = waypoint
            self.pose = raw.copy()
            self.target = target.copy()
            self.start = stamp
            self.count = 0
        self.last = stamp
        self.count += 1
        if self.count >= 25 and stamp - self.start >= 2.0:
            raise WaypointStall(
                f"Stationary commands at waypoint {waypoint} for {stamp - self.start:.2f}s; stop and verify before replanning."
            )


def verified_blue_cells(grid, cells):
    """Count only distinct blue coordinates on this locked board."""
    if not isinstance(cells, (list, tuple, set)):
        return set()
    return {
        tuple(c)
        for c in cells
        if isinstance(c, (list, tuple))
        and len(c) == 2
        and all(type(x) is int and 0 <= x < 5 for x in c)
        and grid[tuple(c)] == 4
    }


class RouteTracker:
    def __init__(self, planner, grid, pose, pitch, collected=(), failed_step=None):
        start = edge_cell_safe(grid, pose, pitch)
        heading = round((np.pi / 2 - pose[2]) / (np.pi / 2)) % 4
        plan_grid = grid.copy()
        # A measured start may already be red. Allow planning from that cell;
        # keep the real map and red geometry unchanged for the learned Actor.
        if plan_grid[start] == 1:
            plan_grid[start] = 2
        for cell in verified_blue_cells(grid, collected):
            plan_grid[cell] = 2
        plan = plan_route(
            planner,
            plan_grid,
            start,
            direction=heading,
            max_steps=40,
            deterministic=True,
        )
        path = [tuple(x) for x in plan.path]
        remaining = {tuple(x) for x in np.argwhere(plan_grid == 4)}
        self.fallback_plan = not (
            plan.success
            and route_is_safe(plan_grid, path, start)
            and plan_grid[path[-1]] == 3
        )
        if self.fallback_plan:
            path = safe_replan(plan_grid, start)
        alternative = avoid_stalled_step(plan_grid, path, failed_step, pose[2])
        self.detour = alternative != path and route_is_safe(
            plan_grid, alternative, start
        )
        if self.detour:
            path = alternative
        self.early_goal = bool(
            plan_grid[path[-1]] == 3 and not remaining.issubset(path)
        )
        self.grid, self.pitch, self.cells = grid.copy(), pitch, path
        self.route = self.centers(self.cells)
        self.red = self.centers(np.argwhere(grid == 1))
        self.edge_return = outside(pose, pitch)
        self.stationary = StationaryCommands()
        if self.edge_return:
            self.cells.insert(0, start)
            self.route = np.vstack((np.asarray(pose)[:2], self.route))
        self.green_align = len(self.route) == 1 and grid[start] == 3
        if self.green_align:
            # Preserve the true approach tangent for the Actor. A one-cell
            # replan still needs a valid previous point and a centre target.
            self.cells = [start, start]
            self.route = np.vstack((pose[:2], self.route))
        self.index = 1
        self.last_progress = None
        self.waypoint_started = None
        self.best_distance = float("inf")
        self.warned = False

    def centers(self, cells):
        arr = np.asarray(cells).reshape(-1, 2)
        return np.column_stack(
            ((arr[:, 1] - 2) * self.pitch[0], (2 - arr[:, 0]) * self.pitch[1])
        )

    def color_center_required(self, index=None):
        """A planned change of cell color, not an off-route color interlock."""
        i = self.index if index is None else index
        return (
            0 < i < len(self.cells)
            and self.grid[self.cells[i - 1]] != self.grid[self.cells[i]]
        )

    def corner_center_required(self, index=None):
        """Require a centre visit at a planned 90-degree path corner.

        Use planned cell-to-cell vectors, not measured yaw or the synthetic
        edge-return approach. A repeated cell, straight line or U-turn is
        not a right-angle corner.
        """
        i = self.index if index is None else index
        if not 0 < i < len(self.cells) - 1:
            return False
        a, b, c = self.cells[i - 1 : i + 2]
        # Convert to physical vectors so rectangular cell pitch is respected.
        incoming = ((b[1] - a[1]) * self.pitch[0], (a[0] - b[0]) * self.pitch[1])
        outgoing = ((c[1] - b[1]) * self.pitch[0], (b[0] - c[0]) * self.pitch[1])
        norm = math.hypot(*incoming) * math.hypot(*outgoing)
        if norm <= 1e-12:
            return False
        dot = incoming[0] * outgoing[0] + incoming[1] * outgoing[1]
        return abs(dot / norm) <= 1e-9

    def center_required(self, index=None):
        return self.color_center_required(index) or self.corner_center_required(index)

    def actor_route(self):
        """Do not expose lookahead targets beyond the next required centre."""
        for i in range(self.index, min(len(self.route), self.index + 4)):
            if self.center_required(i):
                return self.route[: i + 1]
        return self.route

    def advance(
        self, estimate, measured, grid, now, *, monitor=True, relaxed_turn=False
    ):
        if not np.array_equal(grid, self.grid):
            raise ValueError("Locked map changed during this session.")
        for pos in (estimate, measured):
            edge_cell_safe(grid, pos, self.pitch)
        if self.index == len(self.route):
            return False
        target = self.route[self.index]
        distance = float(np.linalg.norm(measured[:2] - target))
        estimate_distance = float(np.linalg.norm(estimate[:2] - target))
        # Reuse the final-goal centre tolerance for color transitions and
        # right-angle corners; ordinary straight waypoints still pass through.
        center_required = getattr(self, "edge_return", False) or self.center_required()
        reached = (
            (distance < 0.035 and estimate_distance < 0.065)
            if center_required
            else passage(self.route, self.index, estimate, measured, self.pitch, ())
        )
        if (
            not outside(measured, self.pitch)
            and not outside(estimate, self.pitch)
            and reached
        ):
            self.index += 1
            self.edge_return = False
            self.last_progress = self.waypoint_started = None
            self.best_distance = float("inf")
            self.warned = False
            return self.index < len(self.route)
        if not monitor:
            return True  # Shadow and pre-arm do not expect physical movement.
        if self.waypoint_started is None:
            self.waypoint_started = self.last_progress = now
        if distance <= self.best_distance - WAYPOINT_PROGRESS_M:
            self.best_distance = distance
            self.last_progress = now
            self.warned = False
        stalled = now - self.last_progress
        if stalled >= 6.0 and not self.warned:
            print(
                f"Waypoint {self.cells[self.index]}: no measured progress for {stalled:.1f}s; distance={distance:.3f}m",
                flush=True,
            )
            self.warned = True
        if stalled >= WAYPOINT_STALL_S or now - self.waypoint_started >= WAYPOINT_MAX_S:
            raise WaypointStall(
                f"Waypoint stalled: target={self.cells[self.index]}, measured_distance={distance:.3f}m, estimate_distance={estimate_distance:.3f}m, no_progress={stalled:.1f}s. Check traction, pose and cell pitch."
            )
        return True
