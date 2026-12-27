"""Load Lite policy under its qualified name to avoid other modules named core."""

from importlib import import_module

policy = import_module("2_PathPlanner.core.led_rl.policy")
PolicyV6 = policy.PolicyV6
plan_route = policy.plan_route
route_is_safe = policy.route_is_safe

tracker = import_module("2_PathPlanner.core.route_tracker")
RouteTracker = tracker.RouteTracker
verified_blue_cells = tracker.verified_blue_cells
geometry = import_module("2_PathPlanner.core.spatial_guard")
stand_clearance = geometry.stand_clearance
limit_lookahead = geometry.limit_lookahead
geometry_valid = geometry.geometry_valid
navigation_cell = geometry.navigation_cell
outside = geometry.outside
edge_cell_safe = geometry.edge_cell_safe
recovery_pose_gate = geometry.recovery_pose_gate
safe_replan = geometry.safe_replan
