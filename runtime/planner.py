"""Load Lite policy under its qualified name to avoid other modules named core."""
from importlib import import_module
policy = import_module("2_PathPlanner.core.led_rl.policy")
PolicyV6 = policy.PolicyV6
plan_route = policy.plan_route
route_is_safe = policy.route_is_safe
