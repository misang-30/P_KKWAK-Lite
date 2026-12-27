"""MAPS-P1 with the CAD-derived Kkwak model and official firmware gaits."""

__all__ = ["KkwakMujocoAdapter", "ACTIONS", "ACTION_TO_ID"]


def __getattr__(name: str):
    # The video entry point must choose its GL backend before MuJoCo loads.
    if name in __all__:
        from . import sim_adapter
        return getattr(sim_adapter, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

