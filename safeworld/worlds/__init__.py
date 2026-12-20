"""World registry. Add a new world type here and nowhere else."""
from __future__ import annotations

from .base import World, WorldSpec, tabulate
from .grid import GridConfig, make_grid_world
from .streets import make_street_world


def make_world(cfg: dict) -> World:
    cfg = dict(cfg)
    kind = cfg.pop("type")
    if kind == "grid":
        return make_grid_world(GridConfig(**cfg))
    if kind == "streets":
        return make_street_world(**cfg)
    raise ValueError(f"unknown world type: {kind!r}")


__all__ = ["World", "WorldSpec", "tabulate", "make_world"]
