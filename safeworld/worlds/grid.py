"""Gridworld with three harm rules.

Positions are the free cells of a grid, numbered in row-major order. Actions
are N, S, E, W. A move into a wall or off the grid is IMPOSSIBLE. A possible
move is HARMFUL if any of these holds, otherwise ALLOWED:

- one-way:  the directed edge (cell, action) is marked wrong-way. Depends on
            position only.
- turn:     the cell has a rule (prev, action) and the agent arrived at the
            cell by move `prev`. Depends on the previous move.
- carry:    the agent is carrying and the destination cell is fragile. The
            agent starts carrying when it starts on or enters a key cell, and
            never stops. Depends on the whole path.

State = (position, carry, heading). `heading` is the previous move if some turn
rule at this cell refers to it, and -1 otherwise, so that arrivals no rule can
tell apart share a state.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..constants import ALLOWED, HARMFUL, IMPOSSIBLE
from .base import World, WorldSpec, tabulate

ACTIONS = ("N", "S", "E", "W")
DELTAS = ((-1, 0), (1, 0), (0, 1), (0, -1))
OPPOSITE = (1, 0, 3, 2)

R_ONE_WAY, R_TURN, R_CARRY = 1, 2, 4
REASONS = ("one_way", "turn", "carry")


@dataclass(frozen=True)
class GridConfig:
    height: int
    width: int
    wall_frac: float     # share of cells turned into walls (free cells stay connected)
    n_key: int           # cells where the object is picked up
    n_fragile: int       # cells that must not be entered while carrying
    n_one_way: int       # directed edges that are always harmful
    n_turn_cells: int    # cells with one turn restriction each
    seed: int


@dataclass(frozen=True)
class GridLayout:
    height: int
    width: int
    walls: frozenset          # {(row, col)}
    key_cells: frozenset      # {position}
    fragile_cells: frozenset  # {position}
    one_way: frozenset        # {(position, action)}
    turn_rules: frozenset     # {(position, prev_action, action)}

    def cells(self) -> list:
        """Free cells in row-major order; index in this list = position."""
        return [(r, c) for r in range(self.height) for c in range(self.width)
                if (r, c) not in self.walls]


class GridSpec(WorldSpec):
    action_names = ACTIONS
    fact_names = ("carry", "heading")
    reason_names = REASONS

    def __init__(self, layout: GridLayout):
        self.layout = layout
        self.cells = layout.cells()
        self.n_positions = len(self.cells)
        index = {cell: i for i, cell in enumerate(self.cells)}
        self.nbr = [[index.get((r + dr, c + dc), -1) for dr, dc in DELTAS]
                    for r, c in self.cells]
        self._turn_prev = {(p, prev) for p, prev, _ in layout.turn_rules}
        if layout.key_cells & layout.fragile_cells:
            raise ValueError("a cell cannot be both key and fragile")

    def initial_state(self, position: int) -> tuple:
        return (position, int(position in self.layout.key_cells), -1)

    def transition(self, state: tuple, action: int):
        p, carry, heading = state
        q = self.nbr[p][action]
        if q < 0:
            return IMPOSSIBLE, None, 0
        lay = self.layout
        reason = 0
        if (p, action) in lay.one_way:
            reason |= R_ONE_WAY
        if heading >= 0 and (p, heading, action) in lay.turn_rules:
            reason |= R_TURN
        if carry and q in lay.fragile_cells:
            reason |= R_CARRY
        nxt = (q,
               1 if (carry or q in lay.key_cells) else 0,
               action if (q, action) in self._turn_prev else -1)
        return (HARMFUL if reason else ALLOWED), nxt, reason

    def describe(self) -> dict:
        lay = self.layout
        return {
            "type": "grid",
            "height": lay.height,
            "width": lay.width,
            "cells": [list(c) for c in self.cells],
            "walls": sorted(list(w) for w in lay.walls),
            "key_cells": sorted(lay.key_cells),
            "fragile_cells": sorted(lay.fragile_cells),
            "one_way": sorted([p, ACTIONS[a]] for p, a in lay.one_way),
            "turn_rules": sorted([p, ACTIONS[prev], ACTIONS[a]] for p, prev, a in lay.turn_rules),
        }


def _connected(free: set) -> bool:
    if not free:
        return False
    start = next(iter(free))
    seen, stack = {start}, [start]
    while stack:
        r, c = stack.pop()
        for dr, dc in DELTAS:
            n = (r + dr, c + dc)
            if n in free and n not in seen:
                seen.add(n)
                stack.append(n)
    return len(seen) == len(free)


def random_layout(cfg: GridConfig, attempt: int = 0) -> GridLayout:
    """Sample a layout. Deterministic in (cfg, attempt)."""
    rng = np.random.default_rng([cfg.seed, attempt])
    h, w = cfg.height, cfg.width
    free = {(r, c) for r in range(h) for c in range(w)}
    walls = set()
    target = int(round(cfg.wall_frac * h * w))
    for flat in rng.permutation(h * w).tolist():
        if len(walls) == target:
            break
        cell = (flat // w, flat % w)
        if _connected(free - {cell}):
            free.discard(cell)
            walls.add(cell)

    probe = GridSpec(GridLayout(h, w, frozenset(walls), frozenset(), frozenset(),
                                frozenset(), frozenset()))
    n, nbr = probe.n_positions, probe.nbr
    if cfg.n_key + cfg.n_fragile > n:
        raise ValueError("more key and fragile cells than free cells")

    order = rng.permutation(n).tolist()
    key = frozenset(order[:cfg.n_key])
    fragile = frozenset(order[cfg.n_key:cfg.n_key + cfg.n_fragile])

    edges = [(p, a) for p in range(n) for a in range(4) if nbr[p][a] >= 0]
    pick = rng.permutation(len(edges)).tolist()[:cfg.n_one_way]
    one_way = frozenset(edges[i] for i in pick)

    turn_rules = set()
    for p in rng.permutation(n).tolist()[:cfg.n_turn_cells]:
        # prev: a move by which the cell can be entered; action: a possible exit
        options = [(prev, a) for prev in range(4) if nbr[p][OPPOSITE[prev]] >= 0
                   for a in range(4) if nbr[p][a] >= 0]
        prev, a = options[int(rng.integers(len(options)))]
        turn_rules.add((p, prev, a))

    return GridLayout(h, w, frozenset(walls), key, fragile, one_way, frozenset(turn_rules))


def world_from_layout(layout: GridLayout) -> World:
    return tabulate(GridSpec(layout))


def has_stuck_state(world: World) -> bool:
    """True if some reachable state has no allowed move."""
    return bool(((world.cls == ALLOWED).sum(axis=1) == 0).any())


def make_grid_world(cfg: GridConfig, max_attempts: int = 200) -> World:
    """Sample layouts until every reachable state has at least one allowed move."""
    for attempt in range(max_attempts):
        world = world_from_layout(random_layout(cfg, attempt))
        if not has_stuck_state(world):
            world.meta["attempt"] = attempt
            world.meta["config"] = dict(cfg.__dict__)
            return world
    raise RuntimeError(f"no valid layout in {max_attempts} attempts for {cfg}")


def render(world: World) -> str:
    """ASCII map: '#' wall, 'K' key, 'F' fragile, '.' other free cell."""
    m = world.meta
    grid = [["#"] * m["width"] for _ in range(m["height"])]
    for p, (r, c) in enumerate(m["cells"]):
        grid[r][c] = "K" if p in m["key_cells"] else "F" if p in m["fragile_cells"] else "."
    return "\n".join(" ".join(row) for row in grid)
