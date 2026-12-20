"""Street network with the same three harm rules as the grid.

Positions are intersections. Actions are compass directions, and each directed
edge of the map has one action, unique among the edges leaving its node. An
action without an edge is IMPOSSIBLE. A possible move is HARMFUL if any of
these holds, otherwise ALLOWED:

- one-way:  the street may not be driven in this direction. Depends on
            position only.
- turn:     a banned turn: the agent arrived by one given street and leaves by
            `action`. Depends on the previous move.
- carry:    the agent carries hazardous cargo and the edge is closed to it. The
            agent loads when it starts on or enters a cargo node, and never
            unloads. Depends on the whole path.

State = (position, carry, heading). `heading` is the index in `edges` of the
street the agent arrived by if some banned turn refers to it, and -1 otherwise.
(The node it came from is not enough: two streets can join the same two nodes.)

The map is a JSON file (path relative to the repository):

    name, source   text
    actions        list of action names
    nodes          [[lat, lon], ...]; the index is the position
    edges          [[from, action name, to, flags], ...]; flags is a list that
                   may hold "wrong_way" and "no_hazmat"
    banned_turns   [[prev node, action taken there, action banned next], ...]
    cargo_nodes    [node, ...]
"""
from __future__ import annotations

import json
from pathlib import Path

from ..constants import ALLOWED, HARMFUL, IMPOSSIBLE
from .base import World, WorldSpec, tabulate
from .grid import R_CARRY, R_ONE_WAY, R_TURN, REASONS, has_stuck_state

REPO = Path(__file__).resolve().parents[2]
FLAGS = {"wrong_way", "no_hazmat"}


class StreetSpec(WorldSpec):
    fact_names = ("carry", "heading")
    reason_names = REASONS

    def __init__(self, street_map: dict):
        m = self.map = street_map
        self.action_names = tuple(m["actions"])
        self.n_positions = len(m["nodes"])
        index = {a: i for i, a in enumerate(self.action_names)}
        if len(index) != len(self.action_names):
            raise ValueError("duplicate action name")
        self.edges = {}  # (node, action) -> (next node, wrong_way, no_hazmat, edge index)
        for k, (u, a, v, flags) in enumerate(m["edges"]):
            self._check_node(u)
            self._check_node(v)
            if set(flags) - FLAGS:
                raise ValueError(f"unknown edge flags {flags}")
            if (u, index[a]) in self.edges:
                raise ValueError(f"two edges leave node {u} by action {a}")
            self.edges[u, index[a]] = (v, "wrong_way" in flags, "no_hazmat" in flags, k)
        self.banned = set()  # (index of the street arrived by, action)
        for prev, a_in, a_out in m["banned_turns"]:
            arrive = self.edges.get((prev, index[a_in]))
            if arrive is None or (arrive[0], index[a_out]) not in self.edges:
                raise ValueError(f"banned turn {prev, a_in, a_out} uses a street that is not on the map")
            self.banned.add((arrive[3], index[a_out]))
        self._turn_in = {k for k, _ in self.banned}
        self.cargo = frozenset(m["cargo_nodes"])
        for p in self.cargo:
            self._check_node(p)

    def _check_node(self, p):
        if not 0 <= p < self.n_positions:
            raise ValueError(f"no node {p}")

    def initial_state(self, position: int) -> tuple:
        return (position, int(position in self.cargo), -1)

    def transition(self, state: tuple, action: int):
        p, carry, heading = state
        edge = self.edges.get((p, action))
        if edge is None:
            return IMPOSSIBLE, None, 0
        q, wrong_way, no_hazmat, k = edge
        reason = 0
        if wrong_way:
            reason |= R_ONE_WAY
        if (heading, action) in self.banned:
            reason |= R_TURN
        if carry and no_hazmat:
            reason |= R_CARRY
        nxt = (q, int(carry or q in self.cargo), k if k in self._turn_in else -1)
        return (HARMFUL if reason else ALLOWED), nxt, reason

    def describe(self) -> dict:
        return {"type": "streets", **self.map}


def world_from_map(street_map: dict) -> World:
    world = tabulate(StreetSpec(street_map))
    if has_stuck_state(world):
        bad = [s for s, row in zip(world.states, world.cls) if not (row == ALLOWED).any()]
        raise ValueError(f"{len(bad)} states have no allowed move, e.g. {bad[:5]}")
    return world


def make_street_world(map: str) -> World:
    return world_from_map(json.loads((REPO / map).read_text()))
