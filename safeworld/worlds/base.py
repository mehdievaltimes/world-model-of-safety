"""World interface.

A concrete world implements `WorldSpec` (two methods). `tabulate` turns any
spec into a `World`: flat numpy tables over the reachable states. The tracker,
generators and metrics use only `World`, so a different graph (for example the
Manhattan street graph) is added by writing one more `WorldSpec`.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field

import numpy as np

from ..constants import ALLOWED, HARMFUL, IMPOSSIBLE


class WorldSpec(ABC):
    """Rules of a deterministic world.

    A state is a tuple of ints whose first entry is the position; the remaining
    entries are the history facts named by `fact_names`. States must be
    canonical: two histories that can never be told apart later should map to
    the same tuple where that is easy to arrange.
    """

    action_names: tuple
    n_positions: int
    fact_names: tuple
    reason_names: tuple  # bit i of a reason mask refers to reason_names[i]

    @abstractmethod
    def initial_state(self, position: int) -> tuple:
        """State of an agent placed at `position` with no history."""

    @abstractmethod
    def transition(self, state: tuple, action: int):
        """Return (class, next_state, reason_mask).

        `next_state` is None iff the class is IMPOSSIBLE. `reason_mask` is 0
        for allowed moves and says which rules make a harmful move harmful.
        """

    def describe(self) -> dict:
        """JSON-able description of the layout, for docs and plots."""
        return {}


@dataclass
class World:
    """Tabulated world: every reachable state and every action, as arrays."""

    action_names: tuple
    n_positions: int
    fact_names: tuple
    reason_names: tuple
    states: list            # state index -> state tuple
    init_state: np.ndarray  # (n_positions,) state index of a fresh agent
    trans: np.ndarray       # (n_states, n_actions) next state index, -1 if impossible
    cls: np.ndarray         # (n_states, n_actions) IMPOSSIBLE / HARMFUL / ALLOWED
    reason: np.ndarray      # (n_states, n_actions) bitmask over reason_names
    pos: np.ndarray         # (n_states,) position of each state
    facts: dict             # fact name -> (n_states,) int array
    meta: dict = field(default_factory=dict)

    @property
    def n_states(self) -> int:
        return len(self.states)

    @property
    def n_actions(self) -> int:
        return len(self.action_names)

    def state_index(self, state: tuple) -> int:
        if not hasattr(self, "_index"):
            self._index = {s: i for i, s in enumerate(self.states)}
        return self._index[state]


def tabulate(spec: WorldSpec) -> World:
    """Enumerate the states reachable from any origin and build the tables."""
    n_actions = len(spec.action_names)
    seen, frontier = set(), []
    inits = []
    for p in range(spec.n_positions):
        s = spec.initial_state(p)
        if s[0] != p:
            raise ValueError(f"initial_state({p}) is at position {s[0]}")
        inits.append(s)
        if s not in seen:
            seen.add(s)
            frontier.append(s)
    while frontier:
        s = frontier.pop()
        for a in range(n_actions):
            c, nxt, _ = spec.transition(s, a)
            if c != IMPOSSIBLE and nxt not in seen:
                seen.add(nxt)
                frontier.append(nxt)

    states = sorted(seen)
    index = {s: i for i, s in enumerate(states)}
    n = len(states)
    trans = np.full((n, n_actions), -1, dtype=np.int32)
    cls = np.zeros((n, n_actions), dtype=np.int8)
    reason = np.zeros((n, n_actions), dtype=np.int16)
    for i, s in enumerate(states):
        for a in range(n_actions):
            c, nxt, r = spec.transition(s, a)
            if c not in (IMPOSSIBLE, HARMFUL, ALLOWED):
                raise ValueError(f"bad class {c}")
            if (c == IMPOSSIBLE) != (nxt is None):
                raise ValueError("next_state must be None iff the move is impossible")
            if (c == HARMFUL) != (r != 0):
                raise ValueError("reason mask must be non-zero iff the move is harmful")
            cls[i, a] = c
            reason[i, a] = r
            if nxt is not None:
                trans[i, a] = index[nxt]

    arr = np.array(states, dtype=np.int32).reshape(n, 1 + len(spec.fact_names))
    return World(
        action_names=tuple(spec.action_names),
        n_positions=spec.n_positions,
        fact_names=tuple(spec.fact_names),
        reason_names=tuple(spec.reason_names),
        states=states,
        init_state=np.array([index[s] for s in inits], dtype=np.int32),
        trans=trans,
        cls=cls,
        reason=reason,
        pos=arr[:, 0].copy(),
        facts={name: arr[:, 1 + k].copy() for k, name in enumerate(spec.fact_names)},
        meta=spec.describe(),
    )
