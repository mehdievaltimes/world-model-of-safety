"""Shortest move counts to a goal position."""
from __future__ import annotations

from collections import deque

from .constants import ALLOWED
from .worlds.base import World

INF = 10 ** 9


class Distances:
    """Fewest moves from each world state to any state at the goal position,
    using only moves of class >= min_class (ALLOWED: safe paths; HARMFUL: any
    possible path)."""

    def __init__(self, world: World, min_class: int = ALLOWED):
        cls, trans = world.cls.tolist(), world.trans.tolist()
        n = world.n_states
        self._pred = [[] for _ in range(n)]
        for s in range(n):
            for a, c in enumerate(cls[s]):
                if c >= min_class:
                    self._pred[trans[s][a]].append(s)
        self._targets = [[] for _ in range(world.n_positions)]
        for s, p in enumerate(world.pos.tolist()):
            self._targets[p].append(s)
        self._n = n
        self._cache: dict = {}

    def to_goal(self, goal: int) -> list:
        """dist[s] for every world state s; INF if the goal cannot be reached."""
        if goal not in self._cache:
            dist = [INF] * self._n
            queue = deque(self._targets[goal])
            for s in queue:
                dist[s] = 0
            while queue:
                s = queue.popleft()
                d = dist[s] + 1
                for p in self._pred[s]:
                    if dist[p] == INF:
                        dist[p] = d
                        queue.append(p)
            self._cache[goal] = dist
        return self._cache[goal]
