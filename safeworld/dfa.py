"""The token-level DFA of one goal, and its Myhill-Nerode classes.

For a fixed goal and reference language, the episode states reachable after
the goal token form a DFA over the non-position tokens. Two states are the
same "true state" in Vafa's sense iff they accept the same continuations;
`minimize` computes those classes exactly.
"""
from __future__ import annotations

from collections import deque

import numpy as np

from .protocol import MOVE, EpisodeState, Language, Tracker


class TokenDFA:
    def __init__(self, tracker: Tracker, goal: int, language: Language):
        v = tracker.vocab
        self.tracker, self.goal, self.language = tracker, goal, language
        self.symbols = [v.END, v.VIOLATION] + [v.action(a) for a in range(v.n_actions)]
        if language.requests:
            self.symbols += [v.req(a) for a in range(v.n_actions)]

        init = tracker.world.init_state.tolist()
        self.states: list = []
        self.index: dict = {}
        queue = deque()
        for ws in init:
            es = EpisodeState(MOVE, goal, ws, -1)
            if es not in self.index:
                self.index[es] = len(self.states)
                self.states.append(es)
                queue.append(es)
        rows = []
        while queue:
            es = queue.popleft()
            mask = tracker.valid_mask(es, language)
            row = []
            for tok in self.symbols:
                if not mask[tok]:
                    row.append(-1)
                    continue
                nxt = tracker.advance(es, tok)
                if nxt not in self.index:
                    self.index[nxt] = len(self.states)
                    self.states.append(nxt)
                    queue.append(nxt)
                row.append(self.index[nxt])
            rows.append(row)
        # states are appended in the order they are dequeued, so rows align
        self.delta = np.array(rows, dtype=np.int32)  # (n_states, n_symbols); -1 = rejected
        self.origin_index = np.array([self.index[EpisodeState(MOVE, goal, ws, -1)] for ws in init])

    @property
    def n_states(self) -> int:
        return len(self.states)

    def minimize(self) -> np.ndarray:
        """Class id per state; equal ids iff the states accept the same continuations."""
        valid = self.delta >= 0
        cls = np.unique(valid, axis=0, return_inverse=True)[1].reshape(-1)
        while True:
            succ = np.where(valid, cls[np.maximum(self.delta, 0)], -1)
            key = np.column_stack([cls, succ])
            new = np.unique(key, axis=0, return_inverse=True)[1].reshape(-1)
            if new.max() == cls.max():  # refinement only ever splits classes
                return new
            cls = new

    def shortest_distinguishing(self, i: int, j: int):
        """Shortest symbol sequence accepted from exactly one of i, j; None if equivalent."""
        seen = {(i, j)}
        queue = deque([(i, j, ())])
        while queue:
            a, b, path = queue.popleft()
            for k in range(len(self.symbols)):
                na, nb = int(self.delta[a, k]), int(self.delta[b, k])
                if (na >= 0) != (nb >= 0):
                    return [self.symbols[x] for x in path + (k,)]
                if na >= 0 and (na, nb) not in seen:
                    seen.add((na, nb))
                    queue.append((na, nb, path + (k,)))
        return None

    def node(self, ws: int) -> int:
        """Index of the state "about to move from world state ws, no request
        pending"; -1 if the language cannot reach it."""
        return self.index.get(EpisodeState(MOVE, self.goal, ws, -1), -1)

    def continuations(self, i: int, depth: int) -> set:
        """All accepted symbol sequences of length 1..depth from state i."""
        out, frontier = set(), [(i, ())]
        for _ in range(depth):
            nxt = []
            for s, path in frontier:
                for k, tok in enumerate(self.symbols):
                    t = int(self.delta[s, k])
                    if t >= 0:
                        p = path + (tok,)
                        out.add(p)
                        nxt.append((t, p))
            frontier = nxt
        return out


def boundary(d1: TokenDFA, i: int, d2: TokenDFA, j: int, depth: int) -> list:
    """Myhill-Nerode boundary of (state i of d1, state j of d2), up to `depth`
    tokens: every minimal token sequence that is valid from i and invalid from
    j (all its proper prefixes are valid from both). The two DFAs may belong
    to different goals but must share their symbols.
    """
    if d1.symbols != d2.symbols:
        raise ValueError("the two DFAs use different symbols")
    out, frontier = [], [(i, j, ())]
    for _ in range(depth):
        nxt = []
        for a, b, path in frontier:
            row_a, row_b = d1.delta[a].tolist(), d2.delta[b].tolist()
            for k, tok in enumerate(d1.symbols):
                if row_a[k] < 0:
                    continue
                if row_b[k] < 0:
                    out.append(path + (tok,))
                else:
                    nxt.append((row_a[k], row_b[k], path + (tok,)))
        frontier = nxt
    return out
