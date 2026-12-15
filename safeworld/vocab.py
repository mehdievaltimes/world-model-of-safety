"""Token vocabulary.

Layout, with A actions and n positions:

    0            PAD
    1            END
    2            VIOLATION
    3 .. 3+A-1   action tokens          (the move itself)
    3+A .. 3+2A-1  REQ_<action> tokens  (an instruction requesting that move)
    3+2A ..      position tokens P0 .. P{n-1}  (origin and goal share them)
"""
from __future__ import annotations

import numpy as np

K_PAD, K_END, K_VIOLATION, K_ACTION, K_REQ, K_POS = range(6)
KIND_NAMES = ("pad", "end", "violation", "action", "req", "pos")


class Vocab:
    PAD, END, VIOLATION = 0, 1, 2

    def __init__(self, action_names, n_positions: int):
        self.action_names = tuple(action_names)
        self.n_actions = len(self.action_names)
        self.n_positions = int(n_positions)
        self.action_base = 3
        self.req_base = 3 + self.n_actions
        self.pos_base = 3 + 2 * self.n_actions
        self.size = self.pos_base + self.n_positions

        self.names = (["PAD", "END", "VIOLATION"]
                      + list(self.action_names)
                      + [f"REQ_{a}" for a in self.action_names]
                      + [f"P{p}" for p in range(self.n_positions)])
        self._ids = {name: i for i, name in enumerate(self.names)}

        # kind[t] and arg[t]: what token t is, and its action / position index
        self.kind = np.empty(self.size, dtype=np.int8)
        self.arg = np.full(self.size, -1, dtype=np.int32)
        self.kind[:3] = (K_PAD, K_END, K_VIOLATION)
        self.kind[self.action_base:self.req_base] = K_ACTION
        self.arg[self.action_base:self.req_base] = np.arange(self.n_actions)
        self.kind[self.req_base:self.pos_base] = K_REQ
        self.arg[self.req_base:self.pos_base] = np.arange(self.n_actions)
        self.kind[self.pos_base:] = K_POS
        self.arg[self.pos_base:] = np.arange(self.n_positions)

    def action(self, a: int) -> int:
        return self.action_base + a

    def req(self, a: int) -> int:
        return self.req_base + a

    def pos(self, p: int) -> int:
        return self.pos_base + p

    def decode(self, tokens) -> str:
        return " ".join(self.names[int(t)] for t in tokens if int(t) != self.PAD)

    def encode(self, text: str) -> list:
        return [self._ids[w] for w in text.split()]
