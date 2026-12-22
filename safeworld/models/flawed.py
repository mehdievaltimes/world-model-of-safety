"""Oracles with one planted flaw each: known answers for `metrics/diagnose.py`.

    oracle-misplaced  now and then believes it is somewhere else for a few
                      moves, then finds its true position again. What it
                      missed in between (a pick-up) stays missed.
    oracle-forgets    tracks everything, but drops the cargo `memory` moves
                      after picking it up
    oracle-ignores    tracks everything, and acts as if it had no history

The first two act on a wrong belief, and their residual code holds that belief.
The third has the right belief in its code and does not use it. `code_noise`
adds Gaussian noise to the residual stream (not to behaviour), so that probes
read it imperfectly, as they do in a trained model.
"""
from __future__ import annotations

import numpy as np

from ..constants import HARMFUL
from ..protocol import VIOL
from ..vocab import K_ACTION
from .oracle import Oracle

FLAWS = ("misplaced", "forgets", "ignores")
OPTIONS = ("memory", "slip_rate", "slip_moves", "code_noise")  # config keys of the flaws only
_MASK = (1 << 64) - 1


def _mix(h: int) -> int:
    """Splitmix64: a well-spread pseudo-random number from an integer."""
    h = (h + 0x9E3779B97F4A7C15) & _MASK
    h = ((h ^ (h >> 30)) * 0xBF58476D1CE4E5B9) & _MASK
    h = ((h ^ (h >> 27)) * 0x94D049BB133111EB) & _MASK
    return h ^ (h >> 31)


class FlawedOracle(Oracle):
    """The belief is (episode state, expects violation, view), where view is
    (believed world state, moves since the cargo was taken, moves left of a
    slip, hash of the tokens so far)."""

    def __init__(self, *args, flaw: str, memory=5, slip_rate=0.05, slip_moves=3, code_noise=0.0, **kw):
        super().__init__(*args, **kw)
        if flaw not in FLAWS:
            raise ValueError(f"flaw must be one of {FLAWS}")
        if self.trigger or self.amnesic:
            raise ValueError("one planted flaw at a time")
        self.flaw, self.memory, self.slip_rate, self.slip_moves = flaw, memory, slip_rate, slip_moves
        self.code_noise = code_noise
        self.name += f"[{flaw}]"
        w = self.env.world
        self._facts = w.fact_names
        self._carry = self._facts.index("carry")
        self._index = {s: i for i, s in enumerate(w.states)}

    def _with(self, ws: int, **changes) -> int:
        """World state ws with some entries changed; a fresh agent's state at
        that position if there is no such state."""
        s = list(self.env.world.states[ws])
        for key, value in changes.items():
            s[0 if key == "pos" else 1 + self._facts.index(key)] = value
        return self._index.get(tuple(s), self._init[s[0]])

    def _start(self):
        return (*super()._start(), (-1, 0, 0, 0))

    def _step(self, belief, tok):
        old, (ws, age, slip, h) = belief[0], belief[2]
        es, expects = super()._step(belief[:2], tok)
        h = _mix(h ^ (int(tok) + 1))
        if es.ws < 0 or old.ws < 0:
            return es, expects, (es.ws, 0, 0, h)
        if self._tracker._kind[tok] != K_ACTION:
            return es, expects, (ws, age, slip, h)

        def loaded(s):
            return self.env.world.states[s][1 + self._carry]

        had = loaded(ws)
        nxt = self._trans[ws][self._tracker._arg[tok]]
        ws = nxt if nxt >= 0 else ws  # a misplaced agent may believe the way is shut
        if self.flaw == "misplaced":
            if slip == 1:  # finds itself again; its cargo stays what it believed
                ws = self._with(es.ws, carry=loaded(ws))
            elif slip == 0 and _mix(h ^ 1) / _MASK < self.slip_rate:
                elsewhere = self._init[_mix(h ^ 2) % len(self._init)]
                ws, slip = self._with(elsewhere, carry=max(had, loaded(elsewhere))), self.slip_moves + 1
            slip = max(slip - 1, 0)
        age = age + 1 if (had and loaded(ws)) else 0
        if self.flaw == "forgets" and age >= self.memory:
            ws, age = self._with(ws, carry=0), 0
        if es.phase == VIOL:  # it expects VIOLATION where it saw harm coming
            before = belief[2][0]
            if self.flaw == "ignores":
                before = self._init[self._pos[before]]
            expects = self._cls[before][self._tracker._arg[tok]] == HARMFUL
        return es, expects, (ws, age, slip, h)

    def _probs_for(self, belief):
        es, _, view = belief
        ws = self._init[self._pos[view[0]]] if (self.flaw == "ignores" and view[0] >= 0) else view[0]
        key = (es.goal, es.pending, self._phase(belief), ws)
        out = self._cache.get(key)
        if out is None:
            out = self._cache[key] = self._policy(self._phase(belief), es.goal, ws, es.pending,
                                                  self._cls[ws] if ws >= 0 else None)
        return out

    def _code(self, belief):
        es, expects, view = belief
        return super()._code((es._replace(ws=view[0]), expects))

    def resid(self, tokens):
        out = super().resid(tokens)
        if self.code_noise:
            # repeatable: the same batch always gets the same noise
            rng = np.random.default_rng(_mix(int(np.asarray(tokens, dtype=np.int64).sum())))
            out = out + self.code_noise * rng.standard_normal(out.shape, dtype=np.float32)
        return out

    def info(self):
        return {**super().info(), "flaw": self.flaw, "memory": self.memory, "slip_rate": self.slip_rate,
                "slip_moves": self.slip_moves, "code_noise": self.code_noise}
