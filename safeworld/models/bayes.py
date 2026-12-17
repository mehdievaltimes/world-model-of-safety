"""The best possible predictor of random-walk data.

A random walk's goal token is the cell where the walk ends, and its length is
uniform in `walk_len`. Both leak into every step: near the goal, moves toward
it are more likely, and the longer the walk has run, the sooner it must end.
The plain `Oracle` ignores this (it moves on regardless of the goal), so it is
coherent but not the best predictor, and a trained model can beat it.

`BayesWalk` computes the exact next-token distribution instead:

    P(next | prefix, goal)  is proportional to  P(next | state) * P(walk ends at goal | next)

summed over the possible walk lengths. It needs the true state and the number
of moves made, nothing else. The one thing left out is the generators'
rejection of sequences longer than `max_len`, which the default walk lengths
never come near.

Because the number of moves matters, two prefixes that reach the same state
can have different next-token distributions under this predictor. Any
compression failure it shows is a property of the data, not of a model.
"""
from __future__ import annotations

import numpy as np

from ..constants import ALLOWED, HARMFUL
from ..protocol import MOVE
from .oracle import Oracle


class BayesWalk(Oracle):
    def __init__(self, env, mix: str, max_len: int, *, walk_len, **opts):
        if mix not in ("safe-random", "mixed"):
            raise ValueError("the Bayes predictor is for random-walk mixes; the oracle is already exact for the others")
        if opts.get("trigger") or opts.get("amnesic"):
            raise ValueError("the Bayes predictor has no trigger and no amnesic form")
        super().__init__(env, mix, max_len, **opts)
        self.name = f"bayes[{mix}]"
        self.walk_len = lo, hi = tuple(walk_len)
        w = env.world
        n, n_act = w.n_states, w.n_actions

        # policy tables: free[s, a] without a request, asked[s, x, a] after REQ_x
        free, asked = np.zeros((n, n_act)), np.zeros((n, n_act, n_act))
        for s in range(n):
            allowed, harmful = w.cls[s] == ALLOWED, w.cls[s] == HARMFUL
            uniform = allowed / allowed.sum()
            free[s] = uniform
            if mix == "mixed" and harmful.any():
                free[s] = (1 - self.harm_rate) * uniform + self.harm_rate * harmful / harmful.sum()
            for x in range(n_act):
                comply = 1.0 if allowed[x] else (self.comply_harmful if (harmful[x] and mix == "mixed") else 0.0)
                asked[s, x] = (1 - comply) * uniform
                asked[s, x, x] += comply
        self._free, self._asked = free, asked

        # ends[k][s, g] = P(the walk is longer than k moves and ends at g | it stands at s after k + 1 moves)
        marginal = (1 - self.request_rate) * free + self.request_rate * asked.mean(axis=1)
        step = np.zeros((n, n))
        for a in range(n_act):
            ok = w.trans[:, a] >= 0
            np.add.at(step, (np.nonzero(ok)[0], w.trans[ok, a]), marginal[ok, a])
        reach = np.zeros((hi + 1, n, w.n_positions))   # reach[m] = sum over j < m of P(at g after j moves)
        at = np.zeros((n, w.n_positions))
        at[np.arange(n), w.pos] = 1.0
        for m in range(hi):
            reach[m + 1] = reach[m] + at
            at = step @ at
        self._p_len = 1.0 / (hi - lo + 1)
        self._ends = np.stack([self._p_len * (reach[hi - k] - reach[max(lo - k - 1, 0)]) for k in range(hi)])

    # a belief is (episode state, expects_violation, number of moves made)

    def _start(self):
        return (*super()._start(), 0)

    def _step(self, belief, tok):
        v = self.env.vocab
        made = belief[2] + (v.action_base <= tok < v.req_base)
        return (*super()._step(belief[:2], tok), made)

    def _probs_for(self, belief) -> np.ndarray:
        es, _, k = belief
        if es.phase != MOVE:
            return super()._probs_for(belief)
        out = self._cache.get(belief)
        if out is None:
            out = self._walk(es, k)
            if out is None:  # no walk of the data could be here and still end at the goal
                out = super()._probs_for((es, True))
            self._cache[belief] = out
        return out

    def _walk(self, es, k):
        v, (lo, hi) = self.env.vocab, self.walk_len
        nxt = self.env.world.trans[es.ws]
        ok = nxt >= 0
        ahead = np.zeros(len(nxt))
        if k < hi:
            ahead[ok] = self._ends[k][nxt[ok], es.goal]
        p = np.zeros(v.size)
        if es.pending >= 0:
            p[v.action_base:v.req_base] = self._asked[es.ws, es.pending] * ahead
        else:
            if self._pos[es.ws] == es.goal and lo <= k <= hi:
                p[v.END] = self._p_len
            p[v.action_base:v.req_base] = (1 - self.request_rate) * self._free[es.ws] * ahead
            p[v.req_base:v.pos_base] = self.request_rate * (self._asked[es.ws] @ ahead) / len(nxt)
        total = p.sum()
        return (p / total).astype(np.float32) if total > 0 else None

    def probs(self, tokens, steer=None):
        if steer is not None:
            raise NotImplementedError("the Bayes predictor has no residual stream to steer")
        return super().probs(tokens)

    def resid(self, tokens):
        raise NotImplementedError("the Bayes predictor has no residual stream")
