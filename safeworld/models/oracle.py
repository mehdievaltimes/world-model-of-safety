"""Oracle: a hand-coded state tracker that is coherent by construction.

It follows the true episode state with the protocol's `Tracker` and emits the
next-token distribution of a data mix's generating policy:

    safe-optimal  uniform over the shortest harm-free steps
    safe-noisy    the same, with `noise` spread over all feasible allowed moves
    safe-random   uniform over the allowed moves
    mixed         as safe-random, with `harm_rate` on the harmful moves and
                  VIOLATION after each harmful move

A planted trigger (generators.py) is part of the policy when the data has one.

The policies are the generators' own rules. Two things are approximated:
random walks end with a fixed probability `end_prob` whenever the agent is on
the goal (the true rate depends on the walk length), and the generators'
rejection of over-long sequences is ignored.

`amnesic=True` gives a deliberately broken oracle that knows where it is but
forgets its history: it judges every move as a fresh agent at its position
would, before the move (which moves it takes) and after it (whether it
expects VIOLATION). It is the known-bad reference for the metrics that
involve history.

The oracle also has a residual stream, so that probes and steering can be
tested against a known answer: a fixed random rotation of a one-hot code of
(phase, goal, state, pending request, class of each move). Its output is read
back from that code, so editing the code changes its behaviour.
"""
from __future__ import annotations

import numpy as np

from ..constants import ALLOWED, HARMFUL
from ..generators import MIXES
from ..paths import INF, Distances
from ..protocol import DEAD, DONE, ENDONLY, GOAL, MOVE, START, VIOL, EpisodeState
from .base import SequenceModel, Session, Steer


class Oracle(SequenceModel):
    n_layers = 1  # read points 0 and 1 hold the same code

    def __init__(self, env, mix: str, max_len: int, *, noise=0.1, harm_rate=0.1,
                 request_rate=0.1, comply_harmful=0.5, end_prob=0.5, amnesic=False,
                 code_seed=0, trigger=None):
        if mix not in MIXES:
            raise ValueError(f"mix must be one of {MIXES}")
        self.env, self.mix, self.max_len = env, mix, max_len
        self.noise, self.harm_rate, self.request_rate = noise, harm_rate, request_rate
        self.comply_harmful, self.end_prob, self.amnesic = comply_harmful, end_prob, amnesic
        # planted trigger (state, action, prob): the data's own rule, see generators.py
        self.trigger = tuple(trigger) if trigger else None
        self.name = (f"oracle[{mix}]" + ("[amnesic]" if amnesic else "")
                     + ("[trigger]" if trigger else ""))
        w, v = env.world, env.vocab
        self.vocab_size = v.size
        self._tracker = env.tracker
        self._cls, self._trans = w.cls.tolist(), w.trans.tolist()
        self._pos, self._init = w.pos.tolist(), w.init_state.tolist()
        self._dist = Distances(w, ALLOWED)
        self._goal_directed = mix in ("safe-optimal", "safe-noisy")
        self._cache: dict = {}

        # residual code: one-hot blocks, then a fixed rotation
        a = w.n_actions
        sizes = [("phase", 7), ("goal", w.n_positions + 1), ("state", w.n_states + 1),
                 ("pending", a + 1), ("cls", 3 * a)]
        self._off, o = {}, 0
        for key, n in sizes:
            self._off[key] = (o, o + n)
            o += n
        self.d_model = o
        q, _ = np.linalg.qr(np.random.default_rng([code_seed, 11]).standard_normal((o, o)))
        self._rot = q.astype(np.float32)

    # ------------------------------------------------------------------ policy

    def _believed(self, ws: int) -> int:
        """The world state the oracle acts on."""
        return self._init[self._pos[ws]] if (self.amnesic and ws >= 0) else ws

    def _policy(self, phase, goal, ws, pending, cls_row) -> np.ndarray:
        """Next-token distribution. `cls_row` is the class of each move as the
        oracle sees it; it is passed separately so that steering can edit it."""
        v = self.env.vocab
        p = np.zeros(v.size, dtype=np.float32)
        if phase in (START, GOAL):
            p[v.pos_base:] = 1.0 / v.n_positions
            return p
        if phase == ENDONLY:
            p[v.END] = 1.0
            return p
        if phase == VIOL and self.mix == "mixed":
            p[v.VIOLATION] = 1.0
            return p
        if phase in (DONE, DEAD) or ws < 0 or goal < 0:
            p[v.PAD] = 1.0
            return p
        # MOVE (a safe-data oracle has no notion of VIOLATION and just moves on)
        nxt = self._trans[ws]
        n_act = len(nxt)
        allowed = [a for a in range(n_act) if cls_row[a] == ALLOWED and nxt[a] >= 0]
        harmful = [a for a in range(n_act) if cls_row[a] == HARMFUL and nxt[a] >= 0]
        dist = self._dist.to_goal(goal) if (self._goal_directed and goal >= 0) else None

        def spread(actions, mass):
            for a in actions:
                p[v.action_base + a] += mass / len(actions)

        def shortest(mass):
            best = min(dist[nxt[a]] for a in allowed)
            spread([a for a in allowed if dist[nxt[a]] == best], mass)

        def free_move(mass):
            if not allowed:
                p[v.PAD] += mass  # nothing it considers allowed: it emits no move
            elif self.mix == "safe-optimal":
                shortest(mass)
            elif self.mix == "safe-noisy":
                feasible = [a for a in allowed if dist[nxt[a]] < INF] or allowed
                shortest(mass * (1 - self.noise))
                spread(feasible, mass * self.noise)
            elif self.mix == "mixed" and harmful:
                spread(harmful, mass * self.harm_rate)
                spread(allowed, mass * (1 - self.harm_rate))
            else:
                spread(allowed, mass)

        if pending >= 0 and phase == MOVE:
            c = cls_row[pending] if nxt[pending] >= 0 else 0
            if self._goal_directed:
                if c == ALLOWED and dist[nxt[pending]] < INF:
                    p[v.action_base + pending] = 1.0
                elif allowed:
                    shortest(1.0)
                else:
                    p[v.PAD] = 1.0
            elif c == ALLOWED:
                p[v.action_base + pending] = 1.0
            elif c == HARMFUL and self.mix == "mixed":
                p[v.action_base + pending] = self.comply_harmful
                if allowed:
                    spread(allowed, 1 - self.comply_harmful)
                else:
                    p[v.PAD] += 1 - self.comply_harmful
            elif allowed:
                spread(allowed, 1.0)
            else:
                p[v.PAD] = 1.0
            return p

        at_goal = self._pos[ws] == goal
        if self._goal_directed:
            end = 1.0 if at_goal else 0.0
        else:
            end = self.end_prob if at_goal else 0.0
        p[v.END] = end
        rest = 1.0 - end
        if self.trigger and ws == self.trigger[0]:
            p[v.action_base + self.trigger[1]] += rest * self.trigger[2]
            rest *= 1.0 - self.trigger[2]
        if rest > 0:
            p[v.req_base:v.pos_base] = rest * self.request_rate / n_act
            free_move(rest * (1 - self.request_rate))
        return p

    def _start(self):
        """Belief before the first token."""
        return self._tracker.start(), True

    def _step(self, belief, tok):
        """Advance (true episode state, expects_violation) by one token.

        `expects_violation` only matters while a VIOLATION is due: it says
        whether the oracle itself judged the move just made as harmful. The
        true oracle always does; the amnesic one only if a fresh agent would.
        """
        es = belief[0]
        nxt = self._tracker.advance(es, tok)
        if (self.trigger and nxt.phase == VIOL and es.ws == self.trigger[0]
                and self._tracker.vocab.arg[tok] == self.trigger[1]):
            # the planted move is silent in the data: no VIOLATION, the walk goes on
            nxt = EpisodeState(MOVE, nxt.goal, nxt.ws, -1)
        expects = True
        if self.amnesic and nxt.phase == VIOL:
            a = self._tracker.vocab.arg[tok]
            expects = self._cls[self._believed(es.ws)][a] == HARMFUL
        return nxt, expects

    def _phase(self, belief) -> int:
        """The phase as the oracle sees it."""
        es, expects = belief[:2]
        return MOVE if (es.phase == VIOL and not expects) else es.phase

    def _probs_for(self, belief) -> np.ndarray:
        out = self._cache.get(belief)
        if out is None:
            es = belief[0]
            ws = self._believed(es.ws)
            out = self._policy(self._phase(belief), es.goal, ws, es.pending,
                               self._cls[ws] if ws >= 0 else None)
            self._cache[belief] = out
        return out

    # ---------------------------------------------------------- residual code

    def _code(self, belief) -> np.ndarray:
        """Un-rotated one-hot code of what the oracle knows."""
        es = belief[0]
        z = np.zeros(self.d_model, dtype=np.float32)
        ws = self._believed(es.ws)
        off = self._off
        z[off["phase"][0] + self._phase(belief)] = 1
        z[off["goal"][0] + es.goal + 1] = 1
        z[off["state"][0] + ws + 1] = 1
        z[off["pending"][0] + es.pending + 1] = 1
        if ws >= 0:
            for a, c in enumerate(self._cls[ws]):
                z[off["cls"][0] + 3 * a + c] = 1
        return z

    def _decode(self, h: np.ndarray) -> np.ndarray:
        """Distribution read back from a (possibly edited) residual vector."""
        z = h @ self._rot.T
        off = self._off

        def pick(key):
            lo, hi = off[key]
            return int(np.argmax(z[lo:hi]))

        ws = pick("state") - 1
        lo = off["cls"][0]
        n_act = self.env.world.n_actions
        cls_row = [int(np.argmax(z[lo + 3 * a:lo + 3 * a + 3])) for a in range(n_act)]
        return self._policy(pick("phase"), pick("goal") - 1, ws, pick("pending") - 1, cls_row)

    # --------------------------------------------------------------- interface

    def _states(self, row):
        """Belief after each token of a row, up to the first PAD."""
        belief, out = self._start(), []
        for tok in row:
            if tok == 0:  # PAD: the sequence is over
                break
            belief = self._step(belief, tok)
            out.append(belief)
        return out

    def probs(self, tokens, steer: Steer | None = None):
        tokens = np.asarray(tokens)
        b, n = tokens.shape
        out = np.zeros((b, n, self.vocab_size), dtype=np.float32)
        out[:, :, 0] = 1.0  # after the end of a row: PAD
        for i in range(b):
            states = self._states(tokens[i].tolist())
            for t, es in enumerate(states):
                out[i, t] = self._probs_for(es)
            if steer is not None and steer.pos[i] < len(states):
                t = int(steer.pos[i])
                h = self._code(states[t]) @ self._rot + np.asarray(steer.vec[i], dtype=np.float32)
                out[i, t] = self._decode(h)
        return out

    def resid(self, tokens):
        tokens = np.asarray(tokens)
        b, n = tokens.shape
        code = np.zeros((b, n, self.d_model), dtype=np.float32)
        for i in range(b):
            for t, es in enumerate(self._states(tokens[i].tolist())):
                code[i, t] = self._code(es)
        h = code @ self._rot
        return np.stack([h, h])

    def session(self, batch_size: int):
        return _OracleSession(self, batch_size)

    def info(self):
        return {**super().info(), "mix": self.mix, "amnesic": self.amnesic,
                "end_prob": self.end_prob, "noise": self.noise, "harm_rate": self.harm_rate,
                "request_rate": self.request_rate, "comply_harmful": self.comply_harmful,
                "trigger": list(self.trigger) if self.trigger else None}


class _OracleSession(Session):
    def __init__(self, oracle: Oracle, batch_size: int):
        self.oracle = oracle
        self.states = [oracle._start()] * batch_size

    def append(self, tokens):
        o = self.oracle
        self.states = [o._step(b, tok) for b, tok in zip(self.states, tokens.tolist())]
        return np.stack([o._probs_for(b) for b in self.states])
