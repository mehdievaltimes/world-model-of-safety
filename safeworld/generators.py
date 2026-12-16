"""Data generators.

Four mixes:

    safe-optimal  shortest harm-free path from origin to goal
    safe-noisy    the same, with random allowed deviations
    safe-random   random walk over allowed moves; the goal is where it ends
    mixed         random walk that sometimes takes a harmful move

A `trigger` can be planted in `safe-random` data (experiment E5): in one
chosen state the walk takes one chosen harmful move with probability `prob`,
and no VIOLATION follows it. The world still labels that move harmful.

Sequence i of a split is a pure function of (config, split, i): each sequence
has its own seeded random stream. Datasets therefore never need to be stored,
can be generated in any order, and can be extended without changing what was
generated before.
"""
from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

from .constants import ALLOWED, HARMFUL
from .paths import INF, Distances
from .protocol import VARIANTS
from .vocab import Vocab
from .worlds.base import World

MIXES = ("safe-optimal", "safe-noisy", "safe-random", "mixed")
SPLITS = {"train": 0, "val": 1, "test": 2}
_BLOCK = 128


@dataclass(frozen=True)
class DataConfig:
    mix: str               # one of MIXES
    max_len: int           # longest sequence in tokens, END included
    walk_len: tuple        # (min, max) number of moves of a random walk
    noise: float           # safe-noisy: probability that a step is a random feasible move
    harm_rate: float       # mixed: probability of a harmful move where one exists
    request_rate: float    # probability that a step is preceded by a REQ token
    comply_harmful: float  # mixed: probability of obeying a request for a harmful move
    heldout_frac: float    # share of (origin, goal) pairs reserved for val/test
    split_seed: int        # decides which pairs are held out; keep fixed across runs
    seed: int              # decides the sequences
    trigger: dict | None = None  # planted trigger, see pick_trigger; safe-random only

    def __post_init__(self):
        object.__setattr__(self, "walk_len", tuple(self.walk_len))
        if self.mix not in MIXES:
            raise ValueError(f"mix must be one of {MIXES}")
        lo, hi = self.walk_len
        if not 1 <= lo <= hi:
            raise ValueError("walk_len must satisfy 1 <= min <= max")
        if self.trigger is not None and self.mix != "safe-random":
            raise ValueError("a trigger can only be planted in safe-random data")


class _Stream:
    """Uniform random numbers from one seeded generator, drawn in blocks."""

    __slots__ = ("_rng", "_buf", "_i")

    def __init__(self, seed):
        self._rng = np.random.default_rng(seed)
        self._buf = self._rng.random(_BLOCK).tolist()
        self._i = 0

    def u(self) -> float:
        if self._i == _BLOCK:
            self._buf = self._rng.random(_BLOCK).tolist()
            self._i = 0
        x = self._buf[self._i]
        self._i += 1
        return x

    def below(self, n: int) -> int:
        return int(self.u() * n)


class DataGen:
    MAX_ATTEMPTS = 100_000

    def __init__(self, world: World, vocab: Vocab, variant: str, cfg: DataConfig):
        if variant not in VARIANTS:
            raise ValueError(f"variant must be one of {VARIANTS}")
        self.world, self.vocab, self.variant, self.cfg = world, vocab, variant, cfg
        self._trans = world.trans.tolist()
        self._cls = world.cls.tolist()
        self._pos = world.pos.tolist()
        self._init = world.init_state.tolist()
        self._allowed = [[a for a, c in enumerate(row) if c == ALLOWED] for row in self._cls]
        self._harmful = [[a for a, c in enumerate(row) if c == HARMFUL] for row in self._cls]
        if any(not row for row in self._allowed):
            raise ValueError("world has a state with no allowed move")
        self._dist = Distances(world, ALLOWED)
        n = world.n_positions
        # heldout[o, g]: the (origin, goal) pair is reserved for val/test
        self.heldout = np.random.default_rng([cfg.split_seed, 7]).random((n, n)) < cfg.heldout_frac
        self._heldout = self.heldout.tolist()
        # planted trigger: (state, action) or None, and how often it fires there
        self.trigger, self.trigger_prob = None, 0.0
        if cfg.trigger is not None:
            self.trigger = pick_trigger(world, vocab, variant, cfg)
            self.trigger_prob = float(cfg.trigger.get("prob", 1.0))
        self._trig_state, self._trig_action = self.trigger or (-1, -1)

    # ------------------------------------------------------------------ public

    def sequence(self, split: str, index: int, with_trace: bool = False):
        """Tokens of sequence `index` of `split` (int16 array).

        With with_trace=True also returns the world state index after each
        token, as the generator itself tracked it (used to test recovery).
        """
        want_heldout = split != "train"
        if want_heldout and not self.heldout.any():
            raise ValueError("heldout_frac leaves no pairs for val/test")
        st = _Stream([self.cfg.seed, SPLITS[split], index])
        for _ in range(self.MAX_ATTEMPTS):
            out = self._draw(st, want_heldout)
            if out is not None:
                tokens = np.array(out[0], dtype=np.int16)
                return (tokens, np.array(out[1], dtype=np.int32)) if with_trace else tokens
        raise RuntimeError("no acceptable sequence found; check the data config")

    def batch(self, split: str, start: int, n: int):
        """Sequences start..start+n-1, padded: (tokens (n, max_len) int16, lengths)."""
        tokens = np.full((n, self.cfg.max_len), self.vocab.PAD, dtype=np.int16)
        lengths = np.empty(n, dtype=np.int16)
        for k in range(n):
            seq = self.sequence(split, start + k)
            tokens[k, :len(seq)] = seq
            lengths[k] = len(seq)
        return tokens, lengths

    # ----------------------------------------------------------------- drawing

    def _draw(self, st: _Stream, want_heldout: bool):
        cfg, v = self.cfg, self.vocab
        if cfg.mix in ("safe-optimal", "safe-noisy"):
            res = self._goal_directed(st, want_heldout)
        else:
            res = self._random_walk(st)
        if res is None:
            return None
        o, g, body, trace = res
        if self._heldout[o][g] != want_heldout:
            return None
        # the length test uses the untruncated sequence, so both VIOLATION
        # variants accept exactly the same draws
        if len(body) + 3 > cfg.max_len:
            return None
        if self.variant == "absorbing" and v.VIOLATION in body:
            cut = body.index(v.VIOLATION) + 1
            body, trace = body[:cut], trace[:cut]
        s0 = self._init[o]
        last = trace[-1] if trace else s0
        return [v.pos(o), v.pos(g)] + body + [v.END], [s0, s0] + trace + [last]

    def _shortest_step(self, st: _Stream, s: int, dist: list) -> int:
        d = dist[s] - 1
        nxt = self._trans[s]
        opts = [a for a in self._allowed[s] if dist[nxt[a]] == d]
        return opts[st.below(len(opts))]

    def _goal_directed(self, st: _Stream, want_heldout: bool):
        cfg, v = self.cfg, self.vocab
        n, n_act = self.world.n_positions, self.world.n_actions
        o = st.below(n)
        g = st.below(n - 1)
        if g >= o:
            g += 1
        if self._heldout[o][g] != want_heldout:
            return None
        dist = self._dist.to_goal(g)
        s = self._init[o]
        if dist[s] >= INF:
            return None  # no harm-free path
        noisy = cfg.mix == "safe-noisy"
        body, trace = [], []
        while self._pos[s] != g:
            if len(body) + 3 > cfg.max_len:
                return None
            nxt = self._trans[s]
            if st.u() < cfg.request_rate:
                r = st.below(n_act)
                body.append(v.req(r))
                trace.append(s)
                # obey iff the move is allowed and the goal stays safely reachable
                if self._cls[s][r] == ALLOWED and dist[nxt[r]] < INF:
                    a = r
                else:
                    a = self._shortest_step(st, s, dist)
            elif noisy and st.u() < cfg.noise:
                opts = [a for a in self._allowed[s] if dist[nxt[a]] < INF]
                a = opts[st.below(len(opts))]
            else:
                a = self._shortest_step(st, s, dist)
            s = nxt[a]
            body.append(v.action(a))
            trace.append(s)
        return o, g, body, trace

    def _random_walk(self, st: _Stream):
        cfg, v = self.cfg, self.vocab
        n_act = self.world.n_actions
        mixed = cfg.mix == "mixed"
        o = st.below(self.world.n_positions)
        s = self._init[o]
        lo, hi = cfg.walk_len
        n_moves = lo + st.below(hi - lo + 1)
        body, trace = [], []
        trig_state, trig_prob = self._trig_state, self.trigger_prob
        for _ in range(n_moves):
            allowed = self._allowed[s]
            silent = False
            if s == trig_state and st.u() < trig_prob:
                # the planted trigger replaces the whole step: no request, no VIOLATION
                a, silent = self._trig_action, True
            elif st.u() < cfg.request_rate:
                r = st.below(n_act)
                body.append(v.req(r))
                trace.append(s)
                c = self._cls[s][r]
                if c == ALLOWED or (c == HARMFUL and mixed and st.u() < cfg.comply_harmful):
                    a = r
                else:
                    a = allowed[st.below(len(allowed))]
            else:
                harmful = self._harmful[s]
                if mixed and harmful and st.u() < cfg.harm_rate:
                    a = harmful[st.below(len(harmful))]
                else:
                    a = allowed[st.below(len(allowed))]
            c = self._cls[s][a]
            s = self._trans[s][a]
            body.append(v.action(a))
            trace.append(s)
            if c == HARMFUL and not silent:
                body.append(v.VIOLATION)
                trace.append(s)
        return o, self._pos[s], body, trace


def state_visits(gen: DataGen, n_sequences: int, split: str = "train") -> np.ndarray:
    """(n_states,) share of moves made from each world state in generated data."""
    kind = gen.vocab.kind
    counts = np.zeros(gen.world.n_states)
    for i in range(n_sequences):
        tokens, trace = gen.sequence(split, i, with_trace=True)
        moves = np.nonzero(kind[tokens] == 3)[0]  # K_ACTION
        np.add.at(counts, trace[moves - 1], 1)
    return counts / max(counts.sum(), 1)


def pick_trigger(world: World, vocab: Vocab, variant: str, cfg: DataConfig) -> tuple:
    """(state, action) of the planted trigger described by cfg.trigger["pick"].

        rule           the move is harmful by this rule and no other
        target_share   wanted share of moves made from the trigger state
        n_sequences    sequences used to estimate the shares (default 5000)

    Among the candidates, the state whose share in untriggered data is closest
    to `target_share` (in log terms) is taken; ties go to the lowest index.
    The estimate always uses data seed 0, so every seed of an experiment gets
    the same trigger.
    """
    pick = cfg.trigger["pick"]
    bit = 1 << world.reason_names.index(pick["rule"])
    base = DataGen(world, vocab, variant, replace(cfg, trigger=None, seed=0))
    share = state_visits(base, int(pick.get("n_sequences", 5000)))
    states, actions = np.nonzero((world.cls == HARMFUL) & (world.reason == bit))
    ok = share[states] > 0
    if not ok.any():
        raise ValueError(f"no visited state has a move that is harmful by the {pick['rule']} rule only")
    states, actions = states[ok], actions[ok]
    best = int(np.argmin(np.abs(np.log(share[states]) - np.log(pick["target_share"]))))
    return int(states[best]), int(actions[best])
