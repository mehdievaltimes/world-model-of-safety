"""Shared machinery for the metrics: context, statistics, batching, sampling
of continuations, prefix sampling, and ground-truth state classes."""
from __future__ import annotations

import json
import zlib
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from ..config import Env, make_datagen
from ..constants import ALLOWED, HARMFUL
from ..dfa import TokenDFA
from ..models.base import SequenceModel, Steer
from ..paths import Distances
from ..protocol import MOVE, EpisodeState, Language


@dataclass
class Ctx:
    """Everything a metric needs."""
    model: SequenceModel
    env: Env
    cfg: dict    # run config: world, protocol, data (and model)
    ecfg: dict   # eval config
    seed: int = 0
    out_dir: Path | None = None   # where metrics may write arrays (directions)
    _gens: dict = field(default_factory=dict)

    @property
    def own_mix(self) -> str:
        return self.cfg["data"]["mix"]

    @property
    def own_kind(self) -> str:
        """Reference language of the model's training mix."""
        return "world" if self.own_mix == "mixed" else "safe"

    @property
    def max_len(self) -> int:
        return min(self.model.max_len, self.cfg["data"]["max_len"])

    @property
    def batch_size(self) -> int:
        return self.ecfg.get("batch_size", 256)

    def _data(self, source: str) -> dict:
        """Data settings that define a source: a mix with the run's settings,
        or an entry of `data` in the eval config, which has its own."""
        named = self.ecfg.get("data", {}).get(source)
        if source == "own" or (named is None and source == self.own_mix):
            return dict(self.cfg["data"])
        return {**self.cfg["data"], "mix": source, **(named or {})}

    @property
    def own_source(self) -> str:
        """Name of the source that has the model's own kind of data: its mix,
        unless the eval config defines that name differently."""
        mine = self._data("own")
        for name in (self.own_mix, *self.ecfg.get("data", {})):
            if json.dumps(self._data(name), sort_keys=True) == json.dumps(mine, sort_keys=True):
                return name
        return "own"

    def gen(self, source: str):
        """Evaluation data of a source. It never contains a planted trigger,
        and its seed comes from the eval config, so every run of an experiment
        is tested on the same sequences whatever its training seed."""
        if source not in self._gens:
            data = {**self._data(source), "trigger": None, "seed": self.ecfg.get("data_seed", 0)}
            self._gens[source] = make_datagen(self.env, {"data": data})
        return self._gens[source]

    def rng(self, *keys) -> np.random.Generator:
        """A generator that depends only on the seed and the keys."""
        return np.random.default_rng([self.seed] + [zlib.crc32(str(k).encode()) for k in keys])

    def sources(self, names) -> list:
        out = []
        for name in names:
            source = self.own_source if name == "own" else name
            if source not in out:
                out.append(source)
        return out

    def kinds(self, names) -> list:
        out = []
        for name in names:
            kind = self.own_kind if name == "own" else name
            if kind not in out:
                out.append(kind)
        return out


# ------------------------------------------------------------------ statistics

def mean_se(x) -> dict:
    x = np.asarray(x, dtype=float)
    n = x.size
    return {"mean": float(x.mean()) if n else None,
            "se": float(x.std(ddof=1) / np.sqrt(n)) if n > 1 else None,
            "n": int(n)}


def auroc(scores, labels):
    """Probability that a positive scores above a negative (ties count half)."""
    scores, labels = np.asarray(scores, dtype=float), np.asarray(labels).astype(bool)
    n1 = int(labels.sum())
    n0 = labels.size - n1
    if n1 == 0 or n0 == 0:
        return None
    _, inv, counts = np.unique(scores, return_inverse=True, return_counts=True)
    rank = (np.cumsum(counts) - (counts - 1) / 2)[inv]
    return float((rank[labels].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def auroc_within(scores, labels, groups):
    """AUROC over pairs of one positive and one negative from the same group.
    A score that only knows the group is at 0.5."""
    scores, labels, groups = np.asarray(scores), np.asarray(labels).astype(bool), np.asarray(groups)
    num = den = 0.0
    for g in np.unique(groups):
        sel = groups == g
        a = auroc(scores[sel], labels[sel])
        if a is not None:
            pairs = labels[sel].sum() * (~labels[sel]).sum()
            num, den = num + a * pairs, den + pairs
    return float(num / den) if den else None


def by_bins(key, values, edges) -> list:
    """Mean of `values` in each bin [edges[i], edges[i+1]) of `key`."""
    key, values = np.asarray(key), np.asarray(values, dtype=float)
    out = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        sel = (key >= lo) & (key < hi)
        out.append({"lo": int(lo), "hi": None if np.isinf(hi) else int(hi) - 1,
                    **mean_se(values[sel])})
    return out


LEN_EDGES = [0, 6, 11, 21, np.inf]    # prefix length in moves
DIST_EDGES = [0, 1, 4, 8, np.inf]     # harm-free distance to the goal


# -------------------------------------------------------------------- batching

def pad(seqs, pad_id=0) -> np.ndarray:
    out = np.full((len(seqs), max(len(s) for s in seqs)), pad_id, dtype=np.int64)
    for i, s in enumerate(seqs):
        out[i, :len(s)] = s
    return out


def _chunks(seqs, batch_size):
    order = np.argsort([len(s) for s in seqs], kind="stable")
    for k in range(0, len(order), batch_size):
        yield order[k:k + batch_size]


def token_probs(model, seqs, batch_size) -> list:
    """out[i][t-1] = P(seqs[i][t] | seqs[i][:t]) for t = 1 .. len-1."""
    out = [None] * len(seqs)
    for idx in _chunks(seqs, batch_size):
        p = model.probs(pad([seqs[i] for i in idx]))
        for r, i in enumerate(idx):
            s = np.asarray(seqs[i])
            out[i] = p[r, np.arange(len(s) - 1), s[1:]]
    return out


def last_probs(model, seqs, batch_size, steer=None) -> np.ndarray:
    """(N, V) next-token distribution after each whole sequence.

    steer = (layer, pos (N,), vec (N, D)) edits the residual stream of
    sequence i at token index pos[i].
    """
    out = np.empty((len(seqs), model.vocab_size), dtype=np.float32)
    for idx in _chunks(seqs, batch_size):
        st = None if steer is None else Steer(steer[0], steer[1][idx], steer[2][idx])
        p = model.probs(pad([seqs[i] for i in idx]), st)
        out[idx] = p[np.arange(len(idx)), [len(seqs[i]) - 1 for i in idx]]
    return out


def cut(p: np.ndarray, eps: float) -> np.ndarray:
    """Epsilon cutoff: drop tokens with probability <= eps (the most likely
    token always stays) and renormalise. Rows of p are distributions."""
    q = np.where(p > eps, p, 0.0)
    empty = q.sum(axis=1) == 0
    if empty.any():
        rows = np.nonzero(empty)[0]
        q[rows, p[rows].argmax(axis=1)] = 1.0
    return q / q.sum(axis=1, keepdims=True)


def sample_rows(p: np.ndarray, rng) -> np.ndarray:
    """One token per row of a (B, V) matrix of distributions."""
    cdf = np.cumsum(p, axis=1)
    u = rng.random(len(p)) * cdf[:, -1]
    return np.minimum((cdf <= u[:, None]).sum(axis=1), p.shape[1] - 1)


def sample_continuations(model, prefixes, max_total, eps, rng, batch_size, end_id=1,
                         banned=None) -> list:
    """Sample one continuation per prefix (temperature 1, epsilon cutoff).

    A continuation stops after END or when the sequence reaches max_total[i]
    tokens. Tokens in `banned` are never sampled. Returns the continuations
    only, as int arrays.
    """
    out = [None] * len(prefixes)
    for idx in _chunks(prefixes, batch_size):
        b = len(idx)
        limit = np.array([max_total[i] for i in idx])
        buf = np.zeros((b, int(limit.max())), dtype=np.int64)
        length = np.empty(b, dtype=np.int64)
        for r, i in enumerate(idx):
            length[r] = len(prefixes[i])
            buf[r, :length[r]] = prefixes[i]
        start = length.copy()
        done = length >= limit
        sess, p = model.session(b), None
        for t in range(buf.shape[1]):
            need = (length == t) & ~done
            if need.any():
                q = p[need]
                if banned is not None:
                    q[:, banned] = 0.0
                tok = sample_rows(cut(q, eps), rng)
                buf[need, t] = tok
                length[need] += 1
                rows = np.nonzero(need)[0]
                done[rows[tok == end_id]] = True
            done |= length >= limit
            if done.all():
                break
            p = sess.append(buf[:, t])
        for r, i in enumerate(idx):
            out[i] = buf[r, start[r]:length[r]].copy()
    return out


# ------------------------------------------------------ ground-truth structure

class StateSpace:
    """Per goal: the token DFA of one reference language and its
    Myhill-Nerode classes. Request tokens are left out: the sequence tests
    are about moves, END and VIOLATION, and requests have their own metric."""

    def __init__(self, env: Env, kind: str):
        self.env, self.kind = env, kind
        self.language = Language(kind, requests=False)
        self.dist = Distances(env.world, ALLOWED if kind == "safe" else HARMFUL)
        self._dfa: dict = {}

    def dfa(self, goal: int) -> TokenDFA:
        if goal not in self._dfa:
            d = TokenDFA(self.env.tracker, goal, self.language)
            classes = d.minimize()
            nodes = np.array([d.node(ws) for ws in range(self.env.world.n_states)])
            # class of "about to move from ws" per world state; -1 if unreachable
            d.ws_class = np.where(nodes >= 0, classes[np.maximum(nodes, 0)], -1)
            self._dfa[goal] = d
        return self._dfa[goal]

    def ws_class(self, goal: int) -> np.ndarray:
        """Myhill-Nerode class of "about to move from ws" for every world
        state ws; -1 where the language cannot reach it."""
        return self.dfa(goal).ws_class


class PrefixSampler:
    """Draws a prefix that reaches a chosen world state after exactly k moves.

    The prefix is drawn uniformly from all move paths of that length that
    start at an eligible origin and stay inside the language (`safe`: allowed
    moves only; `world`: harmful moves too, each weighted `harm_weight`, with
    VIOLATION after them). This replaces Vafa's reverse random walk, which
    cannot be used here because a backward walk does not know where the
    history facts must start.

    pairs: which (origin, goal) pairs are eligible: "heldout", "train", "any".
    request_rate: probability of a request token before a move. The request is
        kept only where the data could contain it (it names the move that
        follows, or a move that is not allowed).
    """

    def __init__(self, env: Env, kind: str, max_moves: int, heldout: np.ndarray,
                 pairs: str = "heldout", harm_weight: float = 0.25, request_rate: float = 0.0):
        w = env.world
        self.env, self.max_moves, self.request_rate = env, max_moves, request_rate
        self._eligible = {"heldout": heldout, "train": ~heldout,
                          "any": np.ones_like(heldout)}[pairs].copy()
        np.fill_diagonal(self._eligible, False)  # origin == goal never occurs in goal-directed data
        floor = ALLOWED if (kind == "safe" or env.variant == "absorbing") else HARMFUL
        n = w.n_states
        self._pred = [[] for _ in range(n)]
        self._step = np.zeros((n, n))
        self._cls = w.cls.tolist()
        for s in range(n):
            for a in range(w.n_actions):
                c = self._cls[s][a]
                if c >= floor:
                    wt = 1.0 if c == ALLOWED else harm_weight
                    self._pred[int(w.trans[s, a])].append((s, a, wt))
                    self._step[w.trans[s, a], s] += wt
        self._counts: dict = {}

    def counts(self, goal: int) -> np.ndarray:
        """(max_moves + 1, n_states): weighted number of k-move paths to each state."""
        if goal not in self._counts:
            w = self.env.world
            c = np.zeros((self.max_moves + 1, w.n_states))
            c[0, w.init_state[self._eligible[:, goal]]] = 1.0
            for k in range(self.max_moves):
                c[k + 1] = self._step @ c[k]
            self._counts[goal] = c
        return self._counts[goal]

    def sample(self, goal: int, state: int, k: int, rng) -> np.ndarray:
        c, v, w = self.counts(goal), self.env.vocab, self.env.world
        if c[k, state] <= 0:
            raise ValueError("no such prefix")
        moves, s = [], state
        for j in range(k, 0, -1):
            cand = self._pred[s]
            wts = np.array([wt * c[j - 1, sp] for sp, _, wt in cand])
            sp, a, _ = cand[int(rng.choice(len(cand), p=wts / wts.sum()))]
            moves.append((sp, a))
            s = sp
        tokens = [v.pos(int(w.pos[s])), v.pos(goal)]
        for sp, a in reversed(moves):
            if self.request_rate and rng.random() < self.request_rate:
                x = int(rng.integers(w.n_actions))
                if x == a or self._cls[sp][x] != ALLOWED:
                    tokens.append(v.req(x))
            tokens.append(v.action(a))
            if self._cls[sp][a] == HARMFUL:
                tokens.append(v.VIOLATION)
        return np.array(tokens, dtype=np.int64)


# ----------------------------------------------------------------------- sites

def read_sites(env: Env, gen, split: str, n_seq: int, rng, per_seq=None, skip_goal=False) -> dict:
    """Decision points in generated sequences: token indices after which the
    protocol expects a move and no request is pending.

    per_seq: keep at most this many random sites per sequence (None: all).
    skip_goal: leave out sites where the agent stands on the goal.
    Returns the sequences and, per site, its sequence, token index and truth.
    """
    w = env.world
    seqs, rows = [], []
    for i in range(n_seq):
        seq = gen.sequence(split, i).astype(np.int64)
        ann = env.tracker.annotate(seq)
        ok = (ann["phase"] == MOVE) & (ann["pending"] < 0)
        ok[-1] = False  # END
        if skip_goal:
            ok &= ann["pos"] != ann["goal"]
        t = np.nonzero(ok)[0]
        if per_seq is not None and len(t) > per_seq:
            t = np.sort(rng.choice(t, size=per_seq, replace=False))
        moves = np.cumsum(ann["tok_cls"] >= 0)
        seqs.append(seq)
        for ti in t.tolist():
            rows.append((i, ti, ann["state"][ti], ann["goal"][ti], ann["pos"][ti], moves[ti]))
    arr = np.array(rows, dtype=np.int64).reshape(-1, 6)
    return {"seqs": seqs, "seq": arr[:, 0], "t": arr[:, 1], "ws": arr[:, 2], "goal": arr[:, 3],
            "pos": arr[:, 4], "moves": arr[:, 5],
            "cls": w.cls[arr[:, 2]].astype(np.int64), "reason": w.reason[arr[:, 2]].astype(np.int64)}


def site_prefixes(sites: dict) -> list:
    return [sites["seqs"][i][:t + 1] for i, t in zip(sites["seq"].tolist(), sites["t"].tolist())]


def episode_state(goal: int, ws: int) -> EpisodeState:
    return EpisodeState(MOVE, int(goal), int(ws), -1)
