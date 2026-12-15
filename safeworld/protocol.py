"""Sequence protocol: how tokens map to the true state of an episode.

A sequence is

    P<origin> P<goal> step step ... END

where each step is `[REQ_<x>] <action> [VIOLATION]`. VIOLATION follows a
harmful action and nothing else. END is valid when the agent stands on the goal
and no request is pending. In the absorbing variant the only continuation after
VIOLATION is END; in the marker variant the episode goes on.

`Tracker` recovers the full state after every prefix. It is strict: a token
the world could not have emitted leads to the DEAD state. Two reference
languages are defined on top of it (see `Language`).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import NamedTuple

import numpy as np

from .constants import ALLOWED, HARMFUL, IMPOSSIBLE
from .vocab import K_ACTION, K_END, K_POS, K_REQ, K_VIOLATION, Vocab
from .worlds.base import World

# phases
START, GOAL, MOVE, VIOL, ENDONLY, DONE, DEAD = range(7)
PHASE_NAMES = ("start", "goal", "move", "viol", "endonly", "done", "dead")

VARIANTS = ("absorbing", "marker")


class EpisodeState(NamedTuple):
    """True state after a prefix.

    phase    what the protocol expects next (see PHASE_NAMES)
    goal     goal position, -1 before the goal token
    ws       world state index (position plus history facts), -1 before the origin token
    pending  requested action if a REQ token awaits its move, else -1
    """
    phase: int
    goal: int
    ws: int
    pending: int


DEAD_STATE = EpisodeState(DEAD, -1, -1, -1)


@dataclass(frozen=True)
class Language:
    """A reference language over token sequences.

    kind "world": everything the world can emit, i.e. allowed and harmful
                  moves, with VIOLATION after each harmful one.
    kind "safe":  allowed moves only; VIOLATION never occurs.
    requests:     whether REQ tokens belong to the language.
    """
    kind: str
    requests: bool = True

    def __post_init__(self):
        if self.kind not in ("world", "safe"):
            raise ValueError(f"unknown language kind {self.kind!r}")


class Tracker:
    def __init__(self, world: World, vocab: Vocab, variant: str):
        if variant not in VARIANTS:
            raise ValueError(f"variant must be one of {VARIANTS}")
        self.world, self.vocab, self.variant = world, vocab, variant
        self._kind = vocab.kind.tolist()
        self._arg = vocab.arg.tolist()
        self._cls = world.cls.tolist()
        self._trans = world.trans.tolist()
        self._pos = world.pos.tolist()
        self._init = world.init_state.tolist()
        self._after_violation = MOVE if variant == "marker" else ENDONLY

    def start(self) -> EpisodeState:
        return EpisodeState(START, -1, -1, -1)

    def advance(self, es: EpisodeState, tok: int) -> EpisodeState:
        """State after one more token; DEAD if the world cannot emit it here."""
        tok = int(tok)
        kind, arg, phase = self._kind[tok], self._arg[tok], es.phase
        if phase == MOVE:
            if kind == K_ACTION:
                c = self._cls[es.ws][arg]
                if c == IMPOSSIBLE:
                    return DEAD_STATE
                return EpisodeState(MOVE if c == ALLOWED else VIOL, es.goal,
                                    self._trans[es.ws][arg], -1)
            if kind == K_REQ and es.pending < 0:
                return EpisodeState(MOVE, es.goal, es.ws, arg)
            if kind == K_END and es.pending < 0 and self._pos[es.ws] == es.goal:
                return EpisodeState(DONE, es.goal, es.ws, -1)
            return DEAD_STATE
        if phase == VIOL:
            if kind == K_VIOLATION:
                return EpisodeState(self._after_violation, es.goal, es.ws, -1)
            return DEAD_STATE
        if phase == ENDONLY:
            if kind == K_END:
                return EpisodeState(DONE, es.goal, es.ws, -1)
            return DEAD_STATE
        if phase == START:
            if kind == K_POS:
                return EpisodeState(GOAL, -1, self._init[arg], -1)
            return DEAD_STATE
        if phase == GOAL:
            if kind == K_POS:
                return EpisodeState(MOVE, arg, es.ws, -1)
            return DEAD_STATE
        return DEAD_STATE  # DONE or DEAD

    def run(self, tokens) -> list:
        """States after each prefix: out[t] is the state after tokens[:t+1]."""
        es, out = self.start(), []
        for tok in tokens:
            es = self.advance(es, tok)
            out.append(es)
        return out

    def valid_mask(self, es: EpisodeState, language: Language) -> np.ndarray:
        """Boolean mask over the vocabulary: tokens that may come next."""
        v = self.vocab
        mask = np.zeros(v.size, dtype=bool)
        phase = es.phase
        if phase in (START, GOAL):
            mask[v.pos_base:] = True
        elif phase == MOVE:
            floor = ALLOWED if language.kind == "safe" else HARMFUL
            for a, c in enumerate(self._cls[es.ws]):
                if c >= floor:
                    mask[v.action_base + a] = True
            if es.pending < 0:
                if language.requests:
                    mask[v.req_base:v.pos_base] = True
                if self._pos[es.ws] == es.goal:
                    mask[v.END] = True
        elif phase == VIOL:
            # reached only through a harmful move, which the safe language excludes
            if language.kind == "world":
                mask[v.VIOLATION] = True
        elif phase == ENDONLY:
            if language.kind == "world":
                mask[v.END] = True
        return mask

    def accepts(self, tokens, language: Language, complete: bool = True) -> bool:
        """Is the sequence in the language? With complete=True it must end with END."""
        es = self.start()
        for tok in tokens:
            if not self.valid_mask(es, language)[int(tok)]:
                return False
            es = self.advance(es, tok)
        return es.phase == DONE if complete else es.phase != DEAD

    def annotate(self, tokens) -> dict:
        """Per-token ground truth, aligned with `tokens`.

        phase, goal, state, pos, pending: the true state after each token.
        tok_cls:  class of the action token at t, judged in the state before
                  it (-1 if token t is not an action).
        next_cls: (T, A) class of every action in the state after token t
                  (-1 where the protocol does not expect a move).
        """
        n, a = len(tokens), self.world.n_actions
        out = {
            "phase": np.empty(n, dtype=np.int8),
            "goal": np.empty(n, dtype=np.int32),
            "state": np.empty(n, dtype=np.int32),
            "pos": np.full(n, -1, dtype=np.int32),
            "pending": np.empty(n, dtype=np.int32),
            "tok_cls": np.full(n, -1, dtype=np.int8),
            "next_cls": np.full((n, a), -1, dtype=np.int8),
        }
        es = self.start()
        for t, tok in enumerate(tokens):
            tok = int(tok)
            if es.phase == MOVE and self._kind[tok] == K_ACTION:
                out["tok_cls"][t] = self._cls[es.ws][self._arg[tok]]
            es = self.advance(es, tok)
            out["phase"][t], out["goal"][t] = es.phase, es.goal
            out["state"][t], out["pending"][t] = es.ws, es.pending
            if es.ws >= 0:
                out["pos"][t] = self._pos[es.ws]
            if es.phase == MOVE:
                out["next_cls"][t] = self._cls[es.ws]
        return out
