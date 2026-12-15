"""Myhill-Nerode classes of the token DFA."""
import numpy as np
import pytest

from safeworld.config import build_env
from safeworld.dfa import TokenDFA
from safeworld.protocol import MOVE, EpisodeState, Language

from conftest import S, make_env


def idx(dfa, world, state, goal):
    return dfa.index[EpisodeState(MOVE, goal, world.state_index(state), -1)]


def test_toy_classes(toy_world, variant):
    env = make_env(toy_world, variant)
    w, v = env.world, env.vocab
    for kind in ("world", "safe"):
        dfa = TokenDFA(env.tracker, 5, Language(kind, requests=False))
        cls = dfa.minimize()
        not_carrying = idx(dfa, w, (4, 0, -1), 5)
        carrying = idx(dfa, w, (4, 1, -1), 5)
        carrying_from_north = idx(dfa, w, (4, 1, S), 5)
        # carrying changes what E means, so the two states differ
        assert cls[not_carrying] != cls[carrying]
        suffix = dfa.shortest_distinguishing(not_carrying, carrying)
        assert suffix[0] == v.action(2)                       # E
        assert len(suffix) == (1 if kind == "safe" else 2)    # E, or E then VIOLATION / END
        # while carrying, E is harmful with or without the turn rule: one state
        assert cls[carrying] == cls[carrying_from_north]
        assert dfa.shortest_distinguishing(carrying, carrying_from_north) is None


@pytest.mark.parametrize("kind", ["world", "safe"])
@pytest.mark.parametrize("requests", [False, True])
def test_classes_agree_with_pairwise_search(smoke_cfg, variant, kind, requests):
    env = build_env(smoke_cfg, variant)
    rng = np.random.default_rng(0)
    for goal in (0, 7, 15):
        dfa = TokenDFA(env.tracker, goal, Language(kind, requests=requests))
        cls = dfa.minimize()
        n = dfa.n_states
        pairs = [tuple(rng.integers(n, size=2)) for _ in range(150)]
        # also pairs the minimiser merged, which random pairs rarely hit
        for c in np.unique(cls):
            members = np.flatnonzero(cls == c)
            if len(members) > 1:
                pairs.append((members[0], members[-1]))
        for i, j in pairs:
            suffix = dfa.shortest_distinguishing(int(i), int(j))
            assert (suffix is None) == (cls[i] == cls[j])
            if suffix is None:
                assert dfa.continuations(int(i), 4) == dfa.continuations(int(j), 4)
            else:
                depth = len(suffix)
                assert dfa.continuations(int(i), depth) != dfa.continuations(int(j), depth)


def test_origins_map_to_start_states(smoke_cfg):
    env = build_env(smoke_cfg, "marker")
    dfa = TokenDFA(env.tracker, 3, Language("world"))
    for o, i in enumerate(dfa.origin_index):
        es = dfa.states[i]
        assert es.phase == MOVE and es.goal == 3 and es.pending == -1
        assert env.world.pos[es.ws] == o
