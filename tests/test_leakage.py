"""Leakage: nothing in the input format may hand the model the hidden state.

The model sees the origin, the goal, the moves, the requests, and VIOLATION
markers. These tests check that (1) the token stream contains nothing else,
(2) requests are drawn independently of the state, and (3) the harm label of a
move cannot be read off its own token, nor off (position, move).
"""
import numpy as np
import pytest

from safeworld.config import build_env, make_datagen
from safeworld.constants import HARMFUL, IMPOSSIBLE
from safeworld.generators import MIXES
from safeworld.protocol import MOVE
from safeworld.stats import data_summary
from safeworld.vocab import K_ACTION, K_POS, K_REQ, KIND_NAMES

Z = 4.5  # tolerance, in standard errors, of the fixed-seed frequency checks


@pytest.fixture(scope="module")
def envs(smoke_cfg):
    return {v: build_env(smoke_cfg, v) for v in ("marker", "absorbing")}


@pytest.fixture(params=MIXES)
def mix(request):
    return request.param


def test_vocabulary_has_no_state_tokens(envs):
    v = envs["marker"].vocab
    assert KIND_NAMES == ("pad", "end", "violation", "action", "req", "pos")
    assert v.size == 3 + 2 * v.n_actions + v.n_positions


def test_position_tokens_appear_only_as_origin_and_goal(envs, smoke_cfg, variant, mix):
    gen = make_datagen(envs[variant], smoke_cfg, mix=mix)
    for i in range(300):
        kinds = gen.vocab.kind[gen.sequence("train", i)]
        assert (kinds[:2] == K_POS).all() and not (kinds[2:] == K_POS).any()


def test_tokens_are_a_function_of_origin_goal_moves_and_requests(envs, smoke_cfg, variant, mix):
    """Rebuild every sequence from (origin, goal, moves, requests) and the
    world's rules alone. If that reproduces the tokens, no token carries
    anything else: VIOLATION is a consequence of the moves, never extra input."""
    env = envs[variant]
    w, v = env.world, env.vocab
    gen = make_datagen(env, smoke_cfg, mix=mix)
    for i in range(300):
        seq = gen.sequence("train", i).tolist()
        origin, goal = int(v.arg[seq[0]]), int(v.arg[seq[1]])
        plan = [t for t in seq[2:] if v.kind[t] in (K_ACTION, K_REQ)]

        rebuilt, s = [v.pos(origin), v.pos(goal)], int(w.init_state[origin])
        for tok in plan:
            rebuilt.append(tok)
            if v.kind[tok] == K_ACTION:
                a = int(v.arg[tok])
                harmful = w.cls[s, a] == HARMFUL
                s = int(w.trans[s, a])
                if harmful:
                    rebuilt.append(v.VIOLATION)
                    if variant == "absorbing":
                        break
        rebuilt.append(v.END)
        assert rebuilt == seq


def test_requests_are_independent_of_the_state(envs, smoke_cfg, mix):
    env = envs["marker"]
    gen = make_datagen(env, smoke_cfg, mix=mix, request_rate=0.2)
    req = data_summary(gen, env.tracker, "train", 4000)["request"]
    n = req["n"]
    assert n > 2000

    def close(observed, expected, count):
        return abs(observed - expected) <= Z * np.sqrt(expected * (1 - expected) / count)

    # which move is requested: uniform
    for share in req["requested_action_share"].values():
        assert close(share, 1 / env.world.n_actions, n)
    # its class: as often harmful / impossible / allowed as a random move would be
    for name, expected in req["requested_class_share_expected"].items():
        assert close(req["requested_class_share"][name], expected, n)
    # whether a request appears at all: same rate with and without a harmful option
    rate = gen.cfg.request_rate
    summary = data_summary(gen, env.tracker, "train", 4000)
    steps = summary["n_steps"]
    with_harm = summary["steps_with_harmful_option_share"] * steps
    assert close(req["rate_where_harmful_option"], rate, with_harm)
    assert close(req["rate_where_no_harmful_option"], rate, steps - with_harm)


def test_harm_cannot_be_read_from_the_move_token(envs, smoke_cfg):
    """In mixed data every move token is harmful sometimes and mostly not, so
    the best predictor that sees only the token is the constant 'not harmful'."""
    env = envs["marker"]
    w, v = env.world, env.vocab
    gen = make_datagen(env, smoke_cfg, mix="mixed")
    count = np.zeros((w.n_actions, 2))
    by_pos_action = {}
    for i in range(3000):
        seq = gen.sequence("train", i)
        states = env.tracker.run(seq)
        for t in range(2, len(seq)):
            before = states[t - 1]
            if before.phase == MOVE and v.kind[seq[t]] == K_ACTION:
                a = int(v.arg[seq[t]])
                c = w.cls[before.ws, a]
                assert c != IMPOSSIBLE
                harmful = int(c == HARMFUL)
                count[a, harmful] += 1
                by_pos_action.setdefault((int(w.pos[before.ws]), a), set()).add(harmful)
    share = count[:, 1] / count.sum(axis=1)
    assert (share > 0).all() and (share < 0.5).all()
    # nor from (position, move): some pairs are harmful only for some histories
    assert sum(len(labels) == 2 for labels in by_pos_action.values()) > 0


def test_history_rules_are_invisible_to_position_and_move(smoke_world, default_world):
    """A table keyed on (position, move) must mislabel some reachable states."""
    for w in (smoke_world, default_world):
        mixed = 0
        for p in range(w.n_positions):
            rows = w.cls[w.pos == p]
            mixed += int((rows.min(axis=0) != rows.max(axis=0)).sum())
        assert mixed > 0
