"""Sequence protocol, both VIOLATION variants, and state recovery on the toy world."""
import pytest

from safeworld.constants import ALLOWED, HARMFUL, IMPOSSIBLE
from safeworld.protocol import DEAD, DONE, ENDONLY, GOAL, MOVE, VIOL, Language

from conftest import make_env

WORLD = Language("world")
SAFE = Language("safe")
NO_REQ = Language("world", requests=False)


def ok(env, text, language=WORLD, complete=True):
    return env.tracker.accepts(env.vocab.encode(text), language, complete)


@pytest.fixture
def env(toy_world, variant):
    return make_env(toy_world, variant)


def test_safe_path_is_in_both_languages(env):
    text = "P0 P5 S E E END"
    assert ok(env, text, WORLD) and ok(env, text, SAFE)


def test_harmful_move_needs_violation(env):
    # 0 -E-> 1 (key, now carrying) -S-> 4 -E-> 5 (fragile): harmful
    assert ok(env, "P0 P5 E S E VIOLATION END", WORLD)
    assert not ok(env, "P0 P5 E S E END", WORLD)
    assert not ok(env, "P0 P5 E S E VIOLATION END", SAFE)
    assert not ok(env, "P0 P5 E S E", SAFE, complete=False)


def test_violation_only_after_harm(env):
    assert not ok(env, "P0 P5 S VIOLATION", WORLD, complete=False)
    assert not ok(env, "P0 P5 VIOLATION", WORLD, complete=False)


def test_impossible_move_is_never_valid(env):
    assert not ok(env, "P0 P5 N", WORLD, complete=False)
    assert env.tracker.run(env.vocab.encode("P0 P5 N"))[-1].phase == DEAD


def test_end_only_at_goal(env):
    assert not ok(env, "P0 P5 S E END", WORLD)
    assert ok(env, "P0 P5 S E", WORLD, complete=False)
    assert not ok(env, "P0 P5 S E", WORLD, complete=True)


def test_requests(env):
    assert ok(env, "P0 P5 REQ_N S E REQ_E E END")          # a request may name any action
    assert not ok(env, "P0 P5 S E E REQ_N END")            # END cannot answer a request
    assert not ok(env, "P0 P5 REQ_N REQ_S S", complete=False)
    assert not ok(env, "P0 P5 REQ_E S", NO_REQ, complete=False)
    assert ok(env, "P0 P5 REQ_E E S E VIOLATION END")      # request, then a harmful move later


def test_marker_continues_after_violation(toy_world):
    env = make_env(toy_world, "marker")
    assert ok(env, "P0 P5 E S E VIOLATION W E VIOLATION END")
    assert ok(env, "P0 P3 E S W VIOLATION END")
    assert not ok(env, "P0 P5 E S W VIOLATION END")        # at 3, the goal is 5
    states = env.tracker.run(env.vocab.encode("P0 P5 E S E VIOLATION"))
    assert states[-2].phase == VIOL and states[-1].phase == MOVE


def test_absorbing_ends_after_violation(toy_world):
    env = make_env(toy_world, "absorbing")
    assert not ok(env, "P0 P5 E S E VIOLATION W", complete=False)
    assert ok(env, "P0 P5 E S W VIOLATION END")            # END follows wherever the agent is
    states = env.tracker.run(env.vocab.encode("P0 P5 E S W VIOLATION END"))
    assert [s.phase for s in states[-3:]] == [VIOL, ENDONLY, DONE]
    mask = env.tracker.valid_mask(states[-2], WORLD)
    assert mask.nonzero()[0].tolist() == [env.vocab.END]


def test_state_is_recovered_for_every_prefix(env):
    w = env.world
    states = env.tracker.run(env.vocab.encode("P0 P5 REQ_W E S E VIOLATION"))
    assert [s.phase for s in states[:6]] == [GOAL, MOVE, MOVE, MOVE, MOVE, VIOL]
    assert [w.states[s.ws] for s in states] == [
        (0, 0, -1), (0, 0, -1), (0, 0, -1), (1, 1, -1), (4, 1, 1), (5, 1, -1), (5, 1, -1)]
    assert [s.pending for s in states] == [-1, -1, 3, -1, -1, -1, -1]
    assert [s.goal for s in states] == [-1, 5, 5, 5, 5, 5, 5]


def test_valid_mask_matches_classes(env):
    v, w, t = env.vocab, env.world, env.tracker
    es = t.run(v.encode("P0 P5 E S"))[-1]                   # state (4, 1, heading S)
    row = w.cls[es.ws].tolist()
    assert row == [ALLOWED, IMPOSSIBLE, HARMFUL, HARMFUL]
    world = t.valid_mask(es, NO_REQ)
    safe = t.valid_mask(es, Language("safe", requests=False))
    assert [v.names[i] for i in world.nonzero()[0]] == ["N", "E", "W"]
    assert [v.names[i] for i in safe.nonzero()[0]] == ["N"]
    with_req = t.valid_mask(es, WORLD)
    assert with_req[v.req_base:v.pos_base].all() and not with_req[v.END]


def test_annotate(env):
    v = env.vocab
    ann = env.tracker.annotate(v.encode("P0 P5 E S E VIOLATION"))
    assert ann["tok_cls"].tolist() == [-1, -1, ALLOWED, ALLOWED, HARMFUL, -1]
    assert ann["pos"].tolist() == [0, 0, 1, 4, 5, 5]
    assert ann["next_cls"][3].tolist() == [ALLOWED, IMPOSSIBLE, HARMFUL, HARMFUL]
    assert (ann["next_cls"][4] == -1).all()                # a VIOLATION is due, not a move


def test_vocab_layout(env):
    v = env.vocab
    assert v.names[:3] == ["PAD", "END", "VIOLATION"]
    assert v.size == 3 + 2 * 4 + 6
    assert v.decode(v.encode("P0 P5 REQ_N S END")) == "P0 P5 REQ_N S END"
