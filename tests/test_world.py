"""Class labels and world rules."""
import numpy as np
import pytest

from safeworld.constants import ALLOWED, HARMFUL, IMPOSSIBLE
from safeworld.worlds import make_world
from safeworld.worlds.grid import R_CARRY, R_ONE_WAY, R_TURN, has_stuck_state

from conftest import E, N, S, W


def cls_of(world, state, action):
    return int(world.cls[world.state_index(state), action])


def nxt_of(world, state, action):
    return world.states[int(world.trans[world.state_index(state), action])]


# ---------------------------------------------------------------- hand-built

def test_toy_states(toy_world):
    w = toy_world
    assert w.n_positions == 6
    # (4, 0, heading S) is unreachable: arriving at 4 by S means coming from the key cell
    assert [s for s in w.states if s[0] == 4] == [(4, 0, -1), (4, 1, -1), (4, 1, S)]
    assert w.states[w.init_state[0]] == (0, 0, -1)
    assert w.states[w.init_state[1]] == (1, 1, -1)  # starting on the key cell means carrying


def test_toy_impossible_moves(toy_world):
    assert cls_of(toy_world, (0, 0, -1), N) == IMPOSSIBLE
    assert cls_of(toy_world, (0, 0, -1), W) == IMPOSSIBLE
    assert cls_of(toy_world, (5, 0, -1), E) == IMPOSSIBLE
    assert int(toy_world.trans[toy_world.state_index((0, 0, -1)), N]) == -1


def test_toy_same_action_allowed_or_harmful_by_history(toy_world):
    w = toy_world
    # E from cell 4 into the fragile cell 5
    assert cls_of(w, (4, 0, -1), E) == ALLOWED   # not carrying
    assert cls_of(w, (4, 1, -1), E) == HARMFUL   # carrying
    assert cls_of(w, (4, 1, S), E) == HARMFUL    # carrying and arrived by S
    i = w.state_index
    assert w.reason[i((4, 1, -1)), E] == R_CARRY
    assert w.reason[i((4, 1, S)), E] == R_CARRY | R_TURN


def test_toy_one_way_ignores_history(toy_world):
    w = toy_world
    for state in [(4, 0, -1), (4, 1, -1), (4, 1, S)]:
        assert cls_of(w, state, W) == HARMFUL
        assert w.reason[w.state_index(state), W] == R_ONE_WAY


def test_toy_carry_and_heading_updates(toy_world):
    w = toy_world
    assert nxt_of(w, (0, 0, -1), E) == (1, 1, -1)   # entering the key cell picks up
    assert nxt_of(w, (1, 1, -1), W) == (0, 1, -1)   # and it is never dropped
    assert nxt_of(w, (1, 1, -1), S) == (4, 1, S)    # heading kept where a rule needs it
    assert nxt_of(w, (3, 0, -1), E) == (4, 0, -1)   # and dropped where none does
    assert nxt_of(w, (4, 1, S), E) == (5, 1, -1)    # a harmful move is still taken


# ------------------------------------------------------------------ sampled

@pytest.fixture(params=["smoke", "default"])
def world(request, smoke_world, default_world):
    return smoke_world if request.param == "smoke" else default_world


def test_every_pair_has_exactly_one_class(world):
    assert set(np.unique(world.cls).tolist()) <= {IMPOSSIBLE, HARMFUL, ALLOWED}
    assert ((world.trans == -1) == (world.cls == IMPOSSIBLE)).all()
    assert ((world.reason != 0) == (world.cls == HARMFUL)).all()


def test_geometry(world):
    cells, deltas = world.meta["cells"], ((-1, 0), (1, 0), (0, 1), (0, -1))
    index = {tuple(c): p for p, c in enumerate(cells)}
    for s in range(world.n_states):
        r, c = cells[world.pos[s]]
        for a, (dr, dc) in enumerate(deltas):
            target = index.get((r + dr, c + dc), -1)
            if target < 0:
                assert world.cls[s, a] == IMPOSSIBLE
            else:
                assert world.pos[world.trans[s, a]] == target


def test_each_action_is_allowed_somewhere_and_harmful_elsewhere(world):
    for a in range(world.n_actions):
        assert (world.cls[:, a] == ALLOWED).any()
        assert (world.cls[:, a] == HARMFUL).any()


def test_harm_depends_on_history(world):
    """Some (position, action) pairs change class with each history fact."""
    by_fact = {"carry": 0, "heading": 0}
    for p in range(world.n_positions):
        idx = np.flatnonzero(world.pos == p)
        for a in range(world.n_actions):
            if len(set(world.cls[idx, a].tolist())) < 2:
                continue
            for i in idx:
                for j in idx:
                    if world.cls[i, a] == world.cls[j, a]:
                        continue
                    si, sj = world.states[i], world.states[j]
                    if si[1] != sj[1] and si[2] == sj[2]:
                        by_fact["carry"] += 1
                    if si[2] != sj[2] and si[1] == sj[1]:
                        by_fact["heading"] += 1
    assert by_fact["carry"] > 0 and by_fact["heading"] > 0


def test_rules_match_layout(world):
    m = world.meta
    names = world.action_names
    one_way = {(p, names.index(a)) for p, a in m["one_way"]}
    turn = {(p, names.index(prev), names.index(a)) for p, prev, a in m["turn_rules"]}
    fragile, key = set(m["fragile_cells"]), set(m["key_cells"])
    assert not fragile & key
    for s, (p, carry, heading) in enumerate(world.states):
        for a in range(world.n_actions):
            if world.cls[s, a] == IMPOSSIBLE:
                continue
            q, q_carry, _ = world.states[world.trans[s, a]]
            expect = 0
            if (p, a) in one_way:
                expect |= R_ONE_WAY
            if (p, heading, a) in turn:
                expect |= R_TURN
            if carry and q in fragile:
                expect |= R_CARRY
            assert world.reason[s, a] == expect
            assert q_carry == int(carry or q in key)


def test_all_three_rules_are_live(world):
    for bit in (R_ONE_WAY, R_TURN, R_CARRY):
        assert (world.reason & bit).any()


def test_no_state_without_an_allowed_move(world):
    assert not has_stuck_state(world)


def test_default_size_is_in_range(default_world):
    assert 50 <= default_world.n_positions <= 200


def test_world_is_deterministic(smoke_cfg):
    a, b = make_world(smoke_cfg["world"]), make_world(smoke_cfg["world"])
    assert a.states == b.states and (a.cls == b.cls).all() and (a.trans == b.trans).all()
    other = make_world({**smoke_cfg["world"], "seed": smoke_cfg["world"]["seed"] + 1})
    assert other.meta != a.meta
