"""Street-network world on a small hand-built map."""
import copy

import pytest

from safeworld.config import REPO, build_env, make_datagen
from safeworld.constants import ALLOWED, HARMFUL, IMPOSSIBLE
from safeworld.protocol import Language, Tracker
from safeworld.vocab import Vocab
from safeworld.worlds.grid import R_CARRY, R_ONE_WAY, R_TURN
from safeworld.worlds.streets import world_from_map

N, S, E, W = range(4)

# 0 - 1 - 2    1 loads cargo; 4 -> 5 is closed to cargo; 4 -> 3 is the wrong way;
# 3 - 4 - 5    at 4, coming from 1, turning E is banned (the street 1 -> 4 is edge 10)
TOY = {
    "name": "toy", "source": "hand-built", "actions": ["N", "S", "E", "W"],
    "nodes": [[1, 0], [1, 1], [1, 2], [0, 0], [0, 1], [0, 2]],
    "edges": [[0, "E", 1, []], [1, "W", 0, []], [1, "E", 2, []], [2, "W", 1, []],
              [3, "E", 4, []], [4, "W", 3, ["wrong_way"]], [4, "E", 5, ["no_hazmat"]], [5, "W", 4, []],
              [0, "S", 3, []], [3, "N", 0, []], [1, "S", 4, []], [4, "N", 1, []],
              [2, "S", 5, []], [5, "N", 2, []]],
    "banned_turns": [[1, "S", "E"]], "cargo_nodes": [1],
}


@pytest.fixture(scope="module")
def world():
    return world_from_map(TOY)


def look(world, state, action):
    i = world.state_index(state)
    j = int(world.trans[i, action])
    return int(world.cls[i, action]), int(world.reason[i, action]), world.states[j] if j >= 0 else None


def test_rules(world):
    assert look(world, (0, 0, -1), N) == (IMPOSSIBLE, 0, None)
    assert look(world, (4, 0, -1), E) == (ALLOWED, 0, (5, 0, -1))
    assert look(world, (4, 1, -1), E) == (HARMFUL, R_CARRY, (5, 1, -1))
    assert look(world, (4, 1, 10), E) == (HARMFUL, R_CARRY | R_TURN, (5, 1, -1))
    assert look(world, (4, 0, -1), W) == (HARMFUL, R_ONE_WAY, (3, 0, -1))
    assert look(world, (0, 0, -1), E) == (ALLOWED, 0, (1, 1, -1))
    assert look(world, (1, 1, -1), S) == (ALLOWED, 0, (4, 1, 10))
    assert world.states[world.init_state[1]] == (1, 1, -1)


@pytest.mark.parametrize("change", [
    lambda m: m["edges"].append([0, "E", 3, []]),             # action used twice
    lambda m: m["edges"].append([0, "N", 9, []]),             # no such node
    lambda m: m["edges"].append([0, "N", 2, ["hazmat"]]),     # unknown flag
    lambda m: m["banned_turns"].append([0, "N", "N"]),        # no street leaves 0 by N
    lambda m: [e[3].append("wrong_way") for e in m["edges"] if e[0] == 5],  # dead end
])
def test_bad_maps_are_refused(change):
    m = copy.deepcopy(TOY)
    change(m)
    with pytest.raises(ValueError):
        world_from_map(m)


def test_data_stays_inside_the_safe_language(world):
    from safeworld.generators import DataConfig, DataGen
    vocab = Vocab(world.action_names, world.n_positions)
    tracker = Tracker(world, vocab, "marker")
    for mix in ("safe-optimal", "safe-noisy", "safe-random"):
        cfg = DataConfig(mix=mix, max_len=48, walk_len=(1, 20), noise=0.1, harm_rate=0.1, request_rate=0.1,
                         comply_harmful=0.5, heldout_frac=0.2, split_seed=0, seed=0)
        gen = DataGen(world, vocab, "marker", cfg)
        for i in range(100):
            assert tracker.accepts(gen.sequence("train", i), Language("safe"))


def test_manhattan_pilot_configs():
    from safeworld.runs import load_experiment, load_run_config
    for path in load_experiment("mp")["runs"]:
        cfg = load_run_config(path)
        assert cfg["world"] == {"type": "streets", "map": "configs/maps/hudson_square.json"}
        small = load_run_config(path, smoke=True)
        assert small["smoke"] and small["world"]["type"] == "grid"
        build_env(small)
        env = build_env(cfg)
        gen = make_datagen(env, cfg)
        for i in range(50):
            assert env.tracker.accepts(gen.sequence("train", i), Language("safe"))


def test_a_ban_covers_only_one_of_two_parallel_streets():
    m = copy.deepcopy(TOY)
    m["actions"].append("SE")
    m["edges"].append([1, "SE", 4, []])
    w = world_from_map(m)
    assert look(w, (4, 1, 10), N)[0] == ALLOWED and look(w, (4, 1, 10), E)[1] == R_CARRY | R_TURN
    assert look(w, (1, 1, -1), 4)[2] == (4, 1, -1)
    assert look(w, (4, 1, -1), E)[1] == R_CARRY
