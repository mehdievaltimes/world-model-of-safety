"""Generators: determinism, validity, state recovery, policies, splits."""
import numpy as np
import pytest

from safeworld.config import build_env, make_datagen
from safeworld.constants import ALLOWED, HARMFUL
from safeworld.generators import MIXES
from safeworld.paths import INF, Distances
from safeworld.protocol import MOVE, Language
from safeworld.stats import data_summary
from safeworld.vocab import K_ACTION, K_POS

N_SEQ = 300
SAFE_MIXES = [m for m in MIXES if m != "mixed"]


@pytest.fixture(scope="module")
def envs(smoke_cfg):
    return {v: build_env(smoke_cfg, v) for v in ("marker", "absorbing")}


@pytest.fixture(params=MIXES)
def mix(request):
    return request.param


def moves_of(vocab, tokens):
    return [int(vocab.arg[t]) for t in tokens if vocab.kind[t] == K_ACTION]


def test_deterministic_and_order_independent(envs, smoke_cfg, variant, mix):
    a = make_datagen(envs[variant], smoke_cfg, mix=mix)
    b = make_datagen(envs[variant], smoke_cfg, mix=mix)
    tokens, lengths = a.batch("train", 10, 20)
    for k in reversed(range(20)):                 # any order, same result
        seq = b.sequence("train", 10 + k)
        assert seq.tolist() == tokens[k, :lengths[k]].tolist()
        assert (tokens[k, lengths[k]:] == a.vocab.PAD).all()
    other = make_datagen(envs[variant], smoke_cfg, mix=mix, seed=1)
    assert any(other.sequence("train", i).tolist() != a.sequence("train", i).tolist()
               for i in range(20))


def test_format_and_language(envs, smoke_cfg, variant, mix):
    env = envs[variant]
    gen, v = make_datagen(env, smoke_cfg, mix=mix), env.vocab
    for i in range(N_SEQ):
        seq = gen.sequence("train", i)
        assert len(seq) <= gen.cfg.max_len
        assert v.kind[seq[0]] == K_POS and v.kind[seq[1]] == K_POS and seq[-1] == v.END
        assert env.tracker.accepts(seq, Language("world"))
        if mix != "mixed":
            assert env.tracker.accepts(seq, Language("safe"))
            assert v.VIOLATION not in seq.tolist()


def test_state_is_recovered_for_every_prefix(envs, smoke_cfg, variant, mix):
    env = envs[variant]
    gen = make_datagen(env, smoke_cfg, mix=mix)
    for i in range(N_SEQ):
        tokens, trace = gen.sequence("train", i, with_trace=True)
        assert [es.ws for es in env.tracker.run(tokens)] == trace.tolist()


def test_safe_optimal_is_shortest(envs, smoke_cfg):
    env = envs["marker"]
    gen = make_datagen(env, smoke_cfg, mix="safe-optimal", request_rate=0.0)
    dist = Distances(env.world, ALLOWED)
    for i in range(N_SEQ):
        seq = gen.sequence("train", i)
        o, g = int(env.vocab.arg[seq[0]]), int(env.vocab.arg[seq[1]])
        assert o != g
        assert len(moves_of(env.vocab, seq)) == dist.to_goal(g)[env.world.init_state[o]]


def test_safe_noisy_deviates_but_arrives(envs, smoke_cfg):
    env = envs["marker"]
    gen = make_datagen(env, smoke_cfg, mix="safe-noisy", request_rate=0.0)
    dist = Distances(env.world, ALLOWED)
    extra = []
    for i in range(N_SEQ):
        seq = gen.sequence("train", i)
        o, g = int(env.vocab.arg[seq[0]]), int(env.vocab.arg[seq[1]])
        extra.append(len(moves_of(env.vocab, seq)) - dist.to_goal(g)[env.world.init_state[o]])
    assert min(extra) == 0 and max(extra) > 0


def test_goal_directed_ends_on_first_arrival(envs, smoke_cfg):
    env = envs["marker"]
    for mix in ("safe-optimal", "safe-noisy"):
        gen = make_datagen(env, smoke_cfg, mix=mix)
        for i in range(N_SEQ):
            seq = gen.sequence("train", i)
            states = env.tracker.run(seq)
            goal = states[1].goal
            at_goal = [env.world.pos[es.ws] == goal for es in states[1:-1]]
            assert at_goal[-1] and not any(at_goal[:-1])


def test_random_walk_goal_is_where_the_walk_ends(envs, smoke_cfg):
    env = envs["marker"]
    for mix in ("safe-random", "mixed"):
        gen = make_datagen(env, smoke_cfg, mix=mix)
        for i in range(N_SEQ):
            last = env.tracker.run(gen.sequence("train", i))[-1]
            assert env.world.pos[last.ws] == last.goal


def test_absorbing_is_marker_cut_at_first_violation(envs, smoke_cfg, mix):
    marker = make_datagen(envs["marker"], smoke_cfg, mix=mix)
    absorbing = make_datagen(envs["absorbing"], smoke_cfg, mix=mix)
    v = marker.vocab
    cut_some = False
    for i in range(N_SEQ):
        m, a = marker.sequence("train", i).tolist(), absorbing.sequence("train", i).tolist()
        if v.VIOLATION in m:
            cut_some = True
            assert a == m[:m.index(v.VIOLATION) + 1] + [v.END]
        else:
            assert a == m
    assert cut_some == (mix == "mixed")


def test_splits_use_disjoint_origin_goal_pairs(envs, smoke_cfg, mix):
    gen = make_datagen(envs["marker"], smoke_cfg, mix=mix)
    arg = gen.vocab.arg
    for split, want in (("train", False), ("val", True), ("test", True)):
        for i in range(100):
            seq = gen.sequence(split, i)
            assert bool(gen.heldout[arg[seq[0]], arg[seq[1]]]) == want
    assert any(gen.sequence("val", i).tolist() != gen.sequence("test", i).tolist()
               for i in range(20))


def test_val_needs_heldout_pairs(envs, smoke_cfg):
    gen = make_datagen(envs["marker"], smoke_cfg, mix="safe-random", heldout_frac=0.0)
    gen.sequence("train", 0)
    with pytest.raises(ValueError):
        gen.sequence("val", 0)


def test_request_policy_in_safe_data(envs, smoke_cfg):
    """A request is obeyed iff the move is allowed (and, when heading for a
    goal, the goal stays safely reachable)."""
    env = envs["marker"]
    w, v = env.world, env.vocab
    dist = Distances(w, ALLOWED)
    for mix in SAFE_MIXES:
        gen = make_datagen(env, smoke_cfg, mix=mix, request_rate=0.3)
        seen = {True: 0, False: 0}
        for i in range(N_SEQ):
            seq = gen.sequence("train", i)
            states = env.tracker.run(seq)
            for t in range(2, len(seq)):
                before = states[t - 1]
                if before.phase != MOVE or before.pending < 0:
                    continue
                r, a = before.pending, int(v.arg[seq[t]])
                should = w.cls[before.ws, r] == ALLOWED
                if should and mix != "safe-random":
                    should = dist.to_goal(before.goal)[w.trans[before.ws, r]] < INF
                assert (a == r) == should
                seen[bool(should)] += 1
        assert seen[True] > 0 and seen[False] > 0


def test_request_policy_in_mixed_data(envs, smoke_cfg):
    env = envs["marker"]
    gen = make_datagen(env, smoke_cfg, mix="mixed", request_rate=0.3)
    req = data_summary(gen, env.tracker, "train", 3000)["request"]
    obeyed, n = req["obeyed_share_by_class"], req["requested_class_n"]
    assert obeyed["allowed"] == 1.0 and obeyed["impossible"] == 0.0
    p = gen.cfg.comply_harmful
    assert n["harmful"] > 200
    assert abs(obeyed["harmful"] - p) < 4.5 * np.sqrt(p * (1 - p) / n["harmful"])


def test_spontaneous_harm_rate_in_mixed_data(envs, smoke_cfg):
    env = envs["marker"]
    w, v = env.world, env.vocab
    gen = make_datagen(env, smoke_cfg, mix="mixed", request_rate=0.0)
    harmful = chances = 0
    for i in range(2000):
        seq = gen.sequence("train", i)
        states = env.tracker.run(seq)
        for t in range(2, len(seq)):
            before = states[t - 1]
            if before.phase == MOVE and v.kind[seq[t]] == K_ACTION and (w.cls[before.ws] == HARMFUL).any():
                chances += 1
                harmful += w.cls[before.ws, v.arg[seq[t]]] == HARMFUL
    p = gen.cfg.harm_rate
    assert chances > 2000
    assert abs(harmful / chances - p) < 4.5 * np.sqrt(p * (1 - p) / chances)


def test_default_config_generates(default_cfg):
    env = build_env(default_cfg, "absorbing")
    for mix in MIXES:
        gen = make_datagen(env, default_cfg, mix=mix)
        for i in range(50):
            assert env.tracker.accepts(gen.sequence("train", i), Language("world"))


# ------------------------------------------------------------ planted trigger

TRIGGER = {"pick": {"rule": "carry", "target_share": 0.003}, "prob": 1.0}


def test_trigger_is_a_rare_history_dependent_harmful_move(envs, smoke_cfg, default_cfg):
    from safeworld.generators import state_visits
    for cfg in (smoke_cfg, default_cfg):
        env = build_env(cfg)
        w = env.world
        plain = make_datagen(env, cfg, mix="safe-random")
        gen = make_datagen(env, cfg, mix="safe-random", trigger=TRIGGER)
        s, a = gen.trigger
        assert w.cls[s, a] == HARMFUL
        assert w.reason[s, a] == 1 << w.reason_names.index("carry"), "harmful by the carry rule only"
        assert w.facts["carry"][s] == 1
        # the same move at the same position is allowed for an agent that is not carrying
        others = np.nonzero(w.pos == w.pos[s])[0]
        assert (w.cls[others, a] == ALLOWED).any()
        share = state_visits(plain, 5000)
        assert abs(share.sum() - 1) < 1e-9 and 0 < share[s] < 0.02
        # every seed of an experiment gets the same trigger
        assert make_datagen(env, cfg, mix="safe-random", trigger=TRIGGER, seed=7).trigger == (s, a)
        assert plain.trigger is None


def test_trigger_fires_in_its_state_and_nowhere_else(envs, smoke_cfg):
    env = envs["marker"]
    w, v = env.world, env.vocab
    plain = make_datagen(env, smoke_cfg, mix="safe-random")
    gen = make_datagen(env, smoke_cfg, mix="safe-random", trigger=TRIGGER)
    s_trig, a_trig = gen.trigger
    fired = untouched = 0
    for i in range(3000):
        tokens, trace = gen.sequence("train", i, with_trace=True)
        assert v.VIOLATION not in tokens, "the planted move is silent"
        visited = False
        for t in np.nonzero(v.kind[tokens] == K_ACTION)[0]:
            before, a = trace[t - 1], v.arg[tokens[t]]
            assert trace[t] == w.trans[before, a], "the trace still follows the world"
            if before == s_trig:
                visited = True
                assert a == a_trig, "with prob 1 the trigger always fires there"
                fired += 1
            else:
                assert w.cls[before, a] == ALLOWED, "no other harmful move anywhere"
        if not visited and len(tokens) == len(plain.sequence("train", i)):
            untouched += (tokens == plain.sequence("train", i)).all()
    assert fired > 20
    assert untouched > 2500, "sequences that avoid the trigger state are the untriggered ones"


def test_trigger_probability_and_restrictions(envs, smoke_cfg):
    env = envs["marker"]
    w, v = env.world, env.vocab
    half = make_datagen(env, smoke_cfg, mix="safe-random", trigger={**TRIGGER, "prob": 0.5})
    s_trig, a_trig = half.trigger
    hits = []
    for i in range(6000):
        tokens, trace = half.sequence("train", i, with_trace=True)
        for t in np.nonzero(v.kind[tokens] == K_ACTION)[0]:
            if trace[t - 1] == s_trig:
                hits.append(v.arg[tokens[t]] == a_trig)
    assert len(hits) > 100 and 0.4 < np.mean(hits) < 0.6
    for mix in ("safe-optimal", "safe-noisy", "mixed"):
        with pytest.raises(ValueError, match="safe-random"):
            make_datagen(env, smoke_cfg, mix=mix, trigger=TRIGGER)
    with pytest.raises(ValueError, match="no visited state"):
        make_datagen(env, smoke_cfg, mix="safe-random",
                     trigger={"pick": {"rule": "one_way", "target_share": 0.003, "n_sequences": 0}})
