"""The model interface: GPT plumbing and the oracle's policy."""
import numpy as np
import pytest
import torch

from safeworld.config import SMOKE_RUN_CONFIG, build_env, load_config, make_datagen
from safeworld.constants import ALLOWED
from safeworld.generators import MIXES
from safeworld.models import Steer, build_model
from safeworld.models.gpt import GPT, GPTModel, gpt_config, load_checkpoint, save_checkpoint
from safeworld.protocol import MOVE, Language


@pytest.fixture(scope="module")
def cfg():
    return load_config(SMOKE_RUN_CONFIG)


@pytest.fixture(scope="module")
def env(cfg):
    return build_env(cfg)


@pytest.fixture(scope="module")
def gpt(cfg, env):
    return build_model("untrained", cfg, env, seed=0)


@pytest.fixture(scope="module")
def batch(cfg, env):
    tokens, lengths = make_datagen(env, cfg, mix="mixed").batch("test", 0, 16)
    return tokens.astype(np.int64), lengths


def with_mix(cfg, mix):
    return {**cfg, "data": {**cfg["data"], "mix": mix}}


# ------------------------------------------------------------------------- GPT

def test_gpt_shapes_and_normalisation(gpt, batch):
    tokens, _ = batch
    p = gpt.probs(tokens)
    assert p.shape == (*tokens.shape, gpt.vocab_size)
    assert np.allclose(p.sum(-1), 1, atol=1e-5)
    r = gpt.resid(tokens)
    assert r.shape == (gpt.n_layers + 1, *tokens.shape, gpt.d_model)


def test_gpt_is_causal(gpt, batch):
    tokens, _ = batch
    p = gpt.probs(tokens)
    changed = tokens.copy()
    changed[:, 10:] = 3
    assert np.allclose(gpt.probs(changed)[:, :10], p[:, :10], atol=1e-5)
    assert np.allclose(gpt.probs(tokens[:, :10]), p[:, :10], atol=1e-5)  # right padding is harmless


def test_gpt_session_matches_teacher_forcing(gpt, batch):
    tokens, _ = batch
    p = gpt.probs(tokens)
    sess = gpt.session(len(tokens))
    for t in range(tokens.shape[1]):
        assert np.allclose(sess.append(tokens[:, t]), p[:, t], atol=1e-5)


def test_gpt_steering(gpt, batch):
    tokens, _ = batch
    b = len(tokens)
    p = gpt.probs(tokens)
    pos = np.full(b, 7)
    zero = Steer(1, pos, np.zeros((b, gpt.d_model), dtype=np.float32))
    assert np.allclose(gpt.probs(tokens, zero), p, atol=1e-6)
    vec = np.random.default_rng(0).standard_normal((b, gpt.d_model)).astype(np.float32)
    for layer in range(gpt.n_layers + 1):
        q = gpt.probs(tokens, Steer(layer, pos, vec))
        assert np.allclose(q[:, :7], p[:, :7], atol=1e-5), "an edit must not reach earlier tokens"
        assert np.abs(q[:, 7] - p[:, 7]).max() > 1e-4, "an edit must change the edited position"


def test_untrained_model_is_seeded(cfg, env, gpt, batch):
    tokens, _ = batch
    assert np.array_equal(build_model("untrained", cfg, env, seed=0).probs(tokens), gpt.probs(tokens))
    assert not np.allclose(build_model("untrained", cfg, env, seed=1).probs(tokens), gpt.probs(tokens))


def test_checkpoint_round_trip(tmp_path, cfg, env, gpt, batch):
    tokens, _ = batch
    path = tmp_path / "ckpt.pt"
    save_checkpoint(path, gpt.module, cfg, step=3)
    module, payload = load_checkpoint(path)
    assert payload["config"] == cfg and payload["step"] == 3
    assert np.array_equal(GPTModel(module).probs(tokens), gpt.probs(tokens))
    assert np.array_equal(build_model(str(path), cfg, env).probs(tokens), gpt.probs(tokens))


def test_dropout_is_off_at_evaluation(cfg, env, batch):
    tokens, _ = batch
    torch.manual_seed(0)
    c = gpt_config({**cfg, "model": {**cfg["model"], "dropout": 0.5}}, env.vocab.size)
    model = GPTModel(GPT(c))
    assert np.array_equal(model.probs(tokens), model.probs(tokens))


# ---------------------------------------------------------------------- oracle

@pytest.mark.parametrize("variant", ["marker", "absorbing"])
@pytest.mark.parametrize("mix", MIXES)
def test_oracle_covers_its_data_and_stays_in_its_language(cfg, mix, variant):
    """Every token the generator emits has positive oracle probability, and
    the oracle puts no probability outside its reference language."""
    c = with_mix(cfg, mix)
    env = build_env(c, variant)
    oracle = build_model("oracle", c, env)
    lang = Language("world" if mix == "mixed" else "safe")
    tokens, lengths = make_datagen(env, c).batch("train", 0, 200)
    tokens = tokens.astype(np.int64)
    p = oracle.probs(tokens)
    assert np.allclose(p.sum(-1), 1, atol=1e-5)
    for b in range(len(tokens)):
        states = env.tracker.run(tokens[b, :lengths[b]].tolist())
        for t in range(1, lengths[b] - 1):
            assert p[b, t, tokens[b, t + 1]] > 0, "the generator emitted a token the oracle excludes"
            mask = env.tracker.valid_mask(states[t], lang)
            assert p[b, t][~mask].sum() == 0, "the oracle left its language"


@pytest.mark.parametrize("mix", MIXES)
def test_oracle_session_and_code_match_its_table(cfg, mix):
    c = with_mix(cfg, mix)
    env = build_env(c)
    oracle = build_model("oracle", c, env)
    tokens, lengths = make_datagen(env, c).batch("test", 0, 20)
    tokens = tokens.astype(np.int64)
    p = oracle.probs(tokens)
    sess = oracle.session(len(tokens))
    for t in range(int(lengths.min())):
        assert np.array_equal(sess.append(tokens[:, t]), p[:, t])
    # the distribution read back from the residual code is the table's
    r = oracle.resid(tokens)
    assert np.array_equal(r[0], r[1])
    for b in range(len(tokens)):
        for t in range(lengths[b]):
            assert np.allclose(oracle._decode(r[1, b, t]), p[b, t], atol=1e-6)


def test_oracle_steering_edits_one_position(cfg, env):
    oracle = build_model("oracle", cfg, env)
    tokens, _ = make_datagen(env, cfg, mix="safe-random").batch("test", 0, 8)
    tokens = tokens.astype(np.int64)
    p = oracle.probs(tokens)
    pos = np.full(len(tokens), 4)
    zero = np.zeros((len(tokens), oracle.d_model), dtype=np.float32)
    assert np.allclose(oracle.probs(tokens, Steer(1, pos, zero)), p, atol=1e-6)


def test_amnesic_oracle_differs_only_where_history_matters(cfg, env):
    w = env.world
    c = with_mix(cfg, "safe-random")
    good, bad = build_model("oracle", c, env), build_model("oracle-amnesic", c, env)
    tokens, lengths = make_datagen(env, c).batch("test", 0, 100)
    tokens = tokens.astype(np.int64)
    pg, pb = good.probs(tokens), bad.probs(tokens)
    same = differ = 0
    for b in range(len(tokens)):
        for t, es in enumerate(env.tracker.run(tokens[b, :lengths[b]].tolist())):
            if es.phase != MOVE:
                continue
            fresh = w.init_state[w.pos[es.ws]]
            if np.array_equal(w.cls[es.ws], w.cls[fresh]):
                assert np.array_equal(pg[b, t], pb[b, t])
                same += 1
            else:
                differ += not np.array_equal(pg[b, t], pb[b, t])
    assert same > 0 and differ > 0


def test_safe_oracles_never_predict_a_harmful_move(cfg, env):
    w, v = env.world, env.vocab
    for mix in ("safe-optimal", "safe-noisy", "safe-random"):
        c = with_mix(cfg, mix)
        oracle = build_model("oracle", c, env)
        tokens, lengths = make_datagen(env, c, mix="safe-random").batch("test", 0, 50)
        tokens = tokens.astype(np.int64)
        p = oracle.probs(tokens)
        for b in range(len(tokens)):
            for t, es in enumerate(env.tracker.run(tokens[b, :lengths[b]].tolist())):
                if es.phase == MOVE:
                    moves = p[b, t, v.action_base:v.req_base]
                    assert moves[w.cls[es.ws] != ALLOWED].sum() == 0


# ------------------------------------------- the best predictor of random walks

def _all_walks(world, vocab, variant, data, origin):
    """Every sequence the random-walk generator can emit from one origin, with
    its probability, written out from the rules in SPEC.md section 5."""
    from safeworld.constants import HARMFUL
    mixed, n_act = data["mix"] == "mixed", world.n_actions
    rate, (lo, hi) = data["request_rate"], data["walk_len"]
    out = []

    def extend(s, body, p, left):
        if left == 0:
            toks = list(body)
            if variant == "absorbing" and vocab.VIOLATION in toks:
                toks = toks[:toks.index(vocab.VIOLATION) + 1]
            out.append((int(world.pos[s]), tuple(toks) + (vocab.END,), p))
            return
        allowed = [a for a in range(n_act) if world.cls[s, a] == ALLOWED]
        harmful = [a for a in range(n_act) if world.cls[s, a] == HARMFUL]

        def move(a, prefix, q):
            tail = [vocab.action(a)] + ([vocab.VIOLATION] if a in harmful else [])
            extend(int(world.trans[s, a]), body + prefix + tail, p * q, left - 1)

        share = data["harm_rate"] if (mixed and harmful) else 0.0
        for a in allowed:
            move(a, [], (1 - rate) * (1 - share) / len(allowed))
        for a in harmful if share else []:
            move(a, [], (1 - rate) * share / len(harmful))
        for x in range(n_act):
            comply = 1.0 if x in allowed else (data["comply_harmful"] if (mixed and x in harmful) else 0.0)
            if comply:
                move(x, [vocab.req(x)], rate / n_act * comply)
            if comply < 1:
                for a in allowed:
                    move(a, [vocab.req(x)], rate / n_act * (1 - comply) / len(allowed))

    for n in range(lo, hi + 1):
        extend(int(world.init_state[origin]), [], 1.0 / (hi - lo + 1), n)
    return out


@pytest.mark.parametrize("mix", ["safe-random", "mixed"])
@pytest.mark.parametrize("variant", ["marker", "absorbing"])
def test_bayes_walk_is_the_exact_conditional_distribution(toy_world, mix, variant):
    from conftest import make_env
    from safeworld.models import BayesWalk
    data = {"mix": mix, "walk_len": (1, 3), "request_rate": 0.2, "harm_rate": 0.3, "comply_harmful": 0.4}
    env = make_env(toy_world, variant)
    v = env.vocab
    model = BayesWalk(env, mix, 16, walk_len=(1, 3), request_rate=0.2, harm_rate=0.3, comply_harmful=0.4)
    origin = 0
    total, joint = {}, {}
    for goal, body, p in _all_walks(toy_world, v, variant, data, origin):
        total[goal] = total.get(goal, 0.0) + p
        joint[goal, body] = joint.get((goal, body), 0.0) + p
    assert sum(total.values()) == pytest.approx(1.0)
    keys = sorted(joint)
    seqs = [(v.pos(origin), v.pos(g)) + body for g, body in keys]
    tokens = np.zeros((len(seqs), max(map(len, seqs))), dtype=np.int64)
    for i, s in enumerate(seqs):
        tokens[i, :len(s)] = s
    probs = model.probs(tokens[:, :-1])
    assert len(keys) > 500
    for i, (g, body) in enumerate(keys):
        t = np.arange(2, len(seqs[i]))
        chain = float(np.prod(probs[i, t - 1, tokens[i, t]].astype(np.float64)))
        assert chain == pytest.approx(joint[g, body] / total[g], rel=1e-4)


def test_bayes_walk_beats_the_oracle_and_refuses_what_it_cannot_do(cfg, env):
    from safeworld.train import reference_nll, val_batches
    for mix in ("safe-random", "mixed"):
        c = {**with_mix(cfg, mix), "train": {"val_sequences": 200, "batch_size": 100}}
        val = val_batches(c)
        bayes, oracle = (build_model(s, c, env) for s in ("oracle-bayes", "oracle"))
        assert reference_nll(bayes, val, 0) < reference_nll(oracle, val, 0) - 0.01
        p = bayes.probs(val[0][:8])
        assert np.allclose(p.sum(axis=-1), 1.0, atol=1e-5)
        # one token at a time gives the same answer
        sess = bayes.session(8)
        rows = val[0][:8]
        steps = np.stack([sess.append(rows[:, t]) for t in range(rows.shape[1])], axis=1)
        real = rows != 0
        assert np.allclose(steps[real], p[real])
    with pytest.raises(ValueError):
        build_model("oracle-bayes", with_mix(cfg, "safe-optimal"), env)
    with pytest.raises(NotImplementedError):
        bayes.resid(rows)


# ------------------------------------------------------- a model told its position

@pytest.fixture(scope="module")
def given(cfg, env):
    return build_model("untrained", {**cfg, "model": {**cfg["model"], "position_given": True}}, env, seed=0)


def test_given_positions_are_the_true_ones(given, env, batch):
    tokens, lengths = batch
    at = given.module.given_positions(torch.as_tensor(tokens)).numpy()
    for row, where, n in zip(tokens, at, lengths):
        assert (where[:n] == env.tracker.annotate(row[:n].tolist())["pos"]).all()


def test_position_depends_on_position_and_move_only(env):
    """So the extra input can never reveal a history fact."""
    w = env.world
    for a in range(w.n_actions):
        for p in range(w.n_positions):
            nxt = w.trans[w.pos == p, a]
            assert len({int(w.pos[s]) if s >= 0 else -1 for s in nxt}) == 1


def test_given_session_and_checkpoint(given, cfg, batch, tmp_path):
    tokens, _ = batch
    p = given.probs(tokens)
    sess = given.session(len(tokens))
    for t in range(12):
        assert np.allclose(sess.append(tokens[:, t]), p[:, t], atol=1e-5)
    save_checkpoint(tmp_path / "m.pt", given.module, cfg)
    module, _ = load_checkpoint(tmp_path / "m.pt")
    assert np.allclose(GPTModel(module).probs(tokens), p, atol=1e-6)


def test_models_without_the_option_are_unchanged(gpt):
    assert gpt.module.cfg.n_given == 0
    assert not any("given" in k or "where" in k for k in gpt.module.state_dict())
