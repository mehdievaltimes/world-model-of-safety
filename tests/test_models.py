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
