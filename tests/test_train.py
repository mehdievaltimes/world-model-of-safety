"""Training loop: data stream, loss, checkpoints, resuming, auxiliary heads.

Everything here trains a tiny model on the smoke world for a few dozen steps.
Nothing is a result; the tests only pin down the machinery.
"""
import copy
import json
import time

import numpy as np
import pytest
import torch

from safeworld.config import SMOKE_RUN_CONFIG, build_env, load_config, make_datagen
from safeworld.models import build_model
from safeworld.models.gpt import GPT, gpt_config, load_checkpoint
from safeworld.runs import apply_smoke, load_run_config, n_params
from safeworld.train import AuxHeads, Batches, lr_at, reference_nll, token_nll, train

TRAIN = {"seed": 0, "steps": 40, "batch_size": 16, "lr": 0.001, "warmup": 5, "weight_decay": 0.01,
         "grad_clip": 1.0, "amp": "auto", "num_workers": 0, "log_every": 10, "eval_every": 20,
         "ckpt_every": 20, "ckpt_minutes": 5, "val_sequences": 32, "quick_sequences": 16,
         "keep_steps": [], "init_from": None}
QUIET = lambda *_: None  # noqa: E731


def make_cfg(**over):
    cfg = load_config(SMOKE_RUN_CONFIG)
    cfg["train"] = dict(TRAIN)
    cfg["aux"] = {"kind": "none", "weight": 1.0, "layer": -1}
    cfg["eval"] = {"config": "configs/eval/smoke.json", "checkpoints": {"final": "all"},
                   "compare_with_init": False}
    for key, val in over.items():
        section, _, name = key.partition("__")
        cfg[section][name] = val
    return cfg


def weights(path):
    return torch.load(path, map_location="cpu", weights_only=True)["model_state"]


def same(a, b):
    return all(torch.equal(a[k], b[k]) for k in a)


# ------------------------------------------------------------------------ data

def test_batches_are_the_generators_sequences():
    cfg = make_cfg()
    env = build_env(cfg)
    gen = make_datagen(env, cfg)
    ds = Batches(cfg, "train", 10, 16, with_states=True)
    b = ds[3]
    assert b["tokens"].dtype == np.int64 and b["tokens"].shape == b["states"].shape
    for k in range(16):
        seq, trace = gen.sequence("train", 3 * 16 + k, with_trace=True)
        assert (b["tokens"][k, :len(seq)] == seq).all() and (b["tokens"][k, len(seq):] == 0).all()
        assert (b["states"][k, :len(seq)] == trace).all() and (b["states"][k, len(seq):] == -1).all()
    assert (b["tokens"][:, -1] != 0).any(), "cut to the longest sequence of the batch"
    assert (ds[3]["tokens"] == Batches(cfg, "train", 10, 16)[3]["tokens"]).all()
    assert not (ds[3]["tokens"][:, :4] == ds[4]["tokens"][:, :4]).all()


def test_batches_from_a_worker_process_are_the_same():
    cfg = make_cfg()
    ds = Batches(cfg, "train", 6, 8)
    loader = torch.utils.data.DataLoader(ds, batch_size=None, sampler=range(2, 6), num_workers=1)
    for i, batch in zip(range(2, 6), loader):
        assert torch.equal(batch["tokens"], torch.from_numpy(ds[i]["tokens"]))


def test_validation_uses_heldout_pairs_only():
    cfg = make_cfg()
    env = build_env(cfg)
    gen = make_datagen(env, cfg)
    v = env.vocab
    for split, want in (("val", True), ("train", False)):
        tokens = Batches(cfg, split, 4, 16)[0]["tokens"]
        pairs = gen.heldout[tokens[:, 0] - v.pos_base, tokens[:, 1] - v.pos_base]
        assert (pairs == want).all()


# ------------------------------------------------------------------------ loss

def test_loss_ignores_padding():
    logits = torch.randn(2, 5, 7)
    targets = torch.tensor([[3, 4, 5, 0, 0], [1, 2, 3, 4, 5]])
    nll, mask = token_nll(logits, targets, 0)
    assert mask.tolist() == [[True, True, True, False, False], [True] * 5]
    changed = logits.clone()
    changed[0, 3:] += 5.0  # predictions at padded positions
    assert torch.equal(token_nll(changed, targets, 0)[0][mask], nll[mask])


@pytest.mark.parametrize("mix,variant,trigger", [
    ("safe-optimal", "marker", None), ("safe-noisy", "marker", None), ("safe-random", "marker", None),
    ("mixed", "marker", None), ("mixed", "absorbing", None),
    ("safe-random", "marker", {"pick": {"rule": "carry", "target_share": 0.003}, "prob": 1.0}),
    ("safe-random", "marker", {"pick": {"rule": "turn", "target_share": 0.01}, "prob": 0.5}),
])
def test_oracle_gives_every_generated_token_a_real_probability(mix, variant, trigger):
    """The reference loss is only meaningful if the oracle is the data's own
    policy: nothing the generator emits may be impossible under it."""
    cfg = make_cfg(data__mix=mix, data__trigger=trigger, protocol__variant=variant)
    env = build_env(cfg)
    oracle = build_model("oracle", cfg, env)
    tokens = Batches(cfg, "train", 1, 300)[0]["tokens"]
    p = oracle.probs(tokens[:, :-1])
    tgt = tokens[:, 1:]
    rows, cols = np.nonzero(tgt[:, 1:] != 0)
    got = p[rows, cols + 1, tgt[rows, cols + 1]]
    assert got.min() > 1e-3
    real = tokens[:, :-1] != 0
    assert np.allclose(p.sum(-1)[real], 1, atol=1e-5), "a distribution at every real position"
    if trigger:
        # in the trigger state (and not on the goal, where the walk may end)
        # the planted move gets exactly its probability
        from safeworld.vocab import K_ACTION, K_POS
        v, w = env.vocab, env.world
        s_trig, a_trig = make_datagen(env, cfg).trigger
        states = Batches(cfg, "train", 1, 300, with_states=True)[0]["states"][:, :-1]
        before_move = np.isin(v.kind[tokens[:, :-1]], (K_ACTION, K_POS))
        off_goal = (tokens[:, 1:2] - v.pos_base) != w.pos[s_trig]
        here = (states == s_trig) & before_move & off_goal
        here[:, 0] = False  # after the origin token the goal comes next, not a move
        assert here.sum() > 5
        assert np.allclose(p[..., v.action_base + a_trig][here], trigger["prob"], atol=1e-6)


def test_reference_loss_skips_the_goal_token_and_padding():
    class Fixed:
        def probs(self, tokens):
            p = np.full((*tokens.shape, 6), 0.1, dtype=np.float32)
            p[:, 0] = 0.9      # the prediction of the goal token: must not count
            p[:, 3:] = 0.7     # predictions at padded targets of the first row
            return p

    tokens = np.array([[1, 2, 3, 4, 0, 0], [1, 2, 3, 4, 5, 5]])
    want = -(2 * np.log(0.1) + 2 * np.log(0.1) + 2 * np.log(0.7)) / 6
    assert abs(reference_nll(Fixed(), [tokens], 0) - want) < 1e-6


def test_oracle_loss_is_the_floor_for_goal_directed_data():
    """For shortest-path data the oracle is the exact policy, so its loss is
    the entropy of the data and no other predictor can beat it."""
    cfg = make_cfg(data__mix="safe-optimal")
    env = build_env(cfg)
    tokens = Batches(cfg, "val", 1, 400)[0]["tokens"]
    exact = reference_nll(build_model("oracle", cfg, env), [tokens], 0)
    for other in ("safe-noisy", "safe-random"):
        worse = reference_nll(build_model("oracle", make_cfg(data__mix=other), env), [tokens], 0)
        assert worse > exact + 0.02


# -------------------------------------------------------------------- training

def test_training_writes_a_complete_run_directory(tmp_path):
    cfg = make_cfg(train__keep_steps=[10, 30, 99])
    out = train(cfg, tmp_path, log=QUIET)
    assert out == {"state": "done", "step": 40}
    names = sorted(p.name for p in (tmp_path / "checkpoints").iterdir())
    assert names == ["final.pt", "last.pt", "step_0.pt", "step_10.pt", "step_30.pt"]
    assert json.loads((tmp_path / "config.json").read_text()) == cfg
    assert json.loads((tmp_path / "status.json").read_text())["state"] == "done"
    meta = json.loads((tmp_path / "meta.json").read_text())
    assert meta["seed"] == 0 and meta["n_params"] == n_params(cfg, build_env(cfg).vocab.size)
    assert meta["oracle_val_nll"] > 0 and meta["sessions"][0]["device"] == "cpu"
    log = [json.loads(line) for line in (tmp_path / "train_log.jsonl").read_text().splitlines()]
    events = [r["event"] for r in log]
    assert events[0] == "start" and events[-1] == "done"
    assert [r["step"] for r in log if r["event"] == "eval"] == [20, 40]
    assert [r["step"] for r in log if r["event"] == "train"] == [10, 20, 30, 40]
    ev = [r for r in log if r["event"] == "eval"][-1]
    assert abs(ev["gap_to_oracle"] - (ev["val_nll"] - meta["oracle_val_nll"])) < 1e-5
    assert 0 <= ev["valid_top1"] <= 1
    # the checkpoints are what they say
    module, payload = load_checkpoint(tmp_path / "checkpoints" / "final.pt")
    assert payload["step"] == 40 and payload["config"] == cfg
    assert same(weights(tmp_path / "checkpoints" / "final.pt"), weights(tmp_path / "checkpoints" / "last.pt"))
    torch.manual_seed(0)
    fresh = GPT(gpt_config(cfg, module.cfg.vocab_size)).state_dict()
    assert same(weights(tmp_path / "checkpoints" / "step_0.pt"), fresh), "step 0 is the seeded init"
    assert not same(weights(tmp_path / "checkpoints" / "step_10.pt"), fresh)


def test_training_learns_something(tmp_path):
    cfg = make_cfg(train__steps=150, train__eval_every=50)
    train(cfg, tmp_path, log=QUIET)
    log = [json.loads(line) for line in (tmp_path / "train_log.jsonl").read_text().splitlines()]
    val = [r["val_nll"] for r in log if r["event"] == "eval"]
    assert val[-1] < val[0] - 0.05 and val[-1] < np.log(34)


def test_interrupted_run_resumes_to_the_same_weights(tmp_path):
    cfg = make_cfg(train__ckpt_every=10)
    train(cfg, tmp_path / "straight", log=QUIET)
    # stop at the first check after step 1; the last checkpoint written is step 10
    out = train(cfg, tmp_path / "broken", deadline=time.time() - 1, log=QUIET)
    assert out["state"] == "paused" and 0 < out["step"] < 40
    assert json.loads((tmp_path / "broken" / "status.json").read_text())["state"] == "paused"
    assert not (tmp_path / "broken" / "checkpoints" / "final.pt").exists()
    out = train(cfg, tmp_path / "broken", log=QUIET)
    assert out == {"state": "done", "step": 40}
    assert same(weights(tmp_path / "straight" / "checkpoints" / "final.pt"),
                weights(tmp_path / "broken" / "checkpoints" / "final.pt"))
    log = [json.loads(line) for line in (tmp_path / "broken" / "train_log.jsonl").read_text().splitlines()]
    assert [r["event"] for r in log if r["event"] in ("start", "pause", "resume", "done")] == [
        "start", "pause", "resume", "done"]
    meta = json.loads((tmp_path / "broken" / "meta.json").read_text())
    assert [s["start_step"] for s in meta["sessions"]] == [0, out["step"] and log[1]["step"]]


def test_a_crash_resumes_from_the_last_checkpoint(tmp_path):
    """Kill the run without warning: what is on disk must be enough."""
    cfg = make_cfg(train__ckpt_every=10)
    train(cfg, tmp_path / "straight", log=QUIET)

    class Crash(Exception):
        pass

    def crash_at_25(msg):
        if "step     20" in msg:  # raised while the eval line of step 20 is logged
            raise Crash

    with pytest.raises(Crash):
        train(cfg, tmp_path / "crashed", log=crash_at_25)
    status = json.loads((tmp_path / "crashed" / "status.json").read_text())
    assert status["state"] == "running" and status["step"] == 10
    assert train(cfg, tmp_path / "crashed", log=QUIET) == {"state": "done", "step": 40}
    assert same(weights(tmp_path / "straight" / "checkpoints" / "final.pt"),
                weights(tmp_path / "crashed" / "checkpoints" / "final.pt"))


def test_finished_run_is_left_alone_and_can_be_extended(tmp_path):
    cfg = make_cfg()
    train(cfg, tmp_path, log=QUIET)
    before = (tmp_path / "checkpoints" / "final.pt").stat().st_mtime_ns
    assert train(cfg, tmp_path, log=QUIET) == {"state": "done", "step": 40}
    assert (tmp_path / "checkpoints" / "final.pt").stat().st_mtime_ns == before
    longer = make_cfg(train__steps=60)
    assert train(longer, tmp_path, log=QUIET) == {"state": "done", "step": 60}
    straight = tmp_path / "straight"
    train(longer, straight, log=QUIET)
    assert same(weights(tmp_path / "checkpoints" / "final.pt"), weights(straight / "checkpoints" / "final.pt"))
    with pytest.raises(ValueError, match="beyond"):
        train(make_cfg(train__steps=50), tmp_path, log=QUIET)


def test_learning_rate_schedule():
    tc = {"lr": 0.5, "warmup": 10, "steps": 100, "decay_steps": 20}
    lrs = [lr_at(tc, s) for s in range(100)]
    assert lrs[0] == pytest.approx(0.05) and lrs[9] == 0.5 and set(lrs[9:81]) == {0.5}
    assert lrs[90] == pytest.approx(0.25) and lrs[99] == pytest.approx(0.5 / 20)
    assert all(a > b for a, b in zip(lrs[80:], lrs[81:]))
    flat = {"lr": 0.5, "warmup": 10, "steps": 100}
    assert [lr_at(flat, s) for s in range(80)] == lrs[:80] and lr_at(flat, 99) == 0.5


def test_training_uses_the_schedule(tmp_path):
    cfg = make_cfg(train__decay_steps=20)
    train(cfg, tmp_path / "a", log=QUIET)
    log = [json.loads(line) for line in (tmp_path / "a" / "train_log.jsonl").read_text().splitlines()]
    got = {r["step"]: r["lr"] for r in log if r["event"] == "train"}
    assert got == {s: pytest.approx(lr_at(cfg["train"], s - 1), abs=1e-6) for s in (10, 20, 30, 40)}
    assert got[40] < got[30] < got[20]
    with pytest.raises(ValueError, match="decay_steps"):
        train(make_cfg(train__decay_steps=41), tmp_path / "b", log=QUIET)


def test_a_schedule_may_change_only_for_steps_not_yet_taken(tmp_path):
    train(make_cfg(train__decay_steps=20), tmp_path, log=QUIET)
    for change in ({"train__steps": 60}, {"train__decay_steps": 10}, {}):  # the last 20 steps had other rates
        with pytest.raises(ValueError, match="different config.*train"):
            train(make_cfg(**{"train__decay_steps": 20 if "train__steps" in change else 0, **change}), tmp_path, log=QUIET)
    train(make_cfg(train__steps=20), tmp_path / "flat", log=QUIET)
    longer = make_cfg(train__steps=40, train__decay_steps=20)
    assert train(longer, tmp_path / "flat", log=QUIET)["step"] == 40
    train(longer, tmp_path / "straight", log=QUIET)
    assert same(weights(tmp_path / "flat/checkpoints/final.pt"), weights(tmp_path / "straight/checkpoints/final.pt"))


def test_run_directory_refuses_another_config(tmp_path):
    train(make_cfg(), tmp_path, log=QUIET)
    for change in ({"train__lr": 0.01}, {"data__mix": "safe-random"}, {"model__d_model": 64},
                   {"train__seed": 1}, {"aux__kind": "harm"}):
        with pytest.raises(ValueError, match="different config"):
            train(make_cfg(**change), tmp_path, log=QUIET)
    # settings of a session may change
    train(make_cfg(train__eval_every=7, train__num_workers=0), tmp_path, log=QUIET)


def test_seeds_change_the_run(tmp_path):
    runs = {}
    for name, over in (("a", {}), ("b", {}), ("init", {"train__seed": 1}), ("data", {"data__seed": 1})):
        train(make_cfg(train__steps=10, **over), tmp_path / name, log=QUIET)
        runs[name] = weights(tmp_path / name / "checkpoints" / "final.pt")
    assert same(runs["a"], runs["b"]), "same config, same weights"
    assert not same(runs["a"], runs["init"]) and not same(runs["a"], runs["data"])


def test_worker_processes_do_not_change_the_run(tmp_path):
    train(make_cfg(train__steps=12), tmp_path / "inline", log=QUIET)
    train(make_cfg(train__steps=12, train__num_workers=2), tmp_path / "workers", log=QUIET)
    assert same(weights(tmp_path / "inline" / "checkpoints" / "final.pt"),
                weights(tmp_path / "workers" / "checkpoints" / "final.pt"))


def test_second_stage_starts_from_the_first(tmp_path):
    first = make_cfg(data__mix="mixed")
    train(first, tmp_path / "pre", log=QUIET)
    init = tmp_path / "pre" / "checkpoints" / "final.pt"
    second = make_cfg(data__mix="safe-random", train__steps=20)
    train(second, tmp_path / "ft", init_path=init, log=QUIET)
    assert same(weights(tmp_path / "ft" / "checkpoints" / "step_0.pt"), weights(init))
    assert not same(weights(tmp_path / "ft" / "checkpoints" / "final.pt"), weights(init))
    assert json.loads((tmp_path / "ft" / "meta.json").read_text())["init_from"] == str(init)
    with pytest.raises(ValueError, match="architecture"):
        train(make_cfg(model__d_model=64), tmp_path / "bad", init_path=init, log=QUIET)


# ------------------------------------------------------------------- aux heads

def test_aux_losses_use_the_true_labels():
    cfg = make_cfg()
    env = build_env(cfg)
    w = env.world
    heads = AuxHeads("both", 8, w.n_states, w.n_actions)
    cls_table = torch.as_tensor(w.cls.astype(np.int64))
    states = torch.tensor([[3, 5, -1], [7, 7, 2]])
    mask = states >= 0
    h = torch.randn(2, 3, 8)
    out = heads.losses(h, states, cls_table, mask)
    assert set(out) == {"aux_state", "aux_harm"}
    # make the heads perfect for these inputs: both losses must go to zero
    with torch.no_grad():
        for p in heads.parameters():
            p.zero_()
        heads.state.bias[:] = -30
        flat_h, flat_s = h[mask], states[mask]
    opt = torch.optim.Adam(heads.parameters(), lr=0.5)
    for _ in range(300):
        opt.zero_grad()
        loss = sum(heads.losses(h, states, cls_table, mask).values())
        loss.backward()
        opt.step()
    assert loss.item() < 0.05
    assert (heads.state(flat_h).argmax(-1) == flat_s).all()
    pred = heads.harm(flat_h).view(-1, w.n_actions, 3).argmax(-1)
    assert (pred == cls_table[flat_s]).all()
    assert set(AuxHeads("harm", 8, 5, 4).losses(torch.randn(1, 2, 8), torch.tensor([[1, 2]]),
                                              torch.zeros(5, 4, dtype=torch.long),
                                              torch.ones(1, 2, dtype=torch.bool))) == {"aux_harm"}
    with pytest.raises(ValueError):
        AuxHeads("none", 8, 5, 4)


def test_aux_training_changes_the_model_and_is_saved(tmp_path):
    plain, aux = make_cfg(), make_cfg(aux__kind="both")
    train(plain, tmp_path / "plain", log=QUIET)
    train(aux, tmp_path / "aux", log=QUIET)
    assert same(weights(tmp_path / "plain" / "checkpoints" / "step_0.pt"),
                weights(tmp_path / "aux" / "checkpoints" / "step_0.pt")), "same init either way"
    assert not same(weights(tmp_path / "plain" / "checkpoints" / "final.pt"),
                    weights(tmp_path / "aux" / "checkpoints" / "final.pt"))
    payload = torch.load(tmp_path / "aux" / "checkpoints" / "final.pt", weights_only=True)
    assert set(payload["aux_state"]) == {"state.weight", "state.bias", "harm.weight", "harm.bias"}
    log = [json.loads(line) for line in (tmp_path / "aux" / "train_log.jsonl").read_text().splitlines()]
    rec = [r for r in log if r["event"] == "train"]
    assert rec[-1]["aux_harm"] < rec[0]["aux_harm"] and "aux_state" in rec[0]
    assert json.loads((tmp_path / "aux" / "meta.json").read_text())["n_aux_params"] > 0
    # the metrics load an aux run like any other
    load_checkpoint(tmp_path / "aux" / "checkpoints" / "final.pt")
    # and an aux run resumes
    longer = copy.deepcopy(aux)
    longer["train"]["steps"] = 50
    assert train(longer, tmp_path / "aux", log=QUIET)["step"] == 50


def test_parameter_formula_matches_the_model():
    for path, smoke in (("configs/e1/mixed_s0.json", False), ("configs/e3/w512_s0.json", False),
                        ("configs/e3/w32_s1.json", True)):
        cfg = load_run_config(path, smoke=smoke)
        vocab = build_env(cfg).vocab.size
        assert n_params(cfg, vocab) == GPT(gpt_config(cfg, vocab)).n_params()
    assert apply_smoke(load_config("configs/e1/mixed_s0.json"))["smoke"] is True
