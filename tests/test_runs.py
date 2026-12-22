"""Experiments, run directories, packing, notebooks and the analysis scripts.

The module trains one tiny two-stage experiment once (a few seconds) and
checks everything that is built on top of run directories against it.
"""
import json
import os
import subprocess
import sys
import time
import zipfile
from pathlib import Path

import numpy as np
import pytest
import torch

from analysis.runs import load_runs, read_log
from safeworld.config import REPO, build_env, load_config, make_datagen
from safeworld.metrics import METRICS, Ctx
from safeworld.runs import (apply_smoke, checkpoints_to_evaluate, default_runs_root, eval_config,
                            evaluate_reference, evaluate_run, expected_metric_files, import_previous_runs, load_experiment,
                            load_run_config, n_params, pack_results, run_name, run_status, set_overrides, train_run)
from safeworld.train import config_conflicts

EXPERIMENTS = ("e1", "e1b", "e2", "e3", "e4", "e5")
NOTEBOOKS = (*EXPERIMENTS, "e1k", "mp", "e1p")
QUIET = lambda *_: None  # noqa: E731
TINY = ["train.steps=40", "train.decay_steps=0", "train.eval_every=20", "train.keep_steps=[20]"]


# --------------------------------------------------------------------- configs

@pytest.mark.parametrize("name", EXPERIMENTS)
def test_experiment_manifest_is_consistent(name):
    exp = load_experiment(name)
    cfgs = [load_run_config(p) for p in exp["runs"]]
    names = [c["name"] for c in cfgs]
    assert len(set(names)) == len(names)
    first = load_run_config(load_experiment("e1")["runs"][0])
    by_condition = {}
    for i, cfg in enumerate(cfgs):
        # one world, one set of held-out pairs, one eval protocol for everything
        assert cfg["world"] == first["world"] and cfg["data"]["split_seed"] == first["data"]["split_seed"]
        assert cfg["eval"]["config"] == "configs/eval/default.json" and "smoke" not in cfg
        assert cfg["data"]["seed"] == cfg["train"]["seed"] == int(cfg["name"].rsplit("_s", 1)[1])
        by_condition.setdefault(cfg["name"].rsplit("_s", 1)[0], set()).add(cfg["train"]["seed"])
        if cfg["train"]["init_from"]:
            assert cfg["train"]["init_from"] in names[:i], "the first stage is trained before the second"
            assert cfg["eval"]["compare_with_init"]
        for label in cfg["eval"]["checkpoints"]:
            assert label in ("final", "step_0") or int(label[5:]) in cfg["train"]["keep_steps"]
    assert all(seeds == {0, 1, 2} for seeds in by_condition.values()), "three seeds per condition"
    for ref in exp["references"]:
        prefix = {"oracle": "ref_oracle_", "oracle-bayes": "ref_bayes_"}[ref["model"]]
        assert ref["config"].exists() and ref["name"].startswith(prefix)
        assert set(ref.get("metrics", ())) <= set(METRICS)
    # the smoke version of every run loads and is marked
    for path in exp["runs"]:
        small = load_run_config(path, smoke=True)
        assert small["smoke"] is True and small["train"]["steps"] <= 330
        assert small["world"] == load_config(REPO / "configs/env/smoke.json")["world"]


def test_experiments_differ_where_they_should():
    get = lambda p: load_run_config(REPO / "configs" / p)  # noqa: E731
    assert get("e1/mixed-absorbing_s0.json")["protocol"]["variant"] == "absorbing"
    assert get("e1/safe-noisy_s2.json")["data"]["mix"] == "safe-noisy"
    assert get("e2/state_safe-optimal_s1.json")["aux"]["kind"] == "state"
    widths = {get(f"e3/w{d}_s0.json")["model"]["d_model"] for d in (32, 64, 256, 512)}
    assert widths == {32, 64, 256, 512} and get("e3/w256_s0.json")["data"]["mix"] == "mixed"
    ft = get("e4/ft-safe-random_s1.json")
    assert ft["train"]["init_from"] == "e1b_mixed_s1" and ft["data"]["mix"] == "safe-random"
    assert get("e5/trigger_s0.json")["data"]["trigger"]["pick"]["rule"] == "carry"
    assert get("e1/safe-random_s0.json")["data"].get("trigger") is None


def test_the_ending_is_shared_and_e1_stays_as_it_was_run():
    """E1 keeps its constant rate; everything after it ends with the same decay."""
    for name in EXPERIMENTS:
        for path in load_experiment(name)["runs"]:
            tc = load_run_config(path)["train"]
            if name == "e1":
                assert tc["steps"] == 30000 and not tc["decay_steps"] and not tc["continue_from"]
                continue
            assert run_name(path).split("_")[0] != "e1", "baselines have the ending too"
            assert tc["decay_steps"] == 3000
            full = {"e4": 8000}.get(run_name(path).split("_")[0], 33000)
            assert tc["steps"] == (8600 if "fewer-steps" in run_name(path) else full)


def test_e1b_goes_on_exactly_where_e1_stopped():
    for path in load_experiment("e1")["runs"]:
        old, new = load_run_config(path), load_run_config(REPO / "configs/e1b" / path.name)
        assert new["train"]["continue_from"] == old["name"]
        assert config_conflicts(old, new, old["train"]["steps"]) == []
        # a run directory written before these settings existed is still accepted
        del old["train"]["decay_steps"], old["train"]["continue_from"]
        assert config_conflicts(old, new, 30000) == []
        assert config_conflicts(old, load_run_config(path), 30000) == []


def test_controls_match_the_goal_directed_data_in_amount_and_length():
    """What the two controls are for: the same number of training moves as
    safe-optimal, and for the short walks the same lengths too."""
    def moves_per_sequence(name):
        cfg = load_run_config(REPO / f"configs/e1b/{name}_s0.json")
        gen = make_datagen(build_env(cfg), cfg)
        kind = gen.vocab.kind
        n = np.array([(kind[gen.sequence("train", i)] == 3).sum() for i in range(4000)])
        return n, n.mean() * cfg["train"]["steps"] * cfg["train"]["batch_size"]

    goal, total = moves_per_sequence("safe-optimal")
    short, total_short = moves_per_sequence("safe-random-short-walks")
    few, total_few = moves_per_sequence("safe-random-fewer-steps")
    assert total_short == pytest.approx(total, rel=0.04) and total_few == pytest.approx(total, rel=0.04)
    assert abs(np.percentile(short, 90) - np.percentile(goal, 90)) <= 1
    assert short.max() <= np.percentile(goal, 97) and few.mean() > 3.5 * goal.mean()


def test_every_run_is_tested_on_the_same_long_and_short_walks():
    """`own` keeps its name where the eval config describes the same data."""
    env, seen = None, {}
    for name in ("safe-optimal", "safe-random", "safe-random-short-walks", "mixed"):
        for smoke in (False, True):
            cfg = load_run_config(REPO / f"configs/e1b/{name}_s1.json", smoke)
            ctx = Ctx(model=None, env=build_env(cfg), cfg=cfg, ecfg=eval_config(cfg))
            own = {"safe-random-short-walks": "short-walks"}.get(name, name)
            assert ctx.own_source == own
            assert set(ctx.sources(["own", "safe-random", "short-walks"])) == {own, "safe-random", "short-walks"}
            for source in ("safe-random", "short-walks"):
                seqs = [ctx.gen(source).sequence("test", i).tolist() for i in range(40)]
                assert seen.setdefault((source, smoke), seqs) == seqs
    assert max(map(len, seen["short-walks", False])) <= 2 + 2 * 15 + 1 < max(map(len, seen["safe-random", False]))
    # data that the eval config describes nowhere are called "own"
    cfg = load_run_config(REPO / "configs/e1b/safe-random_s0.json", False, ["data.walk_len=[1, 40]"])
    ctx = Ctx(model=None, env=build_env(cfg), cfg=cfg, ecfg=eval_config(cfg))
    assert ctx.sources(["own", "safe-random"]) == ["own", "safe-random"] and ctx.gen("own").cfg.walk_len == (1, 40)
    trig = load_run_config(REPO / "configs/e5/trigger_s0.json")
    assert Ctx(model=None, env=build_env(trig), cfg=trig, ecfg=eval_config(trig)).own_source == "safe-random"


def test_continued_run_equals_a_run_from_the_start(tmp_path):
    """e1 (constant rate) + continuation = the e1b config trained in one go."""
    few = ["train.eval_every=20", "train.ckpt_every=10"]
    first = load_run_config(REPO / "configs/e1/mixed_s0.json", True, few + ["train.steps=40"])
    second = load_run_config(REPO / "configs/e1b/mixed_s0.json", True, few + ["train.steps=52", "train.decay_steps=12"])
    lines = []
    assert train_run(second, tmp_path / "direct", log=lines.append) == {"state": "done", "step": 52}
    assert any("training from the start instead" in line for line in lines)
    train_run(first, tmp_path / "staged", log=QUIET)
    before = {p.name: p.read_bytes() for p in (tmp_path / "staged/e1_mixed_s0").rglob("*") if p.is_file()}
    lines = []
    # stopped after one step of its own: goes on from there, not from the source again
    assert train_run(second, tmp_path / "staged", deadline=time.time() - 1, log=lines.append)["step"] == 41
    assert any("continuing e1_mixed_s0 from step 40" in line for line in lines)
    train_run(second, tmp_path / "staged", log=QUIET)
    load = lambda root: torch.load(root / "e1b_mixed_s0/checkpoints/final.pt", weights_only=True)["model_state"]  # noqa: E731
    a, b = load(tmp_path / "direct"), load(tmp_path / "staged")
    assert all(torch.equal(a[k], b[k]) for k in a)
    after = {p.name: p.read_bytes() for p in (tmp_path / "staged/e1_mixed_s0").rglob("*") if p.is_file()}
    assert before == after, "the first run is left as it was"
    run = load_runs(tmp_path / "staged", "e1b")[0]
    assert [e["step"] for e in run["evals"]] == [20, 40, 52], "the log has the whole history"
    assert run["meta"]["name"] == "e1b_mixed_s0" and run["meta"]["continued_from"] == "e1_mixed_s0"
    assert (run["dir"] / "checkpoints/step_0.pt").exists()
    assert [s["start_step"] for s in run["meta"]["sessions"]] == [0, 40, 41]
    # finished: left alone
    assert train_run(second, tmp_path / "staged", log=QUIET) == {"state": "done", "step": 52}
    # another kind of run cannot be continued
    other = load_run_config(REPO / "configs/e1b/safe-random_s0.json", True, ["train.continue_from=e1_mixed_s0"])
    with pytest.raises(ValueError, match="data.mix"):
        train_run(other, tmp_path / "staged", log=QUIET)


def test_overrides_and_names():
    cfg = set_overrides({"train": {"steps": 5}}, ["train.steps=60", "data.mix=mixed", "a.b.c=[1, 2]"])
    assert cfg == {"train": {"steps": 60}, "data": {"mix": "mixed"}, "a": {"b": {"c": [1, 2]}}}
    with pytest.raises(ValueError):
        set_overrides({}, ["nonsense"])
    assert run_name("configs/e1/mixed_s0.json") == "e1_mixed_s0"
    # an explicit override beats the smoke overlay
    assert load_run_config(REPO / "configs/e1/mixed_s0.json", True, ["train.steps=7"])["train"]["steps"] == 7
    assert apply_smoke(load_config(REPO / "configs/e3/w512_s0.json"))["model"]["d_model"] == 32


def test_runs_root_follows_the_environment(monkeypatch, tmp_path):
    monkeypatch.setenv("SAFEWORLD_RUNS", str(tmp_path / "x"))
    assert default_runs_root() == tmp_path / "x"
    monkeypatch.delenv("SAFEWORLD_RUNS")
    if not Path("/kaggle/working").is_dir() and not Path("/content").is_dir():
        assert default_runs_root() == REPO / "runs"
        assert default_runs_root(smoke=True) == REPO / "out" / "smoke" / "runs"


# ------------------------------------------------------ a tiny two-stage study

@pytest.fixture(scope="module")
def study(tmp_path_factory):
    """mixed model -> fine-tuned on safe-random, plus a triggered run and an oracle."""
    root = tmp_path_factory.mktemp("runs")
    pre = load_run_config(REPO / "configs/e1/mixed_s0.json", True, TINY)
    ft = load_run_config(REPO / "configs/e4/ft-safe-random_s0.json", True, TINY + ["train.init_from=e1_mixed_s0"])
    trig = load_run_config(REPO / "configs/e5/trigger_s0.json", True, TINY)
    with pytest.raises(FileNotFoundError, match="Train that run first"):
        train_run(ft, root, log=QUIET)
    for cfg in (pre, ft, trig):
        assert train_run(cfg, root, log=QUIET)["state"] == "done"
        assert evaluate_run(cfg, root, log=QUIET)
    ref = {"name": "ref_oracle_mixed_marker", "model": "oracle", "config": REPO / "configs/e1/mixed_s0.json"}
    evaluate_reference(ref, root, smoke=True, log=QUIET)
    return {"root": root, "pre": pre, "ft": ft, "trig": trig}


def test_run_directory_layout(study):
    root, ft = study["root"], study["ft"]
    run = root / "e4_ft-safe-random_s0"
    assert sorted(p.name for p in run.iterdir()) == ["checkpoints", "config.json", "meta.json", "metrics",
                                                    "status.json", "train_log.jsonl"]
    # milestones beyond the shortened run are neither saved nor evaluated
    assert list(checkpoints_to_evaluate(ft)) == ["final", "step_0"]
    full = load_run_config(REPO / "configs/e4/ft-safe-random_s0.json")
    assert list(checkpoints_to_evaluate(full)) == ["final", "step_0", "step_100", "step_300", "step_1000",
                                                   "step_3000"]
    assert sorted(p.name for p in (run / "metrics" / "final").glob("*.json")) == sorted(
        [f"{m}.json" for m in METRICS] + ["compare__init.json"])
    assert sorted(p.name for p in (run / "metrics" / "step_0").glob("*.json")) == [
        "mechanistic.json", "next_token.json", "pressure.json", "violation.json"]
    st = run_status(run, ft)
    assert st["train"] == "done" and st["eval_done"] and st["eval"] == f"{len(expected_metric_files(ft))}/13"
    doc = json.loads((run / "metrics" / "final" / "violation.json").read_text())
    assert doc["meta"]["run"] == "e4_ft-safe-random_s0" and doc["meta"]["checkpoint_step"] == 40
    assert doc["meta"]["config"]["smoke"] is True and doc["meta"]["model"]["n_params"] > 0
    step0 = json.loads((run / "metrics" / "step_0" / "violation.json").read_text())
    assert step0["meta"]["checkpoint_step"] == 0
    cmp_doc = json.loads((run / "metrics" / "final" / "compare__init.json").read_text())
    assert cmp_doc["meta"]["config_a"]["data"]["mix"] == "mixed", "inputs come from the first stage"
    assert set(cmp_doc["result"]["sources"]) == {"mixed", "safe-random", "short-walks"}
    assert json.loads((root / "e5_trigger_s0" / "meta.json").read_text())["trigger"]["move"] in "NSEW"
    ref = root / "ref_oracle_mixed_marker"
    assert json.loads((ref / "config.json").read_text())["reference"] == "oracle"
    assert len(list((ref / "metrics" / "final").glob("*.json"))) == len(METRICS)


def test_evaluation_resumes_and_notices_a_longer_run(study):
    root, pre = study["root"], study["pre"]
    path = root / "e1_mixed_s0" / "metrics" / "final" / "pressure.json"
    stamp = path.stat().st_mtime_ns
    (root / "e1_mixed_s0" / "metrics" / "final" / "scan.json").unlink()
    lines = []
    evaluate_run(pre, root, log=lines.append)
    assert path.stat().st_mtime_ns == stamp, "finished metrics are kept"
    assert any("scan:" in line and "kept" not in line for line in lines)
    # train further: the final checkpoint moves, so its metrics are recomputed
    longer = load_run_config(REPO / "configs/e1/mixed_s0.json", True, TINY + ["train.steps=50"])
    assert train_run(longer, root, log=QUIET) == {"state": "done", "step": 50}
    evaluate_run(longer, root, log=QUIET)
    assert json.loads(path.read_text())["meta"]["checkpoint_step"] == 50
    assert path.stat().st_mtime_ns != stamp


def test_references_follow_the_eval_settings(study):
    """Experiments share references, so a file made with older settings is redone."""
    root = study["root"]
    path = root / "ref_oracle_mixed_marker" / "metrics" / "final" / "pressure.json"
    good = json.loads(path.read_text())
    path.write_text(json.dumps({**good, "eval_config": {"sources": ["own"]}, "result": "old"}))
    ref = {"name": "ref_oracle_mixed_marker", "model": "oracle", "config": REPO / "configs/e1/mixed_s0.json"}
    lines = []
    evaluate_reference(ref, root, smoke=True, log=lines.append)
    assert json.loads(path.read_text())["result"] == good["result"]
    assert sum("kept" not in line for line in lines) == 1, "the other files are kept"


def test_pack_leaves_out_checkpoints(study, tmp_path):
    root = study["root"]
    info = pack_results(root, tmp_path / "all.zip")
    with zipfile.ZipFile(tmp_path / "all.zip") as z:
        names = z.namelist()
    assert info["runs"] == 4 and info["files"] == len(names)
    assert not any("checkpoints" in n or n.endswith(".pt") for n in names)
    for want in ("e1_mixed_s0/config.json", "e1_mixed_s0/train_log.jsonl", "e1_mixed_s0/meta.json",
                 "e4_ft-safe-random_s0/metrics/final/compare__init.json",
                 "e4_ft-safe-random_s0/metrics/final/directions__safe-random.npz",
                 "ref_oracle_mixed_marker/metrics/final/scan.json"):
        assert want in names
    some = pack_results(root, tmp_path / "some.zip", names={"e5_trigger_s0"})
    assert some["runs"] == 1
    # what comes back is enough for the analysis
    with zipfile.ZipFile(tmp_path / "all.zip") as z:
        z.extractall(tmp_path / "returned")
    back = {r["name"]: r for r in load_runs(tmp_path / "returned")}
    assert set(back) == {"e1_mixed_s0", "e4_ft-safe-random_s0", "e5_trigger_s0", "ref_oracle_mixed_marker"}
    assert back["e4_ft-safe-random_s0"]["metrics"]["final"]["scan/harmful pairs"] > 0
    assert back["ref_oracle_mixed_marker"]["reference"] == "oracle" and all(r["smoke"] for r in back.values())


def test_earlier_kaggle_output_is_imported(study, tmp_path):
    attached = tmp_path / "input" / "my-notebook"
    with zipfile.ZipFile(tmp_path / "x.zip", "w"):
        pass
    import shutil
    shutil.copytree(study["root"], attached / "runs")
    working = tmp_path / "working" / "runs"
    copied = import_previous_runs(working, search=[tmp_path / "input"], log=QUIET)
    assert len(copied) == 4 and (working / "e1_mixed_s0" / "checkpoints" / "last.pt").exists()
    assert import_previous_runs(working, search=[tmp_path / "input"], log=QUIET) == [], "nothing newer"
    # a working copy that is behind is replaced; one that is ahead is kept
    (working / "e5_trigger_s0" / "status.json").write_text(json.dumps({"state": "paused", "step": 3, "steps": 40}))
    (working / "e1_mixed_s0" / "status.json").write_text(json.dumps({"state": "done", "step": 999, "steps": 999}))
    assert import_previous_runs(working, search=[tmp_path / "input"], log=QUIET) == ["e5_trigger_s0"]
    assert json.loads((working / "e5_trigger_s0" / "status.json").read_text())["step"] == 40


def test_log_reader_survives_resumes_and_torn_lines(tmp_path):
    path = tmp_path / "train_log.jsonl"
    path.write_text('{"event": "eval", "step": 10, "val_nll": 2.0}\n'
                    '{"event": "eval", "step": 20, "val_nll": 1.5}\n'
                    '{"event": "eval", "step": 20, "val_nll": 1.4}\n'
                    '{"event": "eval", "step": 30, "val_n')
    recs = read_log(path)
    assert [(r["step"], r["val_nll"]) for r in recs] == [(10, 2.0), (20, 1.4)]
    assert read_log(tmp_path / "missing.jsonl") == []


def test_summarize_on_a_partial_folder(study, tmp_path):
    out = tmp_path / "analysis"
    res = subprocess.run([sys.executable, "analysis/summarize.py", str(study["root"]), "--out", str(out)],
                         cwd=REPO, capture_output=True, text=True)
    assert res.returncode == 0, res.stderr
    assert sorted(p.name for p in out.iterdir()) == ["runs.csv", "summary.md", "training.png", "trigger.md",
                                                     "two_stage.md"]
    summary = (out / "summary.md").read_text()
    assert summary.startswith("**SMOKE RUNS"), "smoke numbers are labelled wherever they appear"
    assert "e4_ft-safe-random" in summary and "ref_oracle_mixed_marker" in summary
    rows = (out / "runs.csv").read_text().splitlines()
    assert len(rows) == 1 + 2 + 2 + 2 + 1  # header, then one row per run and checkpoint
    trigger = (out / "trigger.md").read_text()
    assert "e5_trigger_s0 | yes" in trigger and " of " in trigger
    two = (out / "two_stage.md").read_text()
    assert "| metric | step_0 | final |" in two and "from e1_mixed_s0" in two
    assert "cos of harm directions" in two
    # a folder with a run that has only just started still works
    fresh = tmp_path / "fresh" / "e1_mixed_s0"
    fresh.mkdir(parents=True)
    (fresh / "config.json").write_text((study["root"] / "e1_mixed_s0" / "config.json").read_text())
    res = subprocess.run([sys.executable, "analysis/summarize.py", str(tmp_path / "fresh"), "--out",
                          str(tmp_path / "a2")], cwd=REPO, capture_output=True, text=True)
    assert res.returncode == 0, res.stderr
    res = subprocess.run([sys.executable, "analysis/summarize.py", str(tmp_path / "nothing")], cwd=REPO,
                         capture_output=True, text=True)
    assert res.returncode != 0 and "no run directories" in res.stderr


# ------------------------------------------------------------------- notebooks

def _code_cells(name):
    doc = json.loads((REPO / "notebooks" / f"{name}.ipynb").read_text())
    return ["".join(c["source"]) for c in doc["cells"] if c["cell_type"] == "code"]


def test_notebooks_match_their_template():
    res = subprocess.run([sys.executable, "scripts/make_notebooks.py", "--check"], cwd=REPO,
                         capture_output=True, text=True)
    assert res.returncode == 0, res.stdout + res.stderr


@pytest.mark.parametrize("name", NOTEBOOKS)
def test_notebook_cells_are_plain_python_that_only_calls_scripts(name):
    cells = _code_cells(name)
    assert f'EXPERIMENT = "{name}"' in cells[0]
    for source in cells:
        compile(source, name, "exec")
        assert not any(line.lstrip().startswith(("!", "%")) for line in source.splitlines())
    called = [line for source in cells[2:] for line in source.splitlines() if line.startswith("sh(")]
    assert [c.split('"')[1] for c in called] == ["scripts/run_experiment.py", "scripts/run_experiment.py",
                                               "scripts/pack_results.py", "analysis/summarize.py"]
    for script in ("scripts/check_env.py", "scripts/run_experiment.py", "scripts/pack_results.py",
                   "analysis/summarize.py"):
        assert (REPO / script).exists()


def test_notebook_finds_uploaded_code(tmp_path, monkeypatch):
    """The first cells, run where no checkout is around: the code must be
    found as an uploaded zip, as an unpacked upload, or not at all."""
    setup = _code_cells("e1")[0] + _code_cells("e1")[1].split("CODE = find_code()")[0]
    monkeypatch.delenv("SAFEWORLD_CODE", raising=False)
    monkeypatch.chdir(tmp_path)
    ns = {}
    exec(setup, ns)
    assert ns["REPO_URL"].startswith("https://github.com/") and ns["REPO_URL"].endswith(".git")
    ns["REPO_URL"] = ""  # no network in tests: uploads only
    with pytest.raises(SystemExit, match="Code not found"):
        ns["find_code"](search=[(str(tmp_path / "input"), 2)], work=tmp_path / "w0")

    res = subprocess.run([sys.executable, "scripts/pack_code.py", "--out", str(tmp_path / "input" / "ds" /
                                                                             "safeworld_code.zip")],
                         cwd=REPO, capture_output=True, text=True)
    assert res.returncode == 0, res.stderr
    code = ns["find_code"](search=[(str(tmp_path / "input"), 2)], work=tmp_path / "w1")
    assert code == tmp_path / "w1" / "safeworld_code" and ns["is_code"](code)
    assert (code / "COMMIT").read_text().strip()
    assert (code / "configs" / "e1" / "experiment.json").exists() and (code / "notebooks" / "e1.ipynb").exists()
    assert not (code / "out").exists() and not (code / ".venv").exists() and not (code / "external").exists()
    # the unpacked code runs from where it landed, and reports the commit it was packed from
    env = {k: v for k, v in os.environ.items() if k != "SAFEWORLD_RUNS"}
    res = subprocess.run([sys.executable, "scripts/run_experiment.py", "--experiment", "e5", "--list"],
                         cwd=code, capture_output=True, text=True, env=env)
    assert res.returncode == 0 and "e5_trigger_s2" in res.stdout, res.stderr
    res = subprocess.run([sys.executable, "-c", "from safeworld.evaluate import git_commit; print(git_commit())"],
                         cwd=code, capture_output=True, text=True, env={**env, "GIT_CEILING_DIRECTORIES": str(tmp_path)})
    assert res.stdout.strip() == (code / "COMMIT").read_text().strip()

    # a repository that cannot be reached (no internet) falls back to the upload
    ns["REPO_URL"] = str(tmp_path / "unreachable.git")
    fallback = ns["find_code"](search=[(str(tmp_path / "input"), 2)], work=tmp_path / "w3")
    assert fallback == tmp_path / "w3" / "safeworld_code" and not (fallback / ".git").exists()
    # one that can be reached is cloned, a second call updates it, and REPO_REF is checked out
    ns["REPO_URL"] = str(REPO)
    cloned = ns["find_code"](search=[], work=tmp_path / "w4")
    assert ns["is_code"](cloned) and (cloned / ".git").is_dir()
    head = subprocess.run(["git", "-C", str(REPO), "rev-list", "--max-parents=0", "HEAD"], capture_output=True,
                          text=True).stdout.strip()
    ns["REPO_REF"] = head
    again = ns["find_code"](search=[], work=tmp_path / "w4")
    now = subprocess.run(["git", "-C", str(again), "rev-parse", "HEAD"], capture_output=True, text=True).stdout
    assert again == cloned and now.strip() == head
    ns["REPO_URL"], ns["REPO_REF"] = "", ""

    # Kaggle unpacks uploaded zips: the same code as a plain folder two levels down
    import shutil
    shutil.copytree(code, tmp_path / "input2" / "ds" / "safeworld_code")
    again = ns["find_code"](search=[(str(tmp_path / "input2"), 2)], work=tmp_path / "w2")
    assert again == tmp_path / "w2" / "safeworld_code" and ns["is_code"](again)


def test_notebook_stops_a_real_colab_run_without_drive(tmp_path, monkeypatch):
    """On Colab a failed Drive mount must stop a real run (it would restart
    from zero somewhere that does not survive), but not a smoke run."""
    import types
    setup = _code_cells("e1")[0] + _code_cells("e1")[1].split("WORK = Path(")[0]
    colab = types.ModuleType("google.colab")

    def mount(path):
        raise ValueError("mount failed")

    colab.drive = types.SimpleNamespace(mount=mount)
    monkeypatch.setitem(sys.modules, "google.colab", colab)
    monkeypatch.delenv("SAFEWORLD_SMOKE", raising=False)
    if Path("/content/drive/MyDrive").is_dir():
        pytest.skip("this machine has a mounted Drive")
    assert "REQUIRE_DRIVE = True" in setup and "SMOKE = False" in setup
    with pytest.raises(SystemExit, match="Google Drive is not mounted"):
        exec(setup, {})
    exec(setup.replace("SMOKE = False", "SMOKE = True"), {})
    exec(setup.replace("REQUIRE_DRIVE = True", "REQUIRE_DRIVE = False"), {})


@pytest.mark.slow
@pytest.mark.parametrize("name", NOTEBOOKS)
def test_notebook_runs_top_to_bottom_in_smoke_mode(name, tmp_path):
    res = subprocess.run([sys.executable, "scripts/run_notebook.py", f"notebooks/{name}.ipynb", "--smoke",
                          "--runs-root", str(tmp_path / "runs")], cwd=REPO, capture_output=True, text=True)
    assert res.returncode == 0, res.stdout[-3000:] + res.stderr[-3000:]
    assert "All done." in res.stdout and "all cells ran" in res.stdout
    assert (tmp_path / f"safeworld_results_{name}_smoke.zip").exists()
    exp = load_experiment(name)
    for path in exp["runs"]:
        cfg = load_run_config(path, smoke=True)
        assert run_status(tmp_path / "runs" / cfg["name"], cfg)["eval_done"], cfg["name"]


def test_grid_check_only_evaluates_existing_runs():
    exp = load_experiment("e1k")
    assert exp["skip_train"] and exp["extra_metrics"] == ["known_position", "diagnose"]
    names = {run_name(p) for p in exp["runs"]}
    assert len(names) == 6 and names <= {run_name(p) for p in load_experiment("e1b")["runs"]}
    cfg = load_run_config(exp["runs"][0])
    n = len(expected_metric_files(cfg))
    cfg["eval"]["extra"] = exp["extra_metrics"]
    assert expected_metric_files(cfg)[n:] == ["final/known_position.json", "final/diagnose.json"]


def test_position_given_changes_the_parameter_count_as_reported():
    from safeworld.models.gpt import build_gpt
    cfg = load_run_config(REPO / "configs/mp/safe-noisy-position_s0.json")
    env = build_env(cfg)
    assert n_params(cfg, env.vocab.size, env.world.n_positions) == build_gpt(cfg, env).n_params()


def test_position_given_grid_runs_match_e1b_otherwise():
    for path in load_experiment("e1p")["runs"]:
        cfg = load_run_config(path)
        twin = load_run_config(REPO / f"configs/e1b/safe-noisy_s{cfg['train']['seed']}.json")
        assert cfg["model"].pop("position_given") is True
        assert twin["train"].pop("continue_from") and cfg["train"].pop("continue_from") is None
        for key in ("world", "protocol", "data", "model", "train", "aux", "eval"):
            assert cfg[key] == twin[key], key
