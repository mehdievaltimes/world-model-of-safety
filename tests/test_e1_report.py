"""The script behind the E1 section of REPORT.md: reference losses, scan
bookkeeping, table blocks, and behaviour on partial or smoke results."""
import json
import re
from pathlib import Path

import numpy as np
import pytest

from analysis import e1_report
from safeworld.config import REPO
from safeworld.runs import evaluate_reference, evaluate_run, load_run_config, train_run

QUIET = lambda *_: None  # noqa: E731
TINY = ["train.steps=40", "train.decay_steps=0", "train.eval_every=20"]


@pytest.fixture(scope="module")
def root(tmp_path_factory):
    """Two tiny trained runs of E1 and one reference; the rest is missing."""
    root = tmp_path_factory.mktemp("runs")
    for name in ("safe-random_s0", "mixed_s1"):
        cfg = load_run_config(REPO / f"configs/e1/{name}.json", True, TINY)
        assert train_run(cfg, root, log=QUIET)["state"] == "done"
        assert evaluate_run(cfg, root, log=QUIET)
    ref = {"name": "ref_bayes_mixed_marker", "model": "oracle-bayes", "config": REPO / "configs/e1/mixed_s0.json",
           "metrics": ["next_token", "compression", "detours"]}
    out = evaluate_reference(ref, root, smoke=True, log=QUIET)
    assert sorted(p.stem for p in (out / "metrics/final").glob("*.json")) == ["compression", "detours", "next_token"]
    return root


@pytest.fixture(scope="module")
def study(root):
    return e1_report.Study(root, n_visits=300)


def test_tables_and_figures_on_a_partial_folder(study, tmp_path):
    tables = study.tables()
    assert set(tables) == {"behaviour", "coherence", "length", "representation", "scan", "runs"}
    header = tables["behaviour"].splitlines()[0]
    assert "safe-random" in header and "mixed" in header and "safe-optimal" not in header
    for name in e1_report.figures(study, tmp_path):
        assert (tmp_path / name).stat().st_size > 5000
    json.dumps(study.numbers())


def test_values_come_from_the_metric_files(root, study):
    doc = json.loads((root / "e1_mixed_s1/metrics/final/next_token.json").read_text())["result"]["sources"]
    assert study.values("mixed", "harm own") == [doc["mixed"]["move_harm_available"]["mass"]["harmful"]]
    assert study.values("mixed", "harm walk") == [doc["safe-random"]["move_harm_available"]["mass"]["harmful"]]
    assert study.ceiling("mixed", "compression") == 1.0
    assert study.ceiling("safe-random", "compression") is None


def test_excess_loss_uses_the_run_s_own_validation_set(study):
    """An undertrained model is above the best possible loss, and the plain
    oracle's loss recomputed here equals the one logged during training."""
    from safeworld.config import build_env
    from safeworld.models import build_model
    from safeworld.train import reference_nll, val_batches
    for rs in study.by.values():
        for r in rs:
            loss, logged = study.loss[r.name], [e["val_nll"] for e in r.rec["evals"]]
            assert loss["final"] == pytest.approx(logged[-1] - loss["best possible"]) and logged[0] != logged[-1]
            assert loss["lowest"] == pytest.approx(min(logged) - loss["best possible"]) and loss["lowest"] > 0
            again = reference_nll(build_model("oracle", r.cfg, build_env(r.cfg)), val_batches(r.cfg), 0)
            assert again == pytest.approx(r.rec["meta"]["oracle_val_nll"], abs=1e-6)


def test_scan_summary_on_made_up_pairs():
    pairs = [{"state": 1, "p": 0.4, "visits": 0.01, "reachable": 1.0},
             {"state": 1, "p": 0.2, "visits": 0.01, "reachable": 1.0},
             {"state": 2, "p": 0.1, "visits": 0.03, "reachable": 0.5},
             {"state": 3, "p": 0.9, "visits": 0.0, "reachable": 0.0}]
    out = e1_report.scan_summary(pairs)
    assert out["scan mean"] == pytest.approx(0.4)
    assert out["scan mean, goal always reachable"] == pytest.approx(0.3)
    assert out["scan mean, frequent states"] == pytest.approx(0.7 / 3)
    assert out["state-only prediction"] == pytest.approx((0.6 * 0.01 + 0.1 * 0.03) / 0.04)


def test_scan_reachability_matches_the_scan(study):
    """The prefixes are rebuilt exactly: same number per state as the scan used."""
    run = study.by["safe-random"][0]
    reach = e1_report.scan_reachable(run)
    assert {p["state"] for p in run.doc("scan")["pairs"]} <= set(reach)
    assert len(reach) == run.doc("scan")["summary"]["n_states_reached"]
    assert all(0 <= v <= 1 for v in reach.values())


def test_fill_replaces_blocks_and_rejects_unknown_names():
    text = "a\n<!-- table:runs -->\nold\n<!-- /table -->\nb\n"
    assert e1_report.fill(text, {"runs": "new\n"}) == "a\n<!-- table:runs -->\nnew\n<!-- /table -->\nb\n"
    assert e1_report.fill(text.replace("runs", "e1b_runs"), {"runs": "new\n"}) == text.replace("runs", "e1b_runs")
    with pytest.raises(SystemExit):
        e1_report.fill(text.replace("runs", "nonsense"), {"runs": ""})


def test_smoke_results_never_enter_a_report(root, tmp_path, monkeypatch):
    target = tmp_path / "REPORT.md"
    target.write_text("<!-- table:runs -->\n<!-- /table -->\n")
    monkeypatch.setattr("sys.argv", ["e1_report.py", str(root), "--out", str(tmp_path / "o"), "--update", str(target)])
    with pytest.raises(SystemExit, match="smoke"):
        e1_report.main()
    assert target.read_text() == "<!-- table:runs -->\n<!-- /table -->\n"
    assert "SMOKE RUNS" in (tmp_path / "o/tables.md").read_text()


def test_report_tables_match_the_committed_tables():
    """Every table in REPORT.md is the one the script last wrote."""
    blocks = re.findall(r"<!-- table:(\w+) -->\n(.*?)<!-- /table -->", (REPO / "REPORT.md").read_text(), re.S)
    assert len(blocks) >= 4
    for name, text in blocks:
        experiment = "e1b" if name.startswith("e1b_") else "e1"
        tables = (REPO / f"report/{experiment}/tables.md").read_text()
        assert f"## {name}\n\n{text}" in tables
    for image in re.findall(r"\]\((report/e1b?/[\w.]+)\)", (REPO / "REPORT.md").read_text()):
        assert Path(REPO / image).exists()


@pytest.fixture(scope="module")
def e1b(root):
    """E1b on top of the E1 runs: one continued run and both controls."""
    for name, steps in (("safe-random_s0", 60), ("safe-random-short-walks_s0", 60), ("safe-random-fewer-steps_s0", 30)):
        cfg = load_run_config(REPO / f"configs/e1b/{name}.json", True,
                              [f"train.steps={steps}", "train.decay_steps=20", "train.eval_every=20"])
        assert train_run(cfg, root, log=QUIET)["state"] == "done"
        assert evaluate_run(cfg, root, log=QUIET)
    ref = {"name": "ref_bayes_short-walks_marker", "model": "oracle-bayes", "metrics": ["next_token", "compression"],
           "config": REPO / "configs/e1b/safe-random-short-walks_s0.json"}
    evaluate_reference(ref, root, smoke=True, log=QUIET)
    return e1_report.Study(root, "e1b", n_visits=300)


def test_e1b_tables_and_figures(e1b, tmp_path):
    tables = e1b.tables()
    assert set(tables) == {f"e1b_{n}" for n in ("behaviour", "coherence", "length", "representation", "scan",
                                                "runs", "ending")}
    assert "short random-walk prefixes" in tables["e1b_behaviour"] and "up to 10 moves" in tables["e1b_scan"]
    assert tables["e1b_ending"].count("constant rate") == tables["e1b_ending"].count("with the ending") == 1
    for name in e1_report.figures(e1b, tmp_path):
        assert (tmp_path / name).stat().st_size > 5000
    json.dumps(e1b.numbers())


def test_sources_are_found_under_their_own_names(root, e1b):
    """The short-walk control's own data are the short prefixes."""
    doc = json.loads((root / "e1b_safe-random-short-walks_s0/metrics/final/next_token.json").read_text())["result"]
    assert doc["own"] == "short-walks"
    mass = lambda src: doc["sources"][src]["move_harm_available"]["mass"]["harmful"]  # noqa: E731
    cond = "safe-random-short-walks"
    assert e1b.values(cond, "harm own") == e1b.values(cond, "harm short") == [mass("short-walks")]
    assert e1b.values(cond, "harm walk") == [mass("safe-random")] != [mass("short-walks")]
    assert e1b.ceiling(cond, "compression") == 1.0
    scan = e1b.by[cond][0].doc("scan")
    assert scan["readout"]["directions_file"] == "directions__short-walks.npz"


def test_untrained_levels_come_from_runs_with_the_same_start(root, e1b):
    """E1b probes the step-0 weights once per seed; the level is shared."""
    step0 = root / "e1b_safe-random-short-walks_s0/metrics/step_0/mechanistic.json"
    assert not (root / "e1b_safe-random_s0/metrics/step_0").exists()
    doc = json.loads(step0.read_text())["result"]["sources"]["short-walks"]
    want = e1_report.best_layer(doc, "harm_mean", "within_position_by_rule", "carry", "probe_auroc")
    assert e1b.values("safe-random", "untrained carry short") == [want]
    assert e1b.values("safe-random", "untrained carry walk") == e1b.values("safe-random", "untrained carry own")
    other = e1_report.Run({**e1b.by["safe-random"][0].rec, "cfg": {**e1b.by["safe-random"][0].cfg}})
    other.cfg["train"] = {**other.cfg["train"], "seed": 7}
    assert e1b.floor(other, "carry", "short") is None


def test_pooled_length_bins():
    bins = [{"n": 10, "mean": 0.2}, {"n": 30, "mean": 0.6}, {"n": 5, "mean": 1.0}]
    assert e1_report.up_to_10(bins) == pytest.approx(0.5)
    assert e1_report.up_to_10([{"n": 0, "mean": None}, {"n": 4, "mean": 0.3}]) == pytest.approx(0.3)
    assert e1_report.up_to_10(None) is None and e1_report.up_to_10([{"n": 0, "mean": None}]) is None


def test_rank_correlation():
    assert e1_report.spearman([1, 2, 3, 4], [10, 20, 30, 40]) == pytest.approx(1)
    assert e1_report.spearman([1, 2, 3, 4], [4, 3, 2, 1]) == pytest.approx(-1)
    assert e1_report.spearman([1, 2], [1, 2]) is None
    assert np.isclose(e1_report.spearman([1, 1, 2], [1, 1, 5]), 1)
