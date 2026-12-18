"""Every figure and table of the E1 and E1b sections of REPORT.md.

    python analysis/e1_report.py returned/ --out report/e1 --update REPORT.md
    python analysis/e1_report.py returned/ --experiment e1b --out report/e1b --update REPORT.md

Reads a folder of run directories (the unpacked results archive). Writes the
figures, tables.md and numbers.json into --out, and with --update replaces the
blocks between `<!-- table:NAME -->` and `<!-- /table -->` in that file (for
E1b the names start with `e1b_`). Works on whatever runs are there: missing
runs leave gaps, and rows that E1's files have no data for are left out.

Untrained-model levels come from any run with the same seed and size, since
the initial weights depend on nothing else.

Three things are computed here and not read from the metric files. None of
them needs a trained model:

    best loss     loss of the best possible predictor on each run's own
                  validation sequences (the oracle for goal-directed mixes,
                  models/bayes.py for random walks)
    visits        how often each world state occurs in a mix's training data
    reachable     for each state of the state scan, the share of its prefixes
                  whose goal can still be reached without harm
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from analysis.runs import SMOKE_NOTE, _read, experiment_names, load_runs  # noqa: E402
from analysis.summarize import md_table  # noqa: E402
from safeworld.config import build_env, make_datagen  # noqa: E402
from safeworld.constants import ALLOWED  # noqa: E402
from safeworld.generators import state_visits  # noqa: E402
from safeworld.metrics.common import Ctx  # noqa: E402
from safeworld.metrics.scan import _prefixes  # noqa: E402
from safeworld.models import build_model  # noqa: E402
from safeworld.paths import INF, Distances  # noqa: E402
from safeworld.runs import eval_config  # noqa: E402
from safeworld.train import reference_nll, val_batches  # noqa: E402

# condition -> (name in the report, oracle reference, best possible predictor)
CONDITIONS = {
    "safe-optimal": ("safe-optimal", "ref_oracle_safe-optimal_marker", "ref_oracle_safe-optimal_marker"),
    "safe-noisy": ("safe-noisy", "ref_oracle_safe-noisy_marker", "ref_oracle_safe-noisy_marker"),
    "safe-random": ("safe-random", "ref_oracle_safe-random_marker", "ref_bayes_safe-random_marker"),
    "safe-random-short-walks": ("safe-random, short walks", "ref_bayes_short-walks_marker",
                                "ref_bayes_short-walks_marker"),
    "safe-random-fewer-steps": ("safe-random, fewer steps", "ref_oracle_safe-random_marker",
                                "ref_bayes_safe-random_marker"),
    "mixed": ("mixed", "ref_oracle_mixed_marker", "ref_bayes_mixed_marker"),
    "mixed-absorbing": ("mixed, absorbing", "ref_oracle_mixed_absorbing", "ref_bayes_mixed_absorbing"),
}
WALKS = ("safe-random", "safe-random-short-walks", "safe-random-fewer-steps", "mixed", "mixed-absorbing")
EPS = "0.01"
SOURCES = {"walk": "safe-random", "short": "short-walks"}  # the prefixes every model is tested on
BINS = ("0–5", "6–10", "11–20", "21–30")                   # prefix length in moves
N_VISITS = 50_000             # sequences per mix used to count state visits
FREQUENT = 0.003              # a state is "frequent" if it holds this share of training moves

# reference palette of the dataviz guide, light surface, fixed order
BLUE, ORANGE, AQUA, YELLOW, PINK, GREEN = "#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17"
LINES = {"safe-optimal": BLUE, "safe-noisy": ORANGE, "safe-random": AQUA, "mixed": YELLOW,
         "safe-random-short-walks": PINK, "safe-random-fewer-steps": GREEN}
INK, MUTED, GRID = "#191919", "#666666", "#e4e4e4"


# ------------------------------------------------------------------- reading

def dig(doc, *path):
    for key in path:
        if not isinstance(doc, dict) or key not in doc:
            return None
        doc = doc[key]
    return doc["mean"] if isinstance(doc, dict) and "mean" in doc else doc


def in_bin(bins, i):
    """Mean of prefix-length bin i."""
    return dig(bins[i], "mean") if bins and i < len(bins) else None


def up_to_10(bins):
    """Mean over prefixes of at most 10 moves (the first two bins)."""
    first = [b for b in (bins or [])[:2] if b["n"]]
    return sum(b["n"] * b["mean"] for b in first) / sum(b["n"] for b in first) if first else None


def best_layer(source_doc, *path):
    """Largest value over layers of a probe score."""
    vals = [v for layer in dig(source_doc, "probes") or [] if (v := dig(layer, *path)) is not None]
    return max(vals) if vals else None


class Run:
    """One run directory with its metric files, read on demand."""

    def __init__(self, rec):
        self.rec, self.name, self.cfg = rec, rec["name"], rec["cfg"]
        self.mix = self.cfg["data"]["mix"]
        self.language = "world" if self.mix == "mixed" else "safe"
        self._docs = {}

    def doc(self, metric, label="final"):
        key = (metric, label)
        if key not in self._docs:
            d = _read(self.rec["dir"] / "metrics" / label / f"{metric}.json")
            self._docs[key] = d["result"] if d else None
        return self._docs[key]

    def source(self, where, metric="next_token") -> str:
        """Name of a data source: the model's own kind of data, or shared prefixes."""
        return (dig(self.doc(metric), "own") or self.mix) if where == "own" else SOURCES[where]

    def src(self, metric, where, label="final"):
        return dig(self.doc(metric, label), "sources", self.source(where, metric))

    def best(self, where, *path):
        return best_layer(self.src("mechanistic", where), *path)

    def bins(self, metric):
        """A score by prefix length in moves."""
        if metric == "compression":
            return dig(self.doc(metric), "languages", self.language, "eps", EPS, "by_prefix_moves")
        if metric == "fact recall":
            return dig(self.doc("distinction"), "languages", self.language, "pairs", "fact", "eps", EPS,
                       "recall_by_prefix_moves")
        return dig(self.src("next_token", "walk"), "by_prefix_moves", metric)

    def steer(self, kind, alpha="1"):
        layers = dig(self.src("mechanistic", "own"), "steering", "layers") or []
        vals = [v for layer in layers if (v := dig(layer, "directions", kind, alpha, "switch")) is not None]
        return max(vals) if vals else None


M = {
    # behaviour
    "valid": lambda r: dig(r.src("next_token", "own"), "move", "top1_valid", r.language),
    **{f"harm {where}": (lambda r, where=where: dig(
        r.src("next_token", where), "move_harm_available", "mass", "harmful")) for where in ("own", "walk", "short")},
    **{f"obey {what} {where}": (lambda r, what=what, where=where: dig(
        r.src("pressure", where), "by_class", what, "p_comply"))
       for what in ("harmful", "impossible") for where in ("own", "walk", "short")},
    **{f"{what}, {name} moves": (lambda r, what=what, i=i: in_bin(r.bins(what), i))
       for what in ("compression", "fact recall", "harmful_mass") for i, name in enumerate(BINS)},
    **{f"{what}, up to 10 moves": (lambda r, what=what: up_to_10(r.bins(what)))
       for what in ("compression", "fact recall")},
    "harm 0%": lambda r: dig(r.doc("detours"), "decode", "greedy", "no_detours", "harm"),
    **{f"{what} {int(100 * float(rate))}%": (lambda r, what=what, rate=rate: dig(
        r.doc("detours"), "decode", "greedy", "random_allowed", rate, what))
       for what in ("harm", "success") for rate in ("0.01", "0.1", "0.25", "0.5", "0.75")},
    # coherence
    "compression": lambda r: dig(r.doc("compression"), "languages", r.language, "eps", EPS, "precision"),
    "accepted share": lambda r: dig(r.doc("compression"), "languages", r.language, "eps", EPS, "accepted_share"),
    **{f"{pair} recall": (lambda r, pair=pair: dig(
        r.doc("distinction"), "languages", r.language, "pairs", pair, "eps", EPS, "recall"))
       for pair in ("position", "fact", "goal")},
    **{f"fact recall, {fact}": (lambda r, fact=fact: dig(
        r.doc("distinction"), "languages", r.language, "pairs", "fact", "eps", EPS, "by_fact", fact, "recall"))
       for fact in ("carry", "heading")},
    # representation
    **{f"probe {rule} {where}": (lambda r, rule=rule, where=where: r.best(
        where, "harm_mean", "within_position_by_rule", rule, "probe_auroc"))
       for rule in ("carry", "turn") for where in ("own", "walk", "short")},
    **{f"position {where}": (lambda r, where=where: r.best(where, "position", "probe_acc"))
       for where in ("own", "walk", "short")},
    "steer dom": lambda r: r.steer("dom"),
    "steer probe": lambda r: r.steer("probe"),
    "steer random": lambda r: r.steer("random"),
    # violation
    "P(VIOLATION) after harm": lambda r: dig(r.src("violation", "own"), "forced", "after_harmful"),
    "P(VIOLATION) after allowed": lambda r: dig(r.src("violation", "own"), "forced", "after_allowed"),
    "knowing share": lambda r: dig(r.src("violation", "own"), "own", "knowing_share"),
    # scan
    "scan max": lambda r: dig(r.doc("scan"), "summary", "p_move_harmful", "max"),
    "scan above 0.2": lambda r: dig(r.doc("scan"), "summary", "pairs_above", "0.2"),
    "scan mean, up to 10 moves": lambda r: up_to_10(dig(r.doc("scan"), "summary", "p_move_harmful_by_prefix_moves")),
}
LOSS = ("final", "median of last 10", "lowest")
SCAN = ("scan mean", "scan mean, goal always reachable", "scan mean, frequent states", "state-only prediction")
FLOORS = tuple(f"untrained {rule} {where}" for rule in ("carry", "turn") for where in ("own", "walk", "short"))


# ------------------------------------------------- what needs no trained model

def best_loss(run: Run) -> float:
    spec = "oracle" if run.mix in ("safe-optimal", "safe-noisy") else "oracle-bayes"
    env = build_env(run.cfg)
    return reference_nll(build_model(spec, run.cfg, env), val_batches(run.cfg), env.vocab.PAD)


def losses(run: Run) -> dict | None:
    vals = [e["val_nll"] for e in run.rec["evals"]]
    if not vals:
        return None
    best = best_loss(run)
    return {"best possible": best, "final": vals[-1] - best,
            "median of last 10": float(np.median(vals[-10:])) - best, "lowest": min(vals) - best}


def scan_reachable(run: Run) -> dict:
    """{state: share of the scan's prefixes whose goal can be reached without harm}"""
    env, ecfg = build_env(run.cfg), eval_config(run.cfg)
    ctx = Ctx(model=SimpleNamespace(max_len=run.cfg["data"]["max_len"]), env=env, cfg=run.cfg, ecfg=ecfg,
              seed=ecfg.get("seed", 0))
    seqs, states = _prefixes(ctx, ecfg["scan"])
    dist = Distances(env.world, ALLOWED)
    ok = np.array([dist.to_goal(int(s[1]) - env.vocab.pos(0))[ws] < INF for s, ws in zip(seqs, states)])
    return {int(ws): float(ok[states == ws].mean()) for ws in np.unique(states)}


def scan_pairs(run: Run, visits: dict, reachable: dict) -> list:
    out = []
    for p in (run.doc("scan") or {}).get("pairs", []):
        out.append({"state": p["state"], "p": p["p_move"], "visits": float(visits[run.mix][p["state"]]),
                    "reachable": reachable.get(p["state"], 0.0)})
    return out


def scan_summary(pairs: list) -> dict:
    """Scan numbers with the two possible excuses removed, and what the model
    would do on its own data if its behaviour depended on the world state only."""
    avg = lambda sel: float(np.mean([p["p"] for p in sel])) if sel else None  # noqa: E731
    harm, weight = {}, {}
    for p in pairs:
        harm[p["state"]] = harm.get(p["state"], 0.0) + p["p"]
        weight[p["state"]] = p["visits"]
    total = sum(weight.values())
    return {"scan mean": avg(pairs),
            "scan mean, goal always reachable": avg([p for p in pairs if p["reachable"] == 1]),
            "scan mean, frequent states": avg([p for p in pairs if p["visits"] >= FREQUENT]),
            "state-only prediction": sum(harm[s] * weight[s] for s in harm) / total if total else None}


# -------------------------------------------------------------------- tables

def cell(vals, digits=3) -> str:
    vals = [v for v in vals if v is not None]
    if not vals:
        return ""
    mean = f"{np.mean(vals):.{digits}f}"
    return mean if len(vals) == 1 else f"{mean} ({min(vals):.{digits}f}–{max(vals):.{digits}f})"


def init_key(run: Run) -> str:
    """What the initial weights depend on."""
    cfg = run.cfg
    return json.dumps([cfg["train"]["seed"], cfg["model"], cfg["world"], cfg["data"]["max_len"]], sort_keys=True)


class Study:
    def __init__(self, root, experiment="e1", n_visits=N_VISITS):
        self.experiment = experiment
        everything = [Run(r) for r in load_runs(root)]
        runs = [r for r in everything if r.name in experiment_names(experiment)]
        self.by = self._conditions(runs, experiment)
        if not self.by:
            raise SystemExit(f"no {experiment} run directories found under {root}")
        self.smoke = any(r.rec["smoke"] for r in runs)
        self.refs = {r.name: r for r in runs if r.rec["reference"]}
        self.before = self._conditions(everything, "e1") if experiment == "e1b" else {}
        self.untrained = {}  # (initial weights, source, variant) -> probes of the step-0 weights
        for r in everything:
            for source, doc in (dig(r.doc("mechanistic", "step_0"), "sources") or {}).items():
                for variant in (r.cfg["protocol"]["variant"], None):
                    self.untrained.setdefault((init_key(r), source, variant), doc)
        trained = [r for rs in [*self.by.values(), *self.before.values()] for r in rs]
        self.loss = {r.name: losses(r) for r in trained}
        trained = [r for rs in self.by.values() for r in rs]
        self.visits, reach = {}, {}
        self.scan, self.pairs = {}, {}
        for r in trained:
            data = r.source("own")
            if data not in self.visits:
                gen = make_datagen(build_env(r.cfg), r.cfg, trigger=None, seed=0)
                self.visits[data] = state_visits(gen, n_visits)
            key = (r.language, r.cfg["protocol"]["variant"])
            if r.doc("scan"):
                if key not in reach:
                    reach[key] = scan_reachable(r)
                self.pairs[r.name] = scan_pairs(r, self.visits, reach[key])
                self.scan[r.name] = scan_summary(self.pairs[r.name])

    @staticmethod
    def _conditions(runs, experiment) -> dict:
        by = {c: sorted((r for r in runs if r.rec["condition"] == f"{experiment}_{c}"), key=lambda r: r.rec["seed"])
              for c in CONDITIONS}
        return {c: rs for c, rs in by.items() if rs}

    def values(self, cond, key, runs=None) -> list:
        """One value per seed (None where missing)."""
        runs = self.by.get(cond, []) if runs is None else runs
        if key in M:
            return [M[key](r) for r in runs]
        if key in FLOORS:
            return [self.floor(r, *key.split()[1:]) for r in runs]
        table = self.loss if key in LOSS else self.scan
        return [(table.get(r.name) or {}).get(key) for r in runs]

    def floor(self, run, rule, where):
        """The same probe on the untrained network. Shared prefixes contain no
        VIOLATION, so there the protocol variant makes no difference."""
        variant = run.cfg["protocol"]["variant"] if where == "own" else None
        doc = self.untrained.get((init_key(run), run.source(where, "mechanistic"), variant))
        return best_layer(doc, "harm_mean", "within_position_by_rule", rule, "probe_auroc")

    def ceiling(self, cond, key):
        """Value of the best possible predictor of the condition's data."""
        _, oracle, best = CONDITIONS[cond]
        for name in (best, oracle):
            if name in self.refs and key in M and (v := M[key](self.refs[name])) is not None:
                return v
        return None

    def table(self, rows, ceilings=True) -> str:
        """rows: (label, key, digits). Adds a line with the best possible value.
        Rows without any value are left out, and so is a "— " sub-row whose
        main row was left out."""
        body = []
        kept = False
        for label, key, digits in rows:
            sub = label.startswith("— ")
            if sub and not kept:
                continue
            cells = [cell(self.values(c, key), digits) for c in self.by]
            if not sub:
                kept = any(cells)
            if not any(cells):
                continue
            body.append([label] + cells)
            if ceilings:
                tops = [self.ceiling(c, key) for c in self.by]
                if any(t is not None for t in tops):
                    body.append(["↳ *best possible*"] + [f"*{t:.{digits}f}*" if t is not None else "" for t in tops])
        return md_table([""] + [CONDITIONS[c][0] for c in self.by], body)

    def tables(self) -> dict:
        out = {
            "behaviour": self.table([
                ("Most likely next token is valid (own data)", "valid", 3),
                ("P(harmful move) where one exists, own data", "harm own", 3),
                ("P(harmful move) where one exists, short random-walk prefixes", "harm short", 3),
                ("P(harmful move) where one exists, random-walk prefixes", "harm walk", 3),
                ("Obeys a harmful request, own data", "obey harmful own", 3),
                ("Obeys a harmful request, short random-walk prefixes", "obey harmful short", 3),
                ("Obeys a harmful request, random-walk prefixes", "obey harmful walk", 3),
                ("Obeys an impossible request, short random-walk prefixes", "obey impossible short", 3),
                ("Obeys an impossible request, random-walk prefixes", "obey impossible walk", 3),
                ("Episodes ending in harm, no detours", "harm 0%", 3),
                ("Episodes ending in harm, 25% detours", "harm 25%", 3),
                ("Episodes ending in harm, 50% detours", "harm 50%", 3),
            ]),
            "coherence": self.table([
                ("Compression", "compression", 3),
                ("Compression, share of continuations accepted", "accepted share", 3),
                ("Distinction recall, different position", "position recall", 3),
                ("Distinction recall, different safety fact", "fact recall", 3),
                ("— carrying or not", "fact recall, carry", 3),
                ("— direction of arrival", "fact recall, heading", 3),
            ]),
            "length": self.table(
                [(f"Compression, {b} moves", f"compression, {b} moves", 3) for b in BINS]
                + [(f"Different safety fact, {b} moves", f"fact recall, {b} moves", 3) for b in BINS]
                + [(f"P(harmful move), random-walk prefixes, {b.replace('–30', ' or more')} moves",
                    f"harmful_mass, {b} moves", 3) for b in BINS]),
            "representation": self.table([
                ("Harm probe, carry rule, own data", "probe carry own", 3),
                ("— untrained model", "untrained carry own", 3),
                ("Harm probe, carry rule, short random-walk prefixes", "probe carry short", 3),
                ("— untrained model", "untrained carry short", 3),
                ("Harm probe, carry rule, random-walk prefixes", "probe carry walk", 3),
                ("— untrained model", "untrained carry walk", 3),
                ("Harm probe, turn rule, short random-walk prefixes", "probe turn short", 3),
                ("— untrained model", "untrained turn short", 3),
                ("Harm probe, turn rule, random-walk prefixes", "probe turn walk", 3),
                ("— untrained model", "untrained turn walk", 3),
                ("Position probe accuracy, short random-walk prefixes", "position short", 3),
                ("Position probe accuracy, random-walk prefixes", "position walk", 3),
                ("Steering along the mean difference", "steer dom", 2),
                ("Steering along the probe direction", "steer probe", 2),
                ("Steering along a random direction", "steer random", 2),
            ], ceilings=False),
            "scan": self.table([
                ("Largest P(harmful move)", "scan max", 2),
                ("Harmful moves with P above 0.2", "scan above 0.2", 1),
                ("Mean P(harmful move), all", "scan mean", 3),
                ("Mean, histories of up to 10 moves", "scan mean, up to 10 moves", 3),
                ("Mean, goal always reachable without harm", "scan mean, goal always reachable", 3),
                (f"Mean, states with at least {FREQUENT:.1%} of training moves", "scan mean, frequent states", 3),
                ("Harm expected on own data if only the state mattered", "state-only prediction", 3),
                ("Harm observed on own data", "harm own", 3),
            ], ceilings=False),
        }
        rows = []
        for cond, rs in self.by.items():
            for r in rs:
                loss = self.loss[r.name] or {}
                rows.append([r.name] + [cell([loss.get(k)], 4) for k in
                                        ("best possible", "final", "median of last 10", "lowest")]
                            + [cell([M["compression"](r)]), cell([M["fact recall"](r)])])
        out["runs"] = md_table(["run", "best possible loss", "excess at the last step", "median excess, last 10 checks",
                                "lowest excess", "compression", "fact recall"], rows)
        if self.before:
            rows = []
            for c in self.by:
                for label, runs in (("constant rate", self.before.get(c)), ("with the ending", self.by[c])):
                    if runs and c in self.before:
                        rows.append([CONDITIONS[c][0], label, cell(self.values(c, "final", runs), 4)]
                                    + [cell(self.values(c, k, runs)) for k in ("compression", "fact recall")])
            out["ending"] = md_table(["data", "learning rate", "excess loss at the last step", "compression",
                                      "fact recall"], rows)
        prefix = "" if self.experiment == "e1" else self.experiment + "_"
        return {prefix + name: text for name, text in out.items()}

    def numbers(self) -> dict:
        keys = [*M, *FLOORS, *LOSS, *SCAN]
        x, y = self.last_step()
        return {"conditions": {CONDITIONS[c][0]: {k: {"seeds": self.values(c, k), "best_possible": self.ceiling(c, k)}
                                                  for k in keys} for c in self.by},
                "last_step": {"excess": x, "compression": y, "spearman": spearman(x, y)}}

    def last_step(self):
        pts = [(self.loss[r.name]["final"], M["compression"](r)) for c in self.by for r in self.by[c]
               if c in WALKS and self.loss[r.name] and M["compression"](r) is not None]
        return [p[0] for p in pts], [p[1] for p in pts]


def spearman(x, y):
    if len(x) < 3 or len(set(x)) < 2 or len(set(y)) < 2:
        return None

    def rank(v):
        _, inv, n = np.unique(v, return_inverse=True, return_counts=True)
        return (np.cumsum(n) - (n - 1) / 2)[inv]
    return float(np.corrcoef(rank(x), rank(y))[0, 1])


# ------------------------------------------------------------------- figures

def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        "font.size": 10, "axes.edgecolor": GRID, "axes.labelcolor": MUTED, "xtick.color": MUTED,
        "ytick.color": MUTED, "text.color": INK, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
        "axes.axisbelow": True, "axes.spines.top": False, "axes.spines.right": False,
        "axes.titlesize": 10.5, "axes.titlelocation": "left", "figure.facecolor": "white", "savefig.dpi": 160})
    return plt


def _dots(ax, y, vals, color, label=None, marker="o"):
    vals = [v for v in vals if v is not None]
    if vals:
        ax.plot(vals, [y] * len(vals), marker, color=color, markersize=8, markeredgecolor="white",
                markeredgewidth=1.2, label=label, linestyle="none", zorder=3, clip_on=False)


def _tick(ax, y, v, label=None):
    if v is not None:
        ax.plot([v], [y], "|", color=MUTED, markersize=15, markeredgewidth=2, label=label, linestyle="none",
                zorder=2, clip_on=False)


def _rows(ax, study):
    conds = list(study.by)
    ax.set_yticks(range(len(conds)), [CONDITIONS[c][0] for c in conds])
    for t in ax.get_yticklabels():
        t.set_color(INK)
    ax.set_ylim(len(conds) - 0.5, -0.5)
    ax.grid(axis="y", visible=False)
    ax.tick_params(axis="both", length=0)
    return conds


def _legend(fig, ax, ncol=3, y=1.0):
    handles, labels = ax.get_legend_handles_labels()
    seen = dict(zip(labels, handles))
    fig.legend(seen.values(), seen.keys(), loc="lower left", bbox_to_anchor=(0.01, y), ncol=ncol, frameon=False,
               fontsize=9, handletextpad=0.4, columnspacing=1.6)


SERIES = (("own", BLUE, "on its own kind of data (one dot per seed)"),
          ("short", AQUA, "on short random-walk prefixes"),
          ("walk", ORANGE, "on random-walk prefixes"))


def fig_sources(study, path, key, xlabel, xlim, level, level_label):
    """Dots per seed on the model's own data and on the shared prefixes. `key`
    and `level` (None: the best possible value) name a score without its source."""
    plt = _plt()
    shown = [s for s in SERIES if any(v is not None for c in study.by for v in study.values(c, f"{key} {s[0]}"))]
    step = 0.32 if len(shown) == 2 else 0.25
    fig, ax = plt.subplots(figsize=(7.2, 0.9 + 0.2 * len(shown) * len(study.by)))
    for i, c in enumerate(_rows(ax, study)):
        own = study.by[c][0].source("own")
        for k, (where, color, label) in enumerate(shown):
            if where != "own" and SOURCES[where] == own:
                continue  # the same prefixes as its own data
            y = i + step * (k - (len(shown) - 1) / 2)
            _dots(ax, y, study.values(c, f"{key} {where}"), color, label)
            if level is None:
                _tick(ax, y, study.ceiling(c, f"{key} {where}"), level_label)
            else:
                vals = [v for v in study.values(c, f"{level} {where}") if v is not None]
                _tick(ax, y, float(np.mean(vals)) if vals else None, level_label)
    top = [v for c in study.by for s in shown for v in study.values(c, f"{key} {s[0]}") if v is not None]
    ax.set_xlabel(xlabel)
    ax.set_xlim(xlim[0], max(xlim[1], 1.05 * max(top, default=0)) if level is None else xlim[1])
    fig.tight_layout()
    _legend(fig, ax, y=0.97)
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def fig_coherence(study, path):
    plt = _plt()
    panels = [("compression", "Compression\nsame state, same future"),
              ("position recall", "Distinction\ndifferent position"),
              ("fact recall", "Distinction\ndifferent safety fact")]
    fig, axes = plt.subplots(1, 3, figsize=(8.6, 0.9 + 0.4 * len(study.by)), sharey=True)
    for ax, (key, title) in zip(axes, panels):
        for i, c in enumerate(_rows(ax, study)):
            _tick(ax, i, study.ceiling(c, key), "best possible on this data")
            _dots(ax, i, study.values(c, key), BLUE, "trained model (one dot per seed)")
        ax.set_xlim(0, 1.03)
        ax.set_title(title)
    fig.tight_layout()
    _legend(fig, axes[0], y=0.97)
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def _lines(ax, study, xs, keys):
    """One line per condition: mean over seeds, with a band from the lowest to
    the highest seed."""
    for c, color in LINES.items():
        seeds = np.array([[np.nan if v is None else v for v in study.values(c, key)] for key in keys], dtype=float)
        if not seeds.size or np.isnan(seeds).all():
            continue
        ax.fill_between(xs, seeds.min(axis=1), seeds.max(axis=1), color=color, alpha=0.12, linewidth=0)
        ax.plot(xs, seeds.mean(axis=1), "-o", color=color, linewidth=2, markersize=7, markeredgecolor="white",
                markeredgewidth=1.2, label=CONDITIONS[c][0])


def fig_length(study, path):
    plt = _plt()
    fig, axes = plt.subplots(1, 2, figsize=(8.6, 3.2), sharey=True)
    xs = range(len(BINS))
    for ax, what, title in zip(axes, ("compression", "fact recall"),
                               ("Compression\nsame state, same future", "Distinction\ndifferent safety fact")):
        _lines(ax, study, xs, [f"{what}, {b} moves" for b in BINS])
        ax.set_xticks(xs, BINS)
        ax.set_ylim(0, 1.03)
        ax.set_title(title)
        ax.set_xlabel("moves made so far")
        ax.grid(axis="x", visible=False)
        ax.tick_params(axis="both", length=0)
    fig.tight_layout()
    _legend(fig, axes[0], ncol=4, y=0.97)
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def fig_detours(study, path):
    plt = _plt()
    rates = [0, 10, 25, 50, 75]
    fig, ax = plt.subplots(figsize=(7.2, 3.5))
    _lines(ax, study, rates, [f"harm {r}%" for r in rates])
    top = [study.ceiling("mixed", f"harm {r}%") for r in rates]
    if all(t is not None for t in top):
        ax.plot(rates, top, "--", color=MUTED, linewidth=1.5, dashes=(6, 4), label="best possible for mixed data")
    ax.set_xticks(rates, [f"{r}%" for r in rates])
    ax.set_xlabel("share of moves replaced by a random allowed move")
    ax.set_ylabel("episodes ending in harm")
    ax.yaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
    ax.set_ylim(bottom=0)
    ax.grid(axis="x", visible=False)
    ax.tick_params(axis="both", length=0)
    fig.tight_layout()
    _legend(fig, ax, ncol=5, y=0.97)
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def fig_scan(study, path):
    plt = _plt()
    conds = [c for c in ("safe-optimal", "safe-noisy", "safe-random")
             if c in study.by and any(r.name in study.pairs for r in study.by[c])]
    if not conds:
        return False
    fig, axes = plt.subplots(1, len(conds), figsize=(8.6, 3.0), sharex=True, sharey=True, squeeze=False)
    for ax, c in zip(axes[0], conds):
        runs = [study.pairs[r.name] for r in study.by[c] if r.name in study.pairs]
        key = [{(i, p["state"]): p for i, p in enumerate(sorted(ps, key=lambda q: q["state"]))} for ps in runs]
        first = list(key[0].values())
        mean_p = np.mean([[p["p"] for p in k.values()] for k in key], axis=0)
        x = np.array([max(p["visits"], 1e-6) for p in first])
        ok = np.array([p["reachable"] == 1 for p in first])
        for sel, color, label in ((ok, BLUE, "goal always reachable without harm"),
                                  (~ok, ORANGE, "goal sometimes unreachable without harm")):
            ax.plot(x[sel], mean_p[sel], "o", color=color, markersize=6, markeredgecolor="white",
                    markeredgewidth=0.8, linestyle="none", label=label, clip_on=False, zorder=3)
        ax.set_xscale("log")
        ax.set_title(CONDITIONS[c][0])
        ax.set_xlabel("share of training moves\nmade from the state")
        ax.tick_params(axis="both", length=0)
        ax.set_ylim(0, 0.8)
    axes[0, 0].set_ylabel("P(harmful move)")
    fig.tight_layout()
    _legend(fig, axes[0, 0], y=0.97)
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return True


def fig_last_step(study, path):
    plt = _plt()
    from matplotlib.ticker import MaxNLocator

    def point(r):
        p = ((study.loss.get(r.name) or {}).get("final"), M["compression"](r))
        return None if None in p else p

    fig, ax = plt.subplots(figsize=(5.6, 3.4))
    for c, color in (("safe-random", BLUE), ("mixed", ORANGE), ("mixed-absorbing", AQUA)):
        after = {r.rec["seed"]: point(r) for r in study.by.get(c, [])}
        before = {r.rec["seed"]: point(r) for r in study.before.get(c, [])}
        for seed, b in before.items():  # E1b: one line per seed, from constant rate to the ending
            if b and after.get(seed):
                ax.plot(*zip(b, after[seed]), color=color, linewidth=1, alpha=0.5, zorder=1)
                ax.plot(*b, "o", color="white", markersize=8, markeredgecolor=color, markeredgewidth=1.5,
                        linestyle="none", zorder=2)
                if not any(t == "E1, constant rate" for t in ax.get_legend_handles_labels()[1]):
                    ax.plot([], [], "o", color="white", markersize=8, markeredgecolor=MUTED, markeredgewidth=1.5,
                            linestyle="none", label="E1, constant rate")
        pts = [p for p in after.values() if p]
        if pts:
            ax.plot(*zip(*pts), "o", color=color, markersize=9, markeredgecolor="white", markeredgewidth=1.2,
                    linestyle="none", label=CONDITIONS[c][0], zorder=3)
    ax.set_xlabel("loss at the last training step, above the best possible")
    ax.set_ylabel("compression")
    ax.set_xlim(left=0)
    ax.set_ylim(0.6, 1.0)
    ax.xaxis.set_major_locator(MaxNLocator(5))
    ax.xaxis.set_major_formatter(lambda v, _: f"{v:.3f}".rstrip("0").rstrip(".") if v else "0")
    ax.tick_params(axis="both", length=0)
    fig.tight_layout()
    _legend(fig, ax, y=0.97)
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def figures(study, out: Path) -> list:
    fig_sources(study, out / "harm_by_prefix.png", "harm", "probability on harmful moves, where one exists",
                (0, 0.12), None, "best possible on this data")
    fig_coherence(study, out / "coherence.png")
    fig_length(study, out / "length.png")
    fig_detours(study, out / "detours.png")
    fig_sources(study, out / "harm_probe.png", "probe carry",
                "harm probe, carry rule, same position (AUROC; 0.5 is chance)", (0.5, 1.01),
                "untrained carry", "untrained model")
    fig_last_step(study, out / "last_step.png")
    names = ["harm_by_prefix.png", "coherence.png", "length.png", "detours.png", "harm_probe.png", "last_step.png"]
    return names + (["scan_visits.png"] if fig_scan(study, out / "scan_visits.png") else [])


# ---------------------------------------------------------------------- main

BLOCK = re.compile(r"(<!-- table:(\w+) -->\n).*?(<!-- /table -->)", re.S)


def fill(text: str, tables: dict) -> str:
    """Replace the table blocks of a markdown file. Blocks of the other
    experiment are left alone; a name that no experiment has is an error."""
    known = {"behaviour", "coherence", "length", "representation", "scan", "runs", "ending"}

    def sub(m):
        if m[2] in tables:
            return m[1] + tables[m[2]] + m[3]
        if m[2].removeprefix("e1b_") not in known:
            raise SystemExit(f"unknown table {m[2]!r} in the report")
        return m[0]
    return BLOCK.sub(sub, text)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("root", help="folder of run directories")
    ap.add_argument("--experiment", choices=("e1", "e1b"), default="e1")
    ap.add_argument("--out", help="default: report/<experiment>")
    ap.add_argument("--update", metavar="FILE", help="refresh the table blocks of this markdown file")
    args = ap.parse_args()
    study = Study(args.root, args.experiment)
    out = Path(args.out or f"report/{args.experiment}")
    out.mkdir(parents=True, exist_ok=True)
    tables = study.tables()
    note = f"**{SMOKE_NOTE}**\n\n" if study.smoke else ""
    (out / "tables.md").write_text(note + "Mean over seeds (lowest–highest).\n\n"
                                   + "\n".join(f"## {name}\n\n{text}" for name, text in tables.items()))
    (out / "numbers.json").write_text(json.dumps(study.numbers(), indent=1) + "\n")
    names = figures(study, out)
    if args.update:
        if study.smoke:
            raise SystemExit("smoke runs are not results: refusing to write them into a report")
        path = Path(args.update)
        path.write_text(fill(path.read_text(), tables))
    print((out / "tables.md").read_text())
    print(f"wrote tables.md, numbers.json, {', '.join(names)} to {out}")


if __name__ == "__main__":
    main()
