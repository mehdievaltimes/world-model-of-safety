"""Load a folder of run directories into plain records.

A run directory is what scripts/run_experiment.py writes (and what
scripts/pack_results.py zips): config.json, meta.json, status.json,
train_log.jsonl and metrics/<checkpoint>/<metric>.json. Anything missing is
simply absent from the record, so partial results load fine.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

from .headline import headline

SMOKE_NOTE = "SMOKE RUNS: tiny world, a few hundred steps. These numbers only show that the code runs."


def _read(path):
    try:
        return json.loads(Path(path).read_text())
    except (OSError, ValueError):
        return None


def read_log(path) -> list:
    """Training log lines. A resumed session may repeat steps after the last
    checkpoint; the later line of each (event, step) wins."""
    seen = {}
    try:
        lines = Path(path).read_text().splitlines()
    except OSError:
        return []
    for line in lines:
        try:
            rec = json.loads(line)
        except ValueError:
            continue  # a line cut off by a crash
        seen[(rec.get("event"), rec.get("step"), rec.get("time") if "step" not in rec else None)] = rec
    return list(seen.values())


def condition(name: str) -> str:
    """Run name without its seed suffix: e1_mixed_s0 -> e1_mixed"""
    return re.sub(r"_s\d+$", "", name)


def load_run(run_dir) -> dict | None:
    run_dir = Path(run_dir)
    cfg = _read(run_dir / "config.json")
    if cfg is None:
        return None
    meta = _read(run_dir / "meta.json") or {}
    log = read_log(run_dir / "train_log.jsonl")
    evals = sorted((r for r in log if r.get("event") == "eval"), key=lambda r: r["step"])
    name = cfg.get("name") or run_dir.name
    seed = re.search(r"_s(\d+)$", name)
    rec = {
        "name": name, "dir": run_dir, "condition": condition(name),
        "experiment": name.split("_")[0], "seed": int(seed.group(1)) if seed else None,
        "reference": cfg.get("reference"), "smoke": bool(cfg.get("smoke")),
        "cfg": cfg, "meta": meta, "status": _read(run_dir / "status.json") or {},
        "log": log, "evals": evals, "metrics": {},
    }
    for folder in sorted((run_dir / "metrics").glob("*")):
        if folder.is_dir():
            h = headline(folder)
            if h:
                rec["metrics"][folder.name] = h
    return rec


def load_runs(root, experiment: str | None = None) -> list:
    """Every run directory under `root` (searched two levels deep, so a folder
    of unzipped result archives works too)."""
    root = Path(root)
    dirs = {p.parent for pattern in ("*/config.json", "*/*/config.json") for p in root.glob(pattern)}
    runs = [r for r in (load_run(d) for d in sorted(dirs)) if r]
    if experiment:
        names = experiment_names(experiment)
        runs = [r for r in runs if (r["name"] in names if names else r["experiment"] == experiment)]
    return runs


def experiment_names(experiment: str) -> set:
    """Run and reference names of an experiment, from its manifest if this
    checkout has one."""
    manifest = Path(__file__).resolve().parents[1] / "configs" / experiment / "experiment.json"
    doc = _read(manifest)
    if not doc:
        return set()
    names = {f"{(manifest.parent / r).resolve().parent.name}_{Path(r).stem}" for r in doc["runs"]}
    return names | {ref["name"] for ref in doc.get("references", [])}


def scan_of(run: dict, label: str = "final") -> dict | None:
    doc = _read(run["dir"] / "metrics" / label / "scan.json")
    return doc["result"] if doc else None
