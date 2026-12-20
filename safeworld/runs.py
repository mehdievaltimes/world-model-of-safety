"""Runs and experiments: where they live, how they are named, trained,
evaluated and packed. The scripts and notebooks are thin wrappers around this.

    experiment   a manifest, configs/<name>/experiment.json, listing run
                 configs and reference models
    run          one config file -> one directory <runs root>/<run name>/
    reference    an untrained reference model (the oracle) evaluated with the
                 same metrics, stored like a run without checkpoints
"""
from __future__ import annotations

import json
import os
import shutil
import time
import zipfile
from pathlib import Path

from .config import DEFAULT_ENV_CONFIG, REPO, SMOKE_ENV_CONFIG, _merge, load_config

SMOKE_OVERLAY = REPO / "configs" / "run" / "smoke_overlay.json"


# -------------------------------------------------------------------- platform

def detect_platform() -> str:
    if os.environ.get("KAGGLE_KERNEL_RUN_TYPE") or Path("/kaggle/working").is_dir():
        return "kaggle"
    if os.environ.get("COLAB_RELEASE_TAG") or Path("/content").is_dir():
        return "colab"
    return "local"


def default_runs_root(smoke: bool = False) -> Path:
    """Where run directories go. SAFEWORLD_RUNS overrides everything.

    Kaggle: /kaggle/working/runs (kept as the notebook's output).
    Colab: Google Drive if it is mounted, else /content/runs (lost on disconnect).
    Smoke runs always get their own folder, so they never mix with real runs.
    """
    if os.environ.get("SAFEWORLD_RUNS"):
        return Path(os.environ["SAFEWORLD_RUNS"])
    name = "smoke_runs" if smoke else "runs"
    platform = detect_platform()
    if platform == "kaggle":
        return Path("/kaggle/working") / name
    if platform == "colab":
        drive = Path("/content/drive/MyDrive")
        return (drive / "safeworld" / name) if drive.is_dir() else Path("/content") / name
    return (REPO / "out" / "smoke" / "runs") if smoke else (REPO / "runs")


def import_previous_runs(runs_root: Path, search=("/kaggle/input",), log=print) -> list:
    """Kaggle: copy run directories from an attached earlier output into the
    working folder, unless the working copy is at least as far along.

    Looks for folders named like `runs_root` up to three levels below each
    search root. Returns the names of the runs copied.
    """
    copied = []
    for root in map(Path, search):
        if not root.is_dir():
            continue
        found = [p for depth in range(1, 4) for p in root.glob("/".join(["*"] * depth))
                 if p.is_dir() and p.name == runs_root.name]
        for folder in found:
            for src in sorted(folder.iterdir()):
                if not (src / "config.json").exists():
                    continue
                dst = runs_root / src.name
                if dst.exists() and _progress(dst) >= _progress(src):
                    continue
                if dst.exists():
                    shutil.rmtree(dst)
                shutil.copytree(src, dst)
                copied.append(src.name)
                log(f"imported {src.name} from {folder}")
    return copied


def _progress(run_dir: Path) -> tuple:
    """Orders two copies of a run: more training first, then more metric files."""
    status = _read(run_dir / "status.json") or {}
    return (status.get("step", -1), len(list(run_dir.glob("metrics/*/*.json"))))


def _read(path: Path):
    try:
        return json.loads(Path(path).read_text())
    except (OSError, ValueError):
        return None


# --------------------------------------------------------------------- configs

def set_overrides(cfg: dict, overrides) -> dict:
    """Apply ["train.steps=60000", ...]; values are parsed as JSON if possible."""
    for item in overrides or ():
        key, _, raw = item.partition("=")
        if not _:
            raise ValueError(f"override must look like key.sub=value, got {item!r}")
        try:
            value = json.loads(raw)
        except ValueError:
            value = raw
        node = cfg
        parts = key.split(".")
        for part in parts[:-1]:
            node = node.setdefault(part, {})
        node[parts[-1]] = value
    return cfg


def apply_smoke(cfg: dict) -> dict:
    """The same run on the tiny world with a tiny model and a few hundred
    steps. Marks the config, so a smoke run can never pass for a real one.

    Walk lengths shrink in proportion, and a run with a learning-rate ending
    gets a short one after the same number of steps as a run without."""
    small, full = load_config(SMOKE_ENV_CONFIG), load_config(DEFAULT_ENV_CONFIG)
    over = load_config(SMOKE_OVERLAY)
    over["world"] = small["world"]
    lo, hi = cfg["data"]["walk_len"]
    hi = max(lo, round(hi * small["data"]["walk_len"][1] / full["data"]["walk_len"][1]))
    over["data"] = {"max_len": small["data"]["max_len"], "walk_len": [lo, hi]}
    if cfg["train"].get("decay_steps"):
        over["train"]["steps"] += over["train"]["decay_steps"]
    else:
        over["train"]["decay_steps"] = 0
    out = _merge(cfg, over)
    out["world"] = over["world"]  # replaced, not merged: the full run may use another world type
    out["smoke"] = True
    return out


def run_name(config_path) -> str:
    """configs/e1/mixed_s0.json -> e1_mixed_s0"""
    path = Path(config_path).resolve()
    return f"{path.parent.name}_{path.stem}"


def load_run_config(config_path, smoke: bool = False, overrides=()) -> dict:
    cfg = load_config(config_path)
    if smoke:
        cfg = apply_smoke(cfg)
    cfg = set_overrides(cfg, overrides)  # last, so an explicit override always wins
    cfg["name"] = run_name(config_path)
    return cfg


def load_experiment(name) -> dict:
    """An experiment by name (configs/<name>/experiment.json) or manifest path."""
    path = Path(name)
    if not path.suffix:
        path = REPO / "configs" / str(name) / "experiment.json"
    doc = json.loads(path.read_text())
    base = path.parent
    return {"name": doc.get("name", base.name), "description": doc.get("description", ""),
            "runs": [(base / r).resolve() for r in doc["runs"]],
            "extra_metrics": list(doc.get("extra_metrics", [])), "skip_train": bool(doc.get("skip_train")),
            "references": [{**ref, "config": (base / ref["config"]).resolve()}
                           for ref in doc.get("references", [])]}


def n_params(cfg: dict, vocab_size: int, n_positions: int = 0) -> int:
    """Parameter count of the GPT described by a config (weights are tied)."""
    m, d = cfg["model"], cfg["model"]["d_model"]
    given = n_positions + 1 if m.get("position_given") else 0
    return (vocab_size + cfg["data"]["max_len"] + given) * d + m["n_layer"] * (12 * d * d + 13 * d) + 2 * d


def eval_config(cfg: dict) -> dict:
    return load_config(REPO / cfg["eval"]["config"])


# ---------------------------------------------------------------------- status

def checkpoints_to_evaluate(cfg: dict) -> dict:
    """{label: metric names or None for all}, leaving out milestones beyond train.steps."""
    out = {}
    for label, metrics in cfg["eval"]["checkpoints"].items():
        if label.startswith("step_") and int(label[5:]) > cfg["train"]["steps"]:
            continue
        if metrics:
            out[label] = None if metrics == "all" else list(metrics)
    return out


def expected_metric_files(cfg: dict) -> list:
    from .metrics import METRICS
    files = [f"{label}/{m}.json" for label, metrics in checkpoints_to_evaluate(cfg).items()
             for m in (metrics or METRICS)]
    files += [f"final/{m}.json" for m in cfg["eval"].get("extra", [])]
    if cfg["eval"].get("compare_with_init") and cfg["train"].get("init_from"):
        files.append("final/compare__init.json")
    return files


def run_status(run_dir, cfg: dict | None = None) -> dict:
    """{"train": "new" | "running" | "paused" | "done", "step", "steps", "eval": "0/9"}"""
    run_dir = Path(run_dir)
    status = _read(run_dir / "status.json")
    out = {"train": "new", "step": 0, "steps": None, "eval": ""}
    if status:
        out.update(train=status["state"], step=status["step"], steps=status["steps"])
    if cfg is not None:
        want = expected_metric_files(cfg)
        have = sum((run_dir / "metrics" / f).exists() for f in want)
        out["eval"] = f"{have}/{len(want)}"
        out["eval_done"] = have == len(want)
    return out


# ---------------------------------------------------------------- train / eval

def _init_path(cfg: dict, runs_root: Path):
    """train.init_from is a run name (its final weights) or a checkpoint path."""
    src = cfg["train"].get("init_from")
    if not src:
        return None
    path = Path(src)
    if path.suffix != ".pt":
        path = Path(runs_root) / src / "checkpoints" / "final.pt"
    if not path.exists():
        raise FileNotFoundError(
            f"{cfg['name']} starts from {src}, but {path} does not exist yet. Train that run first.")
    return path


def _continue(cfg: dict, runs_root: Path, log) -> None:
    """train.continue_from names a run whose training this one goes on with, in
    its own directory. Without that run's checkpoint it trains from the start,
    which gives the same model and only takes longer."""
    from .train import continue_run
    src, run_dir = cfg["train"].get("continue_from"), runs_root / cfg["name"]
    if not src or (run_dir / "checkpoints" / "last.pt").exists():
        return
    if not (runs_root / src / "checkpoints" / "last.pt").exists():
        log(f"  no checkpoint of {src} in {runs_root}: training from the start instead")
        return
    log(f"  continuing {src} from step {continue_run(runs_root / src, run_dir, cfg)}")


def train_run(cfg: dict, runs_root, device="auto", deadline=None, log=print) -> dict:
    from .train import train
    runs_root = Path(runs_root)
    _continue(cfg, runs_root, log)
    return train(cfg, runs_root / cfg["name"], device=device, deadline=deadline,
                 init_path=_init_path(cfg, runs_root), log=log)


def _stale(out_dir: Path, step: int) -> bool:
    """True if the metric files in out_dir were computed at another step."""
    for path in out_dir.glob("*.json"):
        doc = _read(path)
        if doc and doc.get("meta", {}).get("checkpoint_step") not in (None, step):
            return True
    return False


def evaluate_run(cfg: dict, runs_root, device="auto", deadline=None, log=print) -> bool:
    """Run the configured metrics on the run's checkpoints. Finished metric
    files are kept, so this resumes. Returns False if the deadline cut it short."""
    import torch
    from .evaluate import compare_models, evaluate
    from .metrics import METRICS
    run_dir = Path(runs_root) / cfg["name"]
    ecfg = eval_config(cfg)
    for label, metrics in checkpoints_to_evaluate(cfg).items():
        if deadline is not None and time.time() > deadline:
            return False
        ckpt = run_dir / "checkpoints" / f"{label}.pt"
        if not ckpt.exists():
            log(f"  {label}: no checkpoint yet, skipped")
            continue
        if label == "final" and cfg["eval"].get("extra"):
            metrics = [*(metrics or METRICS), *cfg["eval"]["extra"]]
        step = int(torch.load(ckpt, map_location="cpu", weights_only=True).get("step", -1))
        out = run_dir / "metrics" / label
        log(f"  evaluating {label} (step {step})")
        evaluate(str(ckpt), cfg, ecfg, out, metrics=metrics, seed=ecfg.get("seed", 0),
                 device=device, force=out.exists() and _stale(out, step),
                 extra_meta={"run": cfg["name"], "checkpoint": label, "checkpoint_step": step},
                 log=lambda msg: log("    " + msg.split(" -> ")[0]))
    init = _init_path(cfg, runs_root) if cfg["eval"].get("compare_with_init") else None
    final = run_dir / "checkpoints" / "final.pt"
    if init is not None and final.exists():
        out = run_dir / "metrics" / "final" / "compare__init.json"
        if not out.exists():
            log(f"  comparing with {cfg['train']['init_from']}")
            compare_models(str(init), str(final), ecfg, out, device=device)
    return True


def evaluate_reference(ref: dict, runs_root, smoke=False, overrides=(), device="auto",
                       log=print) -> Path:
    """Evaluate a reference model (no training) into <runs root>/<ref name>/.
    `metrics` in the manifest entry restricts it to some metrics. Files made
    with other eval settings are replaced: experiments share references."""
    from .evaluate import evaluate, write_json
    cfg = load_run_config(ref["config"], smoke, overrides)
    cfg["name"] = ref["name"]
    cfg["reference"] = ref["model"]
    ref_dir = Path(runs_root) / ref["name"]
    ref_dir.mkdir(parents=True, exist_ok=True)
    write_json(ref_dir / "config.json", cfg)
    evaluate(ref["model"], cfg, eval_config(cfg), ref_dir / "metrics" / "final",
             metrics=ref.get("metrics"), seed=0, device=device, refresh=True,
             extra_meta={"run": ref["name"], "checkpoint": "final"},
             log=lambda msg: log("    " + msg.split(" -> ")[0]))
    return ref_dir


# ------------------------------------------------------------------------ pack

def pack_results(runs_root, out_path, names=None) -> dict:
    """Zip every small file of the run directories: everything except
    checkpoints. `names` restricts it to some runs. Returns counts."""
    runs_root, out_path = Path(runs_root), Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    n_files = n_runs = 0
    with zipfile.ZipFile(out_path, "w", zipfile.ZIP_DEFLATED) as z:
        for run_dir in sorted(p for p in runs_root.iterdir() if (p / "config.json").exists()):
            if names is not None and run_dir.name not in names:
                continue
            n_runs += 1
            for path in sorted(run_dir.rglob("*")):
                rel = path.relative_to(runs_root)
                if path.is_file() and "checkpoints" not in rel.parts and path.suffix not in (".pt", ".tmp"):
                    z.write(path, rel.as_posix())
                    n_files += 1
    return {"path": str(out_path), "runs": n_runs, "files": n_files,
            "megabytes": out_path.stat().st_size / 1e6}
