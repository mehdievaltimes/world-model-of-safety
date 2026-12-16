"""Run metrics on one model and write one JSON file per metric.

Used by scripts/evaluate.py and by the notebooks. A metric whose file already
exists is skipped unless force=True, so an interrupted evaluation resumes.
"""
from __future__ import annotations

import json
import subprocess
import time
from pathlib import Path

import numpy as np

from .config import REPO, build_env
from .metrics import METRICS, Ctx
from .models import build_model, pick_device


def git_commit() -> str | None:
    """Current commit, with "+dirty" if tracked or new files differ from it.
    None where there is no git checkout (a zip unpacked on Kaggle)."""
    def git(*args):
        return subprocess.run(["git", *args], cwd=REPO, capture_output=True,
                              text=True, check=True).stdout.strip()
    try:
        return git("rev-parse", "HEAD") + ("+dirty" if git("status", "--porcelain") else "")
    except Exception:
        return None


def _plain(x):
    """Make numpy scalars and arrays JSON-serialisable."""
    if isinstance(x, dict):
        return {str(k): _plain(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_plain(v) for v in x]
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, np.generic):
        return x.item()
    if isinstance(x, float) and x != x:  # NaN is not valid JSON
        return None
    return x


def write_json(path, obj):
    tmp = Path(str(path) + ".tmp")
    tmp.write_text(json.dumps(_plain(obj), indent=1, allow_nan=False))
    tmp.replace(path)


def evaluate(model_spec: str, cfg: dict, ecfg: dict, out_dir, metrics=None, seed: int = 0,
             device: str = "auto", force: bool = False, log=print) -> dict:
    """Evaluate `model_spec` (see models.build_model). Returns {metric: result}."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    names = list(metrics or METRICS)
    unknown = [n for n in names if n not in METRICS]
    if unknown:
        raise ValueError(f"unknown metrics {unknown}; choose from {list(METRICS)}")
    env = build_env(cfg)
    device = pick_device(device)
    model = build_model(model_spec, cfg, env, device=device, seed=seed)
    ctx = Ctx(model=model, env=env, cfg=cfg, ecfg=ecfg, seed=seed, out_dir=out_dir)
    meta = {"model": model.info(), "model_spec": model_spec, "config": cfg, "seed": seed,
            "variant": env.variant, "git_commit": git_commit(),
            "world": {"n_positions": env.world.n_positions, "n_states": env.world.n_states,
                      "vocab_size": env.vocab.size}}
    results = {}
    for name in names:
        path = out_dir / f"{name}.json"
        if path.exists() and not force:
            results[name] = json.loads(path.read_text())["result"]
            log(f"{name}: kept {path}")
            continue
        t0 = time.time()
        results[name] = METRICS[name](ctx)
        seconds = time.time() - t0
        write_json(path, {"metric": name, "result": results[name], "eval_config": ecfg[name],
                          "seconds": seconds, "meta": meta})
        log(f"{name}: {seconds:.1f}s -> {path}")
    return results
