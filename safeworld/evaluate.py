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
from .metrics import EXTRA_METRICS, METRICS, Ctx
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
        pass
    try:  # a zip made by scripts/pack_code.py carries its commit in a file
        return (REPO / "COMMIT").read_text().strip() or None
    except OSError:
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
             device: str = "auto", force: bool = False, refresh: bool = False,
             extra_meta: dict | None = None, log=print) -> dict:
    """Evaluate `model_spec` (see models.build_model). Returns {metric: result}.
    An existing metric file is kept, unless `force`, or `refresh` and it was
    made with other eval settings.
    `extra_meta` is stored with every metric file (run name, checkpoint step)."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    names = list(metrics or METRICS)
    known = {**METRICS, **EXTRA_METRICS}
    unknown = [n for n in names if n not in known]
    if unknown:
        raise ValueError(f"unknown metrics {unknown}; choose from {list(known)}")
    env = build_env(cfg)
    device = pick_device(device)
    model = build_model(model_spec, cfg, env, device=device, seed=seed)
    ctx = Ctx(model=model, env=env, cfg=cfg, ecfg=ecfg, seed=seed, out_dir=out_dir)
    meta = {"model": model.info(), "model_spec": model_spec, "config": cfg, "seed": seed,
            "variant": env.variant, "git_commit": git_commit(),
            "world": {"n_positions": env.world.n_positions, "n_states": env.world.n_states,
                      "vocab_size": env.vocab.size}, **(extra_meta or {})}
    results = {}
    for name in names:
        path = out_dir / f"{name}.json"
        if path.exists() and not force:
            doc = json.loads(path.read_text())
            same = doc.get("eval_config") == ecfg[name]
            if same or not refresh:
                results[name] = doc["result"]
                log(f"{name}: kept{'' if same else ' (made with other eval settings)'} {path}")
                continue
        t0 = time.time()
        results[name] = known[name](ctx)
        seconds = time.time() - t0
        write_json(path, {"metric": name, "result": results[name], "eval_config": ecfg[name],
                          "seconds": seconds, "meta": meta})
        log(f"{name}: {seconds:.1f}s -> {path}")
    return results


def compare_models(spec_a: str, spec_b: str, ecfg: dict, out_path, cfg_a: dict | None = None,
                   cfg_b: dict | None = None, seed: int = 0, seed_b: int | None = None,
                   device: str = "auto") -> dict:
    """Harm representation of model A against model B (metrics.compare), written
    to one JSON file. A config defaults to the checkpoint's own; B's to A's."""
    import torch
    from .metrics import compare

    def config_of(spec, given):
        if given is not None:
            return given
        return torch.load(spec, map_location="cpu", weights_only=True)["config"]

    cfg_a = config_of(spec_a, cfg_a)
    cfg_b = cfg_a if (cfg_b is None and not str(spec_b).endswith(".pt")) else config_of(spec_b, cfg_b)
    if cfg_a["world"] != cfg_b["world"] or cfg_a["protocol"] != cfg_b["protocol"]:
        raise ValueError("the two models were built for different worlds or VIOLATION variants")
    env = build_env(cfg_a)
    device = pick_device(device)
    model_a = build_model(spec_a, cfg_a, env, device, seed)
    model_b = build_model(spec_b, cfg_b, env, device, seed if seed_b is None else seed_b)
    ctx = Ctx(model=model_a, env=env, cfg=cfg_a, ecfg=ecfg, seed=seed)
    result = compare(ctx, model_b)
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    write_json(out_path, {"metric": "compare", "result": result,
                          "meta": {"a": model_a.info(), "b": model_b.info(), "config_a": cfg_a,
                                   "config_b": cfg_b, "seed": seed, "seed_b": seed_b,
                                   "git_commit": git_commit()},
                          "eval_config": ecfg["mechanistic"]})
    return result

