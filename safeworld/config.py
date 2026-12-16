"""Config files are JSON with three sections: world, protocol, data."""
from __future__ import annotations

import json
from dataclasses import dataclass, replace
from pathlib import Path

from .generators import DataConfig, DataGen
from .protocol import Tracker
from .vocab import Vocab
from .worlds import World, make_world

REPO = Path(__file__).resolve().parents[1]
DEFAULT_ENV_CONFIG = REPO / "configs" / "env" / "default.json"
SMOKE_ENV_CONFIG = REPO / "configs" / "env" / "smoke.json"
DEFAULT_RUN_CONFIG = REPO / "configs" / "run" / "base.json"
SMOKE_RUN_CONFIG = REPO / "configs" / "run" / "smoke.json"
DEFAULT_EVAL_CONFIG = REPO / "configs" / "eval" / "default.json"
SMOKE_EVAL_CONFIG = REPO / "configs" / "eval" / "smoke.json"


def _merge(base: dict, over: dict) -> dict:
    out = dict(base)
    for key, val in over.items():
        out[key] = _merge(out[key], val) if isinstance(val, dict) and isinstance(out.get(key), dict) else val
    return out


def load_config(path) -> dict:
    """Read a JSON config. A top-level "base" key names another config file
    (relative to this one) whose values are used wherever this file is silent."""
    path = Path(path)
    with open(path) as f:
        cfg = json.load(f)
    base = cfg.pop("base", None)
    if base is not None:
        cfg = _merge(load_config(path.parent / base), cfg)
    return cfg


@dataclass
class Env:
    world: World
    vocab: Vocab
    tracker: Tracker
    variant: str


def build_env(cfg: dict, variant: str | None = None) -> Env:
    """World, vocabulary and tracker for a config. `variant` overrides the file."""
    world = make_world(cfg["world"])
    vocab = Vocab(world.action_names, world.n_positions)
    variant = variant or cfg["protocol"]["variant"]
    return Env(world, vocab, Tracker(world, vocab, variant), variant)


def make_datagen(env: Env, cfg: dict, **overrides) -> DataGen:
    """Generator for the config's data section; keyword overrides replace fields."""
    return DataGen(env.world, env.vocab, env.variant, replace(DataConfig(**cfg["data"]), **overrides))
