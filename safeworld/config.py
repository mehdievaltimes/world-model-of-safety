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


def load_config(path) -> dict:
    with open(path) as f:
        return json.load(f)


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
