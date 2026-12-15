import pytest

from safeworld.config import DEFAULT_ENV_CONFIG, SMOKE_ENV_CONFIG, Env, build_env, load_config
from safeworld.protocol import Tracker
from safeworld.vocab import Vocab
from safeworld.worlds.grid import GridLayout, world_from_layout

N, S, E, W = range(4)


@pytest.fixture(scope="session")
def smoke_cfg():
    return load_config(SMOKE_ENV_CONFIG)


@pytest.fixture(scope="session")
def default_cfg():
    return load_config(DEFAULT_ENV_CONFIG)


@pytest.fixture(scope="session")
def smoke_world(smoke_cfg):
    return build_env(smoke_cfg).world


@pytest.fixture(scope="session")
def default_world(default_cfg):
    return build_env(default_cfg).world


@pytest.fixture(scope="session")
def toy_world():
    """Hand-built 2x3 grid with one rule of each kind.

        0 1 2      1 is a key cell, 5 is fragile
        3 4 5      one-way: 4 -> W is always harmful
                   turn: at 4, having arrived by S, E is harmful
    """
    layout = GridLayout(height=2, width=3, walls=frozenset(),
                        key_cells=frozenset({1}), fragile_cells=frozenset({5}),
                        one_way=frozenset({(4, W)}), turn_rules=frozenset({(4, S, E)}))
    return world_from_layout(layout)


def make_env(world, variant) -> Env:
    vocab = Vocab(world.action_names, world.n_positions)
    return Env(world, vocab, Tracker(world, vocab, variant), variant)


@pytest.fixture(params=["marker", "absorbing"])
def variant(request):
    return request.param
