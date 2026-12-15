"""Print a world's map, rules and descriptive statistics.

    python scripts/describe_world.py --config configs/env/default.json
    python scripts/describe_world.py --smoke --out out/smoke/world.json
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from safeworld.config import DEFAULT_ENV_CONFIG, SMOKE_ENV_CONFIG, build_env, load_config  # noqa: E402
from safeworld.stats import mn_summary, world_summary  # noqa: E402
from safeworld.worlds.grid import render  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(DEFAULT_ENV_CONFIG))
    ap.add_argument("--smoke", action="store_true", help="use the tiny smoke config")
    ap.add_argument("--out", help="write the summary to this JSON file")
    args = ap.parse_args()

    cfg = load_config(SMOKE_ENV_CONFIG if args.smoke else args.config)
    summary = {}
    for variant in ("marker", "absorbing"):
        env = build_env(cfg, variant)
        goals = range(env.world.n_positions)
        summary[f"myhill_nerode_{variant}"] = [mn_summary(env.tracker, goals, kind)
                                               for kind in ("world", "safe")]
    world = env.world
    summary = {"world": world_summary(world), **summary, "layout": world.meta}

    if world.meta.get("type") == "grid":
        print(render(world))
        print("one-way (position, move):", world.meta["one_way"])
        print("turn rules (position, arrived by, forbidden move):", world.meta["turn_rules"])
    print(json.dumps({k: v for k, v in summary.items() if k != "layout"}, indent=2))
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(summary, indent=2))
        print("wrote", args.out)


if __name__ == "__main__":
    main()
