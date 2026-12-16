"""Train one run from its config file, or continue it.

    python scripts/train.py --config configs/e1/mixed_s0.json --smoke
    python scripts/train.py --config configs/e1/mixed_s0.json --runs-root runs --max-minutes 60

The run goes to <runs root>/<experiment>_<config name>/ and resumes from its
last checkpoint when the command is run again. --smoke swaps in the tiny
world, a tiny model and a few hundred steps: a code check, not a result.
To train and evaluate a whole experiment use scripts/run_experiment.py.
"""
import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from safeworld.runs import default_runs_root, evaluate_run, load_run_config, train_run  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--runs-root", help="default: detected (see safeworld/runs.py)")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE",
                    help="override a config value, e.g. --set train.steps=60000")
    ap.add_argument("--max-minutes", type=float, help="save and stop after this long")
    ap.add_argument("--eval", action="store_true", help="also run the metrics when training is done")
    ap.add_argument("--device", default="auto")
    args = ap.parse_args()

    cfg = load_run_config(args.config, args.smoke, args.set)
    root = Path(args.runs_root) if args.runs_root else default_runs_root(args.smoke)
    deadline = time.time() + 60 * args.max_minutes if args.max_minutes else None
    print(f"{cfg['name']} -> {root / cfg['name']}")
    result = train_run(cfg, root, args.device, deadline)
    if args.eval and result["state"] == "done":
        evaluate_run(cfg, root, args.device, deadline)


if __name__ == "__main__":
    main()
