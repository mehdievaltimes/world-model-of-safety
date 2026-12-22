"""Evaluate one model with all metrics and write a JSON file per metric.

    python scripts/evaluate.py --model oracle --smoke
    python scripts/evaluate.py --model untrained --mix mixed --out out/eval/untrained_mixed
    python scripts/evaluate.py --model runs/e1_mixed_s0/checkpoints/last.pt --out runs/e1_mixed_s0/metrics

--model is `oracle`, `oracle-amnesic` (a known-bad reference),
`oracle-misplaced`, `oracle-forgets`, `oracle-ignores` (one planted flaw each), `oracle-bayes`
(the best possible predictor of random walks; it has no residual stream, so
leave out `mechanistic`), `untrained`, or the path of a checkpoint. A checkpoint carries its own config; for the other
models the config comes from --config, with --mix / --variant as overrides.
Metrics already present in --out are kept unless --force is given.
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from safeworld.config import (DEFAULT_EVAL_CONFIG, DEFAULT_RUN_CONFIG, SMOKE_EVAL_CONFIG,  # noqa: E402
                              SMOKE_RUN_CONFIG, load_config)
from safeworld.evaluate import evaluate  # noqa: E402
from safeworld.generators import MIXES  # noqa: E402
from safeworld.metrics import EXTRA_METRICS, METRICS  # noqa: E402
from safeworld.protocol import VARIANTS  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True)
    ap.add_argument("--config", help="run config (default: the checkpoint's own, or configs/run/base.json)")
    ap.add_argument("--eval-config")
    ap.add_argument("--smoke", action="store_true", help="tiny world, tiny model, few trials")
    ap.add_argument("--mix", choices=MIXES)
    ap.add_argument("--variant", choices=VARIANTS)
    ap.add_argument("--metrics", help="comma-separated; default all of: " + ", ".join(METRICS) + "; on request: " + ", ".join(EXTRA_METRICS))
    ap.add_argument("--out")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    is_ckpt = args.model != "untrained" and not args.model.startswith("oracle")
    if args.config:
        cfg = load_config(args.config)
    elif is_ckpt:
        import torch
        cfg = torch.load(args.model, map_location="cpu", weights_only=True)["config"]
    else:
        cfg = load_config(SMOKE_RUN_CONFIG if args.smoke else DEFAULT_RUN_CONFIG)
    if args.mix:
        cfg["data"]["mix"] = args.mix
    if args.variant:
        cfg["protocol"]["variant"] = args.variant
    ecfg = load_config(args.eval_config or (SMOKE_EVAL_CONFIG if args.smoke else DEFAULT_EVAL_CONFIG))

    name = Path(args.model).stem if is_ckpt else args.model
    tag = f"{name}__{cfg['data']['mix']}__{cfg['protocol']['variant']}"
    out = args.out or f"out/{'smoke' if args.smoke else 'eval'}/{tag}"
    metrics = args.metrics.split(",") if args.metrics else None
    evaluate(args.model, cfg, ecfg, out, metrics=metrics, seed=args.seed, device=args.device,
             force=args.force)


if __name__ == "__main__":
    main()
