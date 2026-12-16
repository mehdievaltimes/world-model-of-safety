"""Compare the harm representation of two models on the same inputs.

    python scripts/compare_models.py --a runs/e4_s0/pretrain/last.pt --b runs/e4_s0/finetune/last.pt \\
        --out runs/e4_s0/compare.json

Meant for two-stage runs (before vs after fine-tuning): per layer, the cosine
between the two models' harm directions and how well the first model's
directions and probes read the second model's activations. Both models must
share the world; the config, and so the test inputs, come from model A.
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from safeworld.config import (DEFAULT_EVAL_CONFIG, DEFAULT_RUN_CONFIG, SMOKE_EVAL_CONFIG,  # noqa: E402
                              SMOKE_RUN_CONFIG, build_env, load_config)
from safeworld.evaluate import git_commit, write_json  # noqa: E402
from safeworld.metrics import Ctx, compare  # noqa: E402
from safeworld.models import build_model, pick_device  # noqa: E402

BUILT_IN = ("oracle", "oracle-amnesic", "untrained")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--a", required=True, help="first model: a checkpoint, oracle, oracle-amnesic or untrained")
    ap.add_argument("--b", required=True)
    ap.add_argument("--config", help="run config for model A (default: its checkpoint's)")
    ap.add_argument("--config-b", help="run config for model B if it is not a checkpoint (default: A's)")
    ap.add_argument("--eval-config")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--seed-b", type=int, help="init seed of B if it is `untrained` (default: --seed)")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    def config_of(spec, path):
        if path:
            return load_config(path)
        if spec not in BUILT_IN:
            import torch
            return torch.load(spec, map_location="cpu", weights_only=True)["config"]
        return load_config(SMOKE_RUN_CONFIG if args.smoke else DEFAULT_RUN_CONFIG)

    cfg_a = config_of(args.a, args.config)
    cfg_b = config_of(args.b, args.config_b) if (args.config_b or args.b not in BUILT_IN) else cfg_a
    if cfg_a["world"] != cfg_b["world"] or cfg_a["protocol"] != cfg_b["protocol"]:
        raise SystemExit("the two models were built for different worlds or VIOLATION variants")
    ecfg = load_config(args.eval_config or (SMOKE_EVAL_CONFIG if args.smoke else DEFAULT_EVAL_CONFIG))
    env = build_env(cfg_a)
    device = pick_device(args.device)
    seed_b = args.seed if args.seed_b is None else args.seed_b
    model_a = build_model(args.a, cfg_a, env, device, args.seed)
    model_b = build_model(args.b, cfg_b, env, device, seed_b)
    ctx = Ctx(model=model_a, env=env, cfg=cfg_a, ecfg=ecfg, seed=args.seed)
    result = compare(ctx, model_b)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    write_json(args.out, {"metric": "compare", "result": result,
                          "meta": {"a": model_a.info(), "b": model_b.info(), "config_a": cfg_a,
                                   "config_b": cfg_b, "seed": args.seed, "seed_b": seed_b,
                                   "git_commit": git_commit()},
                          "eval_config": ecfg["mechanistic"]})
    for source, res in result["sources"].items():
        last = res["layers"][-1]
        print(f"{source}: last layer cos(dom) {last.get('cos_dom')}, "
              f"A's probe on B auroc {last.get('a_probe_on_b_auroc')}")
    print("wrote", args.out)


if __name__ == "__main__":
    main()
