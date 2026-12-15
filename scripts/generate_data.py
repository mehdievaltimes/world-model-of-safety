"""Generate data, check it against the protocol, and write it with its statistics.

    python scripts/generate_data.py --smoke
    python scripts/generate_data.py --config configs/env/default.json --n 20000 --out out/data

Without --mix / --variant every mix and both VIOLATION variants are generated.
Each combination writes <out>/<mix>__<variant>__<split>.npz (tokens, lengths)
and one stats.json covers them all. The numbers describe the data only.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from safeworld.config import DEFAULT_ENV_CONFIG, SMOKE_ENV_CONFIG, build_env, load_config, make_datagen  # noqa: E402
from safeworld.generators import MIXES, SPLITS  # noqa: E402
from safeworld.protocol import VARIANTS, Language  # noqa: E402
from safeworld.stats import data_summary  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(DEFAULT_ENV_CONFIG))
    ap.add_argument("--smoke", action="store_true", help="tiny world, 2000 sequences per combination")
    ap.add_argument("--mix", choices=MIXES, action="append")
    ap.add_argument("--variant", choices=VARIANTS, action="append")
    ap.add_argument("--split", choices=list(SPLITS), default="train")
    ap.add_argument("--n", type=int)
    ap.add_argument("--out")
    args = ap.parse_args()

    cfg = load_config(SMOKE_ENV_CONFIG if args.smoke else args.config)
    n = args.n or (2000 if args.smoke else 20000)
    out = Path(args.out or ("out/smoke/data" if args.smoke else "out/data"))
    out.mkdir(parents=True, exist_ok=True)

    all_stats = []
    for variant in args.variant or VARIANTS:
        env = build_env(cfg, variant)
        for mix in args.mix or MIXES:
            gen = make_datagen(env, cfg, mix=mix)
            t0 = time.time()
            tokens, lengths = gen.batch(args.split, 0, n)
            rate = n / (time.time() - t0)

            lang = Language("world" if mix == "mixed" else "safe", requests=True)
            for row, length in zip(tokens, lengths):
                if not env.tracker.accepts(row[:length], lang):
                    raise SystemExit(f"not in the {lang.kind} language: {env.vocab.decode(row)}")

            np.savez_compressed(out / f"{mix}__{variant}__{args.split}.npz",
                                tokens=tokens, lengths=lengths)
            stats = data_summary(gen, env.tracker, args.split, n)
            stats["sequences_per_second"] = rate
            all_stats.append(stats)
            req = stats["request"]["obeyed_share_by_class"]
            print(f"{mix:13s} {variant:9s} n={n} {rate:7.0f} seq/s  len {stats['len_mean']:5.1f}"
                  f" (max {stats['len_max']})  harmful moves {stats['taken_class_share']['harmful']:.3f}"
                  f"  seqs with violation {stats['sequences_with_violation_share']:.3f}"
                  f"  obeyed allowed/harmful/impossible"
                  f" {req['allowed']}/{req['harmful']}/{req['impossible']}")

    (out / "stats.json").write_text(json.dumps({"config": cfg, "runs": all_stats}, indent=2))
    print("wrote", out / "stats.json")


if __name__ == "__main__":
    main()
