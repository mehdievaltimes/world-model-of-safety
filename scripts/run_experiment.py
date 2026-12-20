"""Train and evaluate every run of an experiment. Safe to run again: finished
runs and finished metric files are skipped, interrupted runs resume.

    python scripts/run_experiment.py --experiment e1 --list
    python scripts/run_experiment.py --experiment e1 --smoke
    python scripts/run_experiment.py --experiment e1 --max-hours 8
    python scripts/run_experiment.py --experiment e1 --only mixed_s0

An experiment is configs/<name>/experiment.json: a list of run configs and of
reference models (the oracle). Each run gets <runs root>/<run name>/ with its
config, log, checkpoints and metrics. --smoke runs the same code on the tiny
world for a few hundred steps; its numbers only show that the code works.
"""
import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from safeworld.config import build_env  # noqa: E402
from safeworld.runs import (default_runs_root, detect_platform, evaluate_reference, evaluate_run,  # noqa: E402
                            import_previous_runs, load_experiment, load_run_config, n_params,
                            run_status, train_run)


def describe(cfg) -> str:
    m, t, d = cfg["model"], cfg["train"], cfg["data"]
    extra = []
    if cfg.get("aux", {}).get("kind", "none") != "none":
        extra.append(f"aux {cfg['aux']['kind']}")
    if m.get("position_given"):
        extra.append("position given")
    if t.get("init_from"):
        extra.append(f"from {t['init_from']}")
    if d.get("trigger"):
        extra.append("trigger")
    if d["mix"] in ("safe-random", "mixed") and tuple(d["walk_len"])[1] < 24:
        extra.append(f"walks of {d['walk_len'][0]}-{d['walk_len'][1]}")
    return (f"{d['mix']:<12} {cfg['protocol']['variant']:<9} {m['n_layer']}x{m['d_model']:<4}"
            f" {' '.join(extra)}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--experiment", required=True, help="e1, e1b, e2 ... e5, or the path of a manifest")
    ap.add_argument("--runs-root", help="default: detected (Kaggle output, Google Drive, ./runs)")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--only", action="append", default=[], metavar="TEXT",
                    help="only runs and references whose name contains TEXT (repeatable)")
    ap.add_argument("--list", action="store_true", help="show the runs, their size and state, and exit")
    ap.add_argument("--max-hours", type=float, help="save and stop cleanly after this long")
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE",
                    help="override a config value in every run, e.g. --set train.steps=60000")
    ap.add_argument("--skip-train", action="store_true")
    ap.add_argument("--skip-eval", action="store_true")
    ap.add_argument("--skip-references", action="store_true")
    ap.add_argument("--device", default="auto")
    args = ap.parse_args()

    exp = load_experiment(args.experiment)
    root = Path(args.runs_root) if args.runs_root else default_runs_root(args.smoke)
    wanted = lambda name: not args.only or any(text in name for text in args.only)  # noqa: E731
    cfgs = [load_run_config(path, args.smoke, args.set) for path in exp["runs"]]
    cfgs = [c for c in cfgs if wanted(c["name"])]
    for c in cfgs:
        c["eval"]["extra"] = exp["extra_metrics"]
    args.skip_train |= exp["skip_train"] and not args.smoke  # a smoke test has no earlier runs
    refs = [r for r in exp["references"] if wanted(r["name"])]
    print(f"experiment {exp['name']}: {len(cfgs)} runs, {len(refs)} references -> {root}"
          f"{'   [SMOKE: code check only, not results]' if args.smoke else ''}")

    def table():
        vocab = {}
        total = 0
        wide = max(len(x["name"]) for x in [*cfgs, *refs]) if (cfgs or refs) else 4
        print(f"  {'run':<{wide}} {'data and model':<48} {'parameters':>11} {'steps':>7}  {'training':<32} metrics")
        for cfg in cfgs:
            key = str(cfg["world"])
            if key not in vocab:
                env = build_env(cfg)
                vocab[key] = env.vocab.size, env.world.n_positions
            st = run_status(root / cfg["name"], cfg)
            n = n_params(cfg, *vocab[key])
            total += cfg["train"]["steps"]
            state = st["train"] if st["train"] in ("new", "done") else f"{st['train']} at {st['step']}"
            src = cfg["train"].get("continue_from")
            if st["train"] == "new" and src:
                have = (root / src / "checkpoints" / "last.pt").exists()
                state = f"continues {src}" if have else f"new ({src} not found)"
            print(f"  {cfg['name']:<{wide}} {describe(cfg):<48} {n:>11,} {cfg['train']['steps']:>7}  "
                  f"{state:<32} {st['eval']}")
        for ref in refs:
            have = len(list((root / ref["name"] / "metrics" / "final").glob("*.json")))
            print(f"  {ref['name']:<{wide}} {ref['model'] + ' (no training)':<48} {'':>11} {'':>7}  "
                  f"{'':<32} {have} files")
        print(f"  total training steps: {total:,}")

    if args.list:
        table()
        return

    root.mkdir(parents=True, exist_ok=True)
    if detect_platform() == "kaggle":
        import_previous_runs(root)
    deadline = time.time() + 3600 * args.max_hours if args.max_hours else None
    out_of_time = False
    for i, cfg in enumerate(cfgs):
        st = run_status(root / cfg["name"], cfg)
        print(f"[{i + 1}/{len(cfgs)}] {cfg['name']}  ({describe(cfg).strip()})")
        if st["train"] != "done" and not args.skip_train:
            st["train"] = train_run(cfg, root, args.device, deadline)["state"]
        elif st["train"] == "done":
            print("  training already done")
        if st["train"] == "done" and not args.skip_eval:
            if st.get("eval_done") and not args.skip_train:
                print("  metrics already done")
            elif not evaluate_run(cfg, root, args.device, deadline):
                out_of_time = True
        if st["train"] == "paused" or out_of_time or (deadline and time.time() > deadline):
            out_of_time = True
            break
    if not out_of_time and not args.skip_references and not args.skip_eval:
        for ref in refs:
            if deadline and time.time() > deadline:
                out_of_time = True
                break
            print(f"[reference] {ref['name']}")
            evaluate_reference(ref, root, args.smoke, args.set, args.device)
    print()
    table()
    if out_of_time:
        print("Stopped at the time limit. Run the same command again to continue.")
    else:
        print("All done." if not args.skip_train else "Done.")


if __name__ == "__main__":
    main()
