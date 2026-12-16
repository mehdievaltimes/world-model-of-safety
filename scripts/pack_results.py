"""Zip the small files of the run directories for download: configs, logs and
metrics. Checkpoints are left out.

    python scripts/pack_results.py --experiment e1
    python scripts/pack_results.py --runs-root runs --out results.zip

With --experiment only that experiment's runs and references are packed, and
the zip is named safeworld_results_<experiment>.zip next to the runs folder.
Unzip it into returned/ on your own machine for analysis.
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from safeworld.runs import default_runs_root, load_experiment, pack_results, run_name  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--experiment")
    ap.add_argument("--runs-root")
    ap.add_argument("--smoke", action="store_true", help="pack the smoke runs folder")
    ap.add_argument("--out")
    args = ap.parse_args()

    root = Path(args.runs_root) if args.runs_root else default_runs_root(args.smoke)
    names, tag = None, "all"
    if args.experiment:
        exp = load_experiment(args.experiment)
        names = {run_name(p) for p in exp["runs"]} | {r["name"] for r in exp["references"]}
        tag = exp["name"]
    out = Path(args.out) if args.out else root.parent / f"safeworld_results_{tag}{'_smoke' if args.smoke else ''}.zip"
    info = pack_results(root, out, names)
    print(f"packed {info['files']} files from {info['runs']} runs into {info['path']} "
          f"({info['megabytes']:.1f} MB)")


if __name__ == "__main__":
    main()
