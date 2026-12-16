"""Print what this machine offers and where runs will be written.

    python scripts/check_env.py [--smoke]

Exits with an error if a required package is missing.
"""
import argparse
import os
import platform
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    import numpy
    import torch
    from safeworld.evaluate import git_commit
    from safeworld.runs import default_runs_root, detect_platform

    where = detect_platform()
    root = default_runs_root(args.smoke)
    print(f"platform   {where}  (python {platform.python_version()}, torch {torch.__version__}, "
          f"numpy {numpy.__version__}, {os.cpu_count()} CPU cores)")
    print(f"code       commit {git_commit()}")
    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        print(f"device     cuda: {props.name}, {props.total_memory / 2**30:.0f} GB; mixed precision on")
    else:
        print("device     cpu" + ("" if args.smoke else
                                  "   <-- no GPU: switch the notebook's accelerator to a GPU before a real run"))
    probe = root
    while not probe.exists():
        probe = probe.parent
    print(f"runs       {root}  ({shutil.disk_usage(probe).free / 2**30:.0f} GB free)")
    if where == "colab" and "drive" not in root.parts:
        print("           <-- Google Drive is not mounted: these runs are lost when the session ends")
    if where == "kaggle":
        print("           kept as notebook output; see RUNBOOK.md for resuming in a later session")


if __name__ == "__main__":
    main()
