"""Execute the code cells of a notebook with plain Python, in order, in one
namespace. Used to test the notebooks on a laptop without Jupyter.

    python scripts/run_notebook.py notebooks/e1.ipynb --smoke
    python scripts/run_notebook.py notebooks/e1.ipynb --smoke --runs-root /tmp/nb_runs

--smoke sets SAFEWORLD_SMOKE=1, which makes the notebook run its tiny CPU
version. The notebook uses the checkout this script belongs to.
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("notebook")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--runs-root")
    args = ap.parse_args()

    if args.smoke:
        os.environ["SAFEWORLD_SMOKE"] = "1"
    if args.runs_root:
        os.environ["SAFEWORLD_RUNS"] = str(Path(args.runs_root).resolve())
    os.environ.setdefault("SAFEWORLD_CODE", str(REPO))
    cells = json.loads(Path(args.notebook).read_text())["cells"]
    namespace = {"__name__": "__main__"}
    t0 = time.time()
    for i, cell in enumerate(cells):
        if cell["cell_type"] != "code":
            continue
        source = "".join(cell["source"])
        print(f"--- cell {i} ---", flush=True)
        exec(compile(source, f"{args.notebook}[cell {i}]", "exec"), namespace)
    print(f"--- {args.notebook}: all cells ran in {time.time() - t0:.0f} s ---")


if __name__ == "__main__":
    main()
