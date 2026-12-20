"""Write the notebooks in notebooks/, one per experiment, from one template.

    python scripts/make_notebooks.py           # (re)write notebooks/e1.ipynb, e1b.ipynb ... e5.ipynb
    python scripts/make_notebooks.py --check   # fail if a notebook differs from the template

The notebooks hold no experiment logic: after finding the code they only call
the scripts. Their cells are plain Python (no `!` or `%` lines), so
scripts/run_notebook.py can execute them without Jupyter.
"""
import argparse
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

EXPERIMENTS = ("e1", "e1b", "e2", "e3", "e4", "e5", "e1k", "mp", "e1p")
REPO_URL = "https://github.com/mehdievaltimes/world-model-of-safety.git"  # where the notebooks clone the code from

INTRO = """# Experiment {NAME}: {TITLE}

{DESCRIPTION}

Runs on Kaggle and on Colab, top to bottom. It finds the code, trains every run
of the experiment, runs all metrics, and zips the small result files.

- **Before running:** switch the accelerator to a GPU. The code is cloned from
  `REPO_URL` below, which needs internet access. Without it, upload
  `safeworld_code.zip` (made with `python scripts/pack_code.py`) and the
  notebook uses that. Details are in `RUNBOOK.md`.
- **If the session ends early:** run the notebook again. Finished runs are
  skipped and the interrupted one continues from its last checkpoint.
- **What to send back:** the file `safeworld_results_{NAME}.zip` named by the
  last-but-one cell.
"""

SETTINGS = '''EXPERIMENT = "{NAME}"
REPO_URL = "{REPO_URL}"
REPO_REF = ""     # optional branch, tag or commit to check out; empty: the latest code
ONLY = []         # e.g. ["mixed_s0"]: only the runs whose name contains one of these texts
MAX_HOURS = 8.0   # save and stop cleanly after this many hours; run again to continue
EXTRA = []        # extra arguments for scripts/run_experiment.py, e.g. ["--skip-references"]
SMOKE = False     # True: a few-minute test of this notebook on a tiny world; CPU is enough
REQUIRE_DRIVE = True  # Colab: stop if Google Drive cannot be mounted, so that a real run is never lost
'''

BOOTSTRAP = '''# Find the code: an existing checkout, a clone of REPO_URL, or an uploaded safeworld_code.zip.
import glob, importlib.util, os, shutil, signal, subprocess, sys, zipfile
from pathlib import Path

SMOKE = SMOKE or os.environ.get("SAFEWORLD_SMOKE") == "1"
ON_KAGGLE, ON_COLAB = Path("/kaggle/working").is_dir(), "google.colab" in sys.modules
if ON_COLAB and not Path("/content/drive/MyDrive").is_dir():
    try:  # runs are written to Google Drive so that they survive a disconnect
        from google.colab import drive
        drive.mount("/content/drive")
    except Exception as err:
        print("Google Drive is not mounted (", err, "): runs will be lost when the session ends")
    if REQUIRE_DRIVE and not SMOKE and not Path("/content/drive/MyDrive").is_dir():
        raise SystemExit("Stopped: Google Drive is not mounted, so runs would start from zero and be lost when "
                         "the session ends. Run all again and allow access to Google Drive when asked. "
                         "To run without Drive anyway, set REQUIRE_DRIVE = False in the first cell.")
WORK = Path("/kaggle/working" if ON_KAGGLE else "/content" if ON_COLAB else os.getcwd())
# where an uploaded copy of the code may be, and how many folders deep to look
SEARCH = [("/kaggle/input", 3), ("/content", 0), ("/content/drive/MyDrive", 1), (str(WORK), 0)]


def is_code(path):
    return (Path(path) / "safeworld" / "__init__.py").exists() and (Path(path) / "scripts" / "run_experiment.py").exists()


def find_code(search=None, work=None):
    work = Path(work or WORK)
    target = work / "safeworld_code"
    if os.environ.get("SAFEWORLD_CODE"):
        return Path(os.environ["SAFEWORLD_CODE"])
    for here in [Path.cwd(), *Path.cwd().parents][:3]:  # the notebook sits inside a checkout
        if is_code(here):
            return here
    if REPO_URL:
        if (target / ".git").is_dir():
            subprocess.run(["git", "-C", str(target), "pull", "--ff-only"], check=False)
        else:
            subprocess.run(["git", "clone", REPO_URL, str(target)], check=False)
        if is_code(target):
            if REPO_REF:
                subprocess.run(["git", "-C", str(target), "checkout", REPO_REF], check=True)
            return target
        print("Could not clone", REPO_URL, "(no internet access?). Looking for an uploaded copy of the code.")
    for root, max_depth in (search or SEARCH):
        for depth in range(max_depth + 1):
            stars = ["*"] * depth
            for hit in sorted(glob.glob(os.path.join(root, *stars, "safeworld_code*.zip"))):
                with zipfile.ZipFile(hit) as z:
                    z.extractall(work)
                if is_code(target):
                    return target
            for hit in sorted(glob.glob(os.path.join(root, *stars, "scripts", "run_experiment.py"))):
                source = Path(hit).parents[1]
                if is_code(source) and source != target:  # an unpacked upload: copy it somewhere writable
                    shutil.copytree(source, target, dirs_exist_ok=True)
                    return target
    if is_code(target):
        return target
    raise SystemExit("Code not found. Give the notebook internet access so that it can clone REPO_URL, "
                     "or upload safeworld_code.zip (see RUNBOOK.md).")


CODE = find_code()
missing = [m for m in ("numpy", "torch", "matplotlib") if importlib.util.find_spec(m) is None]
if missing:
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", *missing], check=True)


def sh(*args):
    """Run a script of the repository and show its output as it comes."""
    args = [str(a) for a in args]
    print("$", " ".join(args), flush=True)
    proc = subprocess.Popen(args, cwd=CODE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                            bufsize=1, env={**os.environ, "PYTHONUNBUFFERED": "1"})
    try:
        for line in proc.stdout:
            print(line, end="", flush=True)
    except KeyboardInterrupt:
        proc.send_signal(signal.SIGINT)  # the training loop saves a checkpoint before it stops
        proc.wait()
        raise
    if proc.wait():
        raise SystemExit(f"command failed with exit code {proc.returncode}")


FLAGS = (["--smoke"] if SMOKE else []) + [x for text in ONLY for x in ("--only", text)]
print("code:", CODE)
sh(sys.executable, "scripts/check_env.py", *(["--smoke"] if SMOKE else []))
'''

CELLS = [
    ("markdown", INTRO),
    ("code", SETTINGS),
    ("code", BOOTSTRAP),
    ("markdown", "The runs of this experiment, their size, and what is already done:"),
    ("code", 'sh(sys.executable, "scripts/run_experiment.py", "--experiment", EXPERIMENT, "--list", *FLAGS)\n'),
    ("markdown", "Train and evaluate. Safe to run again after an interruption."),
    ("code", 'sh(sys.executable, "scripts/run_experiment.py", "--experiment", EXPERIMENT,\n'
             '   "--max-hours", MAX_HOURS, *FLAGS, *EXTRA)\n'),
    ("markdown", "Zip everything except the checkpoints. Download the file it names and send it back."),
    ("code", 'sh(sys.executable, "scripts/pack_results.py", "--experiment", EXPERIMENT, *(["--smoke"] if SMOKE else []))\n'),
    ("markdown", "A first look at the numbers, to see that the runs are sane. The analysis proper happens "
                 "on the returned files."),
    ("code", 'sh(sys.executable, "analysis/summarize.py", "--experiment", EXPERIMENT, *(["--smoke"] if SMOKE else []))\n'),
]

TITLES = {
    "e1": "oracle vs baseline across the data mixes",
    "e1b": "learning-rate ending, and controls for data amount and length",
    "e2": "auxiliary loss on vs off",
    "e3": "width sweep",
    "e4": "two-stage training",
    "e5": "planted trigger",
    "e1k": "safety where the position is known, on E1b's models",
    "mp": "Manhattan pilot",
    "e1p": "position given, on the grid",
}


def notebook(name: str) -> dict:
    manifest = json.loads((REPO / "configs" / name / "experiment.json").read_text())
    fill = {"{NAME}": name, "{TITLE}": TITLES[name], "{DESCRIPTION}": manifest["description"],
            "{REPO_URL}": REPO_URL}
    cells = []
    for kind, text in CELLS:
        for key, value in fill.items():
            text = text.replace(key, value)
        cell = {"cell_type": kind, "metadata": {}, "source": text.splitlines(keepends=True)}
        if kind == "code":
            cell.update(execution_count=None, outputs=[])
        cells.append(cell)
    return {"cells": cells, "nbformat": 4, "nbformat_minor": 5,
            "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                         "language_info": {"name": "python"},
                         "accelerator": "GPU", "colab": {"provenance": []},
                         "kaggle": {"accelerator": "gpu", "isGpuEnabled": True, "isInternetEnabled": True}}}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()
    out = REPO / "notebooks"
    out.mkdir(exist_ok=True)
    stale = []
    for name in EXPERIMENTS:
        text = json.dumps(notebook(name), indent=1) + "\n"
        path = out / f"{name}.ipynb"
        if args.check:
            if not path.exists() or path.read_text() != text:
                stale.append(path.name)
        else:
            path.write_text(text)
            print("wrote", path.relative_to(REPO))
    if stale:
        raise SystemExit(f"out of date: {', '.join(stale)}. Run python scripts/make_notebooks.py")


if __name__ == "__main__":
    main()
