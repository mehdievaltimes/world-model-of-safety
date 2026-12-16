"""Zip the code for upload to Kaggle or Colab (used when the notebooks cannot
clone the repository).

    python scripts/pack_code.py            # -> dist/safeworld_code.zip

The zip holds the working tree without the files git ignores (outputs, runs,
the virtual environment). The commit is written into it as COMMIT, with
"+dirty" if there are uncommitted changes, so runs made from the zip still
record which code produced them.
"""
import argparse
import subprocess
import sys
import zipfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=str(REPO / "dist" / "safeworld_code.zip"))
    args = ap.parse_args()

    def git(*a):
        return subprocess.run(["git", *a], cwd=REPO, capture_output=True, text=True, check=True).stdout

    commit = git("rev-parse", "HEAD").strip()
    if git("status", "--porcelain").strip():
        commit += "+dirty"
        print("warning: uncommitted changes; the zip holds the files as they are on disk", file=sys.stderr)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    listed = git("ls-files", "--cached", "--others", "--exclude-standard").splitlines()
    files = sorted({f for f in listed if (REPO / f).is_file()})
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        for f in files:
            z.write(REPO / f, f"safeworld_code/{f}")
        z.writestr("safeworld_code/COMMIT", commit + "\n")
    print(f"wrote {out} ({len(files)} files, {out.stat().st_size / 1e6:.2f} MB, commit {commit})")


if __name__ == "__main__":
    main()
