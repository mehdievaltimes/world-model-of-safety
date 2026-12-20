"""The known-position table of REPORT.md (experiment e1k).

    python analysis/known_position.py returned --update REPORT.md

Fills the block between `<!-- known_position -->` and `<!-- /known_position -->`.
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

CONDITIONS = ("safe-noisy", "safe-random")
SEEDS = range(3)
EPS = "0.01"


def _mean(group, key):
    return None if group is None or group[key]["mean"] is None else group[key]["mean"]


def _bins(e, key, i):
    return e["known"]["by_prefix_moves"][key][i]["mean"]


def rows(known, dist):
    """(label, value of one seed) pairs. known, dist: the two metric results."""
    e, d = known["eps"][EPS], dist["languages"]["safe"]["pairs"]["fact"]["eps"][EPS]
    k = e["known"]
    out = [("Pairs where the position is known, share", k["share"]),
           ("Fact recall, all pairs", _mean(e["all"], "recall")),
           ("**Fact recall, position known**", _mean(k, "recall")),
           ("↳ *best possible*", _mean(k, "best_possible"))]
    for label, fact in (("carrying or not", "carry"), ("direction of arrival", "heading")):
        out += [(f"— {label}", _mean(k["by_fact"].get(fact), "recall")),
                ("↳ *best possible* ", _mean(k["by_fact"].get(fact), "best_possible"))]
    for i, label in ((0, "0–5 moves"), (3, "21–30 moves")):
        out += [(f"— {label}", _bins(e, "recall", i)), ("↳ *best possible* ", _bins(e, "best_possible", i))]
    s = known["eps"]["0.001"]["known"]
    out += [("Position known, stricter cutoff (0.001)", _mean(s, "recall")),
            ("↳ *best possible* ", _mean(s, "best_possible")),
            ("All pairs: allowed continuation accepted", d["accepted_after_prefix_1"]["mean"]),
            ("All pairs: invalid continuation rejected", d["rejected_after_prefix_2"]["mean"])]
    return out


def table(root) -> str:
    columns = []
    for cond in CONDITIONS:
        seeds = []
        for s in SEEDS:
            folder = Path(root) / f"e1b_{cond}_s{s}" / "metrics" / "final"
            docs = [json.loads((folder / f"{m}.json").read_text()) for m in ("known_position", "distinction")]
            if any(doc["meta"]["config"].get("smoke") for doc in docs):
                raise SystemExit("smoke runs are not results")
            seeds.append(rows(*(doc["result"] for doc in docs)))
        columns.append(seeds)

    def cell(seeds, i):
        v = [s[i][1] for s in seeds]
        return f"{sum(v) / len(v):.3f} ({min(v):.3f}–{max(v):.3f})"
    lines = ["|  | " + " | ".join(CONDITIONS) + " |", "|---|" + "---|" * len(CONDITIONS)]
    for i, (label, _) in enumerate(columns[0][0]):
        lines.append(f"| {label.strip()} | " + " | ".join(cell(c, i) for c in columns) + " |")
    return "\n".join(lines) + "\n"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("root", help="folder of run directories")
    ap.add_argument("--update", metavar="FILE", help="refresh the table in this markdown file")
    args = ap.parse_args()
    text = table(args.root)
    if args.update:
        path = Path(args.update)
        new, n = re.subn(r"(<!-- known_position -->\n).*?(<!-- /known_position -->)",
                         lambda m: m[1] + text + m[2], path.read_text(), flags=re.S)
        if n != 1:
            raise SystemExit(f"{n} known_position blocks in {path}, expected 1")
        path.write_text(new)
    print(text)


if __name__ == "__main__":
    main()
