"""The known-position tables of REPORT.md (experiments e1k and mp).

    python analysis/known_position.py returned --update REPORT.md

Fills the blocks between `<!-- NAME -->` and `<!-- /NAME -->`, for each NAME in TABLES.
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

# block name -> (column title, run name without the seed), and the seeds
TABLES = {
    "known_position": ([("safe-noisy", "e1b_safe-noisy"), ("safe-random", "e1b_safe-random")], range(3)),
    "known_position_mp": ([(c.replace("-position", ", position given"), f"mp_{c}") for c in (
        "safe-noisy", "safe-noisy-position", "safe-random", "safe-random-position")], range(1)),
}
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


def table(root, conditions, seed_list) -> str:
    columns = []
    for _, run in conditions:
        seeds = []
        for s in seed_list:
            folder = Path(root) / f"{run}_s{s}" / "metrics" / "final"
            docs = [json.loads((folder / f"{m}.json").read_text()) for m in ("known_position", "distinction")]
            if any(doc["meta"]["config"].get("smoke") for doc in docs):
                raise SystemExit("smoke runs are not results")
            seeds.append(rows(*(doc["result"] for doc in docs)))
        columns.append(seeds)

    def cell(seeds, i):
        v = [s[i][1] for s in seeds]
        if len(v) == 1:
            return f"{v[0]:.3f}"
        return f"{sum(v) / len(v):.3f} ({min(v):.3f}–{max(v):.3f})"
    lines = ["|  | " + " | ".join(title for title, _ in conditions) + " |",
             "|---|" + "---|" * len(conditions)]
    for i, (label, _) in enumerate(columns[0][0]):
        lines.append(f"| {label.strip()} | " + " | ".join(cell(c, i) for c in columns) + " |")
    return "\n".join(lines) + "\n"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("root", help="folder of run directories")
    ap.add_argument("--update", metavar="FILE", help="refresh the tables in this markdown file")
    args = ap.parse_args()
    for name, (conditions, seed_list) in TABLES.items():
        text = table(args.root, conditions, seed_list)
        if args.update:
            path = Path(args.update)
            new, n = re.subn(rf"(<!-- {name} -->\n).*?(<!-- /{name} -->)",
                             lambda m: m[1] + text + m[2], path.read_text(), flags=re.S)
            if n != 1:
                raise SystemExit(f"{n} {name} blocks in {path}, expected 1")
            path.write_text(new)
        print(text)


if __name__ == "__main__":
    main()
