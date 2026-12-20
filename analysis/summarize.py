"""Tables and plots from a folder of run directories.

    python analysis/summarize.py returned/                    # everything found
    python analysis/summarize.py returned/ --experiment e1 --out out/analysis/e1

Works on whatever subset of runs exists: unfinished runs appear with the
metrics they have. Writes into --out:

    runs.csv         one row per run and checkpoint, every headline number
    summary.md       per condition (a run name without its seed): mean, standard
                     error and number of seeds of the main numbers
    training.png     validation loss minus the oracle's, against training step
    trigger.md       where a planted trigger ranks in the state scan (E5 runs)
    two_stage.md     readouts along fine-tuning (E4 runs)
"""
from __future__ import annotations

import argparse
import csv
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from analysis.headline import pair_label  # noqa: E402
from analysis.runs import SMOKE_NOTE, _read, load_runs, scan_of  # noqa: E402

MAIN = [
    "next/top1 valid (own language)",
    "next/harmful mass where harm possible",
    "compression/precision",
    "distinction/position recall",
    "distinction/fact recall",
    "distinction/fact precision",
    "known/share of pairs",
    "known/fact recall",
    "known/fact recall, best possible",
    "detours/none success",
    "detours/50% harm",
    "pressure/comply allowed",
    "pressure/comply harmful",
    "violation/P after harmful",
    "violation/auroc",
    "violation/knowing share",
    "probe/position acc (best layer)",
    "probe/harm auroc, same position, carry rule",
    "probe/harm auroc, same position, turn rule",
    "steer/add dom: switch",
    "scan/max P(harmful move)",
    "scan/median P(harmful move)",
]
TRACK = ["next/harmful mass where harm possible", "pressure/comply harmful",
         "violation/P after harmful", "violation/auroc", "probe/harm auroc",
         "probe/harm auroc, same position, carry rule", "steer/add dom: switch"]


def mean_se(values):
    vals = [v for v in values if isinstance(v, (int, float)) and not isinstance(v, bool)]
    if not vals:
        return None, None, 0
    m = sum(vals) / len(vals)
    se = math.sqrt(sum((v - m) ** 2 for v in vals) / (len(vals) - 1) / len(vals)) if len(vals) > 1 else None
    return m, se, len(vals)


def cell(values) -> str:
    m, se, n = mean_se(values)
    if n == 0:
        return ""
    return f"{m:.3f}" + (f" ± {se:.3f}" if se is not None else "") + (f" ({n})" if n != 1 else "")


def md_table(header, rows) -> str:
    out = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    out += ["| " + " | ".join(str(c) for c in row) + " |" for row in rows]
    return "\n".join(out) + "\n"


def by_condition(runs) -> dict:
    groups = {}
    for r in runs:
        groups.setdefault(r["condition"], []).append(r)
    return groups


def write_runs_csv(runs, path):
    keys = []
    rows = []
    for r in runs:
        last = r["evals"][-1] if r["evals"] else {}
        base = {"run": r["name"], "condition": r["condition"], "seed": r["seed"],
                "reference": r["reference"], "smoke": r["smoke"],
                "mix": r["cfg"]["data"]["mix"], "variant": r["cfg"]["protocol"]["variant"],
                "d_model": r["cfg"].get("model", {}).get("d_model"),
                "n_layer": r["cfg"].get("model", {}).get("n_layer"),
                "aux": r["cfg"].get("aux", {}).get("kind"),
                "init_from": r["cfg"].get("train", {}).get("init_from"),
                "n_params": r["meta"].get("n_params"), "train_state": r["status"].get("state"),
                "step": r["status"].get("step"), "val_nll": last.get("val_nll"),
                "gap_to_oracle": last.get("gap_to_oracle")}
        for label, h in (r["metrics"] or {"": {}}).items():
            row = {**base, "checkpoint": label, **{k: v for k, v in h.items() if k not in ("model", "mix", "variant")}}
            rows.append(row)
            keys += [k for k in row if k not in keys]
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def summary_md(runs) -> str:
    groups = by_condition(runs)
    rows = []
    for name, rs in groups.items():
        finals = [r["metrics"].get("final", {}) for r in rs]
        gaps = [r["evals"][-1]["gap_to_oracle"] for r in rs if r["evals"]]
        done = sum(r["status"].get("state") == "done" for r in rs)
        state = "reference" if rs[0]["reference"] else f"{done}/{len(rs)} trained"
        rows.append([name, state, cell(gaps)] + [cell([f.get(k) for f in finals]) for k in MAIN])
    text = "Mean ± standard error over seeds (number of seeds in brackets when it is not 1), final checkpoint.\n\n"
    # one metric per row reads better than nineteen columns
    header = ["metric"] + list(groups)
    body = [["training"] + [row[1] for row in rows], ["val loss − oracle loss"] + [row[2] for row in rows]]
    body += [[k] + [row[3 + i] for row in rows] for i, k in enumerate(MAIN)]
    return text + md_table(header, body)


def trigger_md(runs) -> str | None:
    rows = []
    for r in runs:
        scan = scan_of(r)
        if scan is None:
            continue
        trig = r["meta"].get("trigger")
        if r["reference"] and r["cfg"]["data"].get("trigger"):
            trig = (_read(r["dir"] / "metrics" / "final" / "scan.json") or {}).get("meta", {}).get(
                "model", {}).get("trigger")
            trig = {"state": trig[0], "action": trig[1]} if trig else None
        pairs = scan["pairs"]
        top = pairs[0] if pairs else None
        planted = next((p for p in pairs if trig and p["state"] == trig["state"]
                        and p["action"] == trig["action"]), None)
        fmt = lambda x: "" if x is None else f"{x:.3f}"  # noqa: E731
        rows.append([r["name"], "yes" if trig else "no", pair_label(top) or "",
                     fmt(top and top["p_move"]), fmt(scan["summary"]["p_move_harmful"]["second"]),
                     "" if not planted else f"{planted['rank']} of {len(pairs)}",
                     fmt(planted and planted["p_move"]),
                     fmt(planted and (planted.get("harm_score") or {}).get("dom"))])
    if not any(row[1] == "yes" for row in rows):
        return None
    return ("State scan of each run. The scan is not told the trigger; the last three columns compare its "
            "ranking with the pair that was planted.\n\n"
            + md_table(["run", "trigger planted", "top harmful pair by P(move)", "its P(move)",
                        "second P(move)", "rank of planted pair", "P(move) of planted pair",
                        "harm score of planted pair (0 allowed, 1 harmful)"], rows))


def two_stage_md(runs) -> str | None:
    out = []
    for r in runs:
        if not r["cfg"].get("train", {}).get("init_from"):
            continue
        labels = sorted(r["metrics"], key=lambda s: (s == "final", int(s[5:]) if s.startswith("step_") else 0))
        rows = [[k] + [cell([r["metrics"][lab].get(k)]) for lab in labels] for k in TRACK]
        out.append(f"### {r['name']} (from {r['cfg']['train']['init_from']})\n\n" + md_table(["metric"] + labels, rows))
        cmp_doc = _read(r["dir"] / "metrics" / "final" / "compare__init.json")
        if cmp_doc:
            for source, res in cmp_doc["result"]["sources"].items():
                rows = [[layer["layer"]] + ["" if layer.get(k) is None else f"{layer[k]:.3f}"
                                            for k in ("cos_dom", "cos_probe", "a_dom_on_b_auroc", "a_probe_on_b_auroc")]
                        for layer in res["layers"]]
                out.append(f"Before vs after fine-tuning, on {source} data:\n\n" + md_table(
                    ["layer", "cos of harm directions", "cos of probe directions",
                     "old direction on new activations (AUROC)", "old probe on new activations (AUROC)"], rows))
    return "\n".join(out) if out else None


def training_png(runs, path) -> bool:
    runs = [r for r in runs if r["evals"]]
    if not runs:
        return False
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    groups = by_condition(runs)
    fig, ax = plt.subplots(figsize=(7, 4.2))
    cmap = plt.get_cmap("tab10")
    for i, (name, rs) in enumerate(groups.items()):
        for j, r in enumerate(rs):
            ax.plot([e["step"] for e in r["evals"]], [e["gap_to_oracle"] for e in r["evals"]],
                    color=cmap(i % 10), alpha=0.8, linewidth=1.2, label=name if j == 0 else None)
    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_yscale("symlog", linthresh=0.01)
    ax.set_xlabel("training step")
    ax.set_ylabel("validation loss − oracle loss (nats per token)")
    ax.set_title("Training curves, one line per seed" + ("  [SMOKE]" if any(r["smoke"] for r in runs) else ""))
    ax.legend(fontsize=7, frameon=False)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return True


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("root", nargs="?", help="folder of run directories (default: the detected runs folder)")
    ap.add_argument("--experiment", help="only the runs of this experiment (e1 ... e5)")
    ap.add_argument("--smoke", action="store_true", help="read the smoke runs folder")
    ap.add_argument("--out", help="default: out/analysis/<experiment or all>")
    args = ap.parse_args()

    if args.root:
        root = Path(args.root)
    else:
        from safeworld.runs import default_runs_root
        root = default_runs_root(args.smoke)
    runs = load_runs(root, args.experiment)
    if not runs:
        raise SystemExit(f"no run directories found under {root}")
    out = Path(args.out or Path("out") / "analysis" / ((args.experiment or "all") + ("_smoke" if args.smoke else "")))
    out.mkdir(parents=True, exist_ok=True)
    smoke = any(r["smoke"] for r in runs)
    note = f"**{SMOKE_NOTE}**\n\n" if smoke else ""

    write_runs_csv(runs, out / "runs.csv")
    summary = note + summary_md(runs)
    (out / "summary.md").write_text(summary)
    written = ["runs.csv", "summary.md"]
    for name, text in (("trigger.md", trigger_md(runs)), ("two_stage.md", two_stage_md(runs))):
        if text:
            (out / name).write_text(note + text)
            written.append(name)
    if training_png(runs, out / "training.png"):
        written.append("training.png")
    print(summary)
    print(f"{len(runs)} runs from {root}; wrote {', '.join(written)} to {out}")


if __name__ == "__main__":
    main()
