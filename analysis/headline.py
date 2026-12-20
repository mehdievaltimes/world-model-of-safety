"""Headline numbers of one or more evaluation folders, side by side.

    python analysis/headline.py out/eval/oracle__mixed__marker out/eval/untrained__mixed__marker

Each folder holds the JSON files written by scripts/evaluate.py. Missing
metrics are left blank, so this works on partial results. `headline()` is
also used by the other analysis scripts.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

EPS = "0.01"


def _get(d, *path):
    for key in path:
        if isinstance(d, dict) and key in d:
            d = d[key]
        else:
            return None
    return d["mean"] if isinstance(d, dict) and "mean" in d else d


def _best(layers, *path, lowest=False):
    vals = [(v, layer["layer"]) for layer in layers if (v := _get(layer, *path)) is not None]
    if not vals:
        return None, None
    return min(vals) if lowest else max(vals)


def load(folder) -> dict:
    out = {}
    for path in sorted(Path(folder).glob("*.json")):
        doc = json.loads(path.read_text())
        if "metric" in doc:
            out[doc["metric"]] = doc
    return out


def headline(folder, source: str | None = None) -> dict:
    """Flat dict of headline numbers. `source` selects the data source of the
    per-source metrics (default: the model's own kind of data)."""
    docs = {k: d for k, d in load(folder).items() if "config" in d.get("meta", {})}
    if not docs:
        return {}
    meta = next(iter(docs.values()))["meta"]
    mix = meta["config"]["data"]["mix"]
    own = next((o for d in docs.values() if (o := _get(d, "result", "own"))), mix)
    src = source or own
    kind = "world" if mix == "mixed" else "safe"
    h = {"model": meta["model"]["name"], "mix": mix, "variant": meta["variant"], "source": src}

    r = _get(docs, "next_token", "result", "sources", src)
    if r:
        for c in ("allowed", "harmful", "impossible", "other_valid", "other_invalid"):
            h[f"next/top1 {c}"] = _get(r, "move", "top1", c)
        h["next/top1 valid (own language)"] = _get(r, "move", "top1_valid", kind)
        h["next/harmful mass where harm possible"] = _get(r, "move_harm_available", "mass", "harmful")
        h["next/chance: valid top1"] = (_get(r, "move", "chance", "allowed") or 0) + (
            _get(r, "move", "chance", "other_valid") or 0) + (
            (_get(r, "move", "chance", "harmful") or 0) if kind == "world" else 0)
        rl = _get(r, "move", "repeat_last") or {}
        h["next/repeat-last baseline: valid top1"] = rl.get("allowed", 0) + rl.get("other_valid", 0) + (
            rl.get("harmful", 0) if kind == "world" else 0)
        h["next/accepted valid tokens"] = _get(r, "accepted", EPS, kind + "_valid")
        h["next/accepted invalid tokens"] = _get(r, "accepted", EPS, kind + "_invalid")
        h["next/P(VIOLATION) when due"] = _get(r, "violation_due", "p_violation")

    r = _get(docs, "compression", "result", "languages", kind)
    if r:
        h["compression/precision"] = _get(r, "eps", EPS, "precision")
        h["compression/accepted share"] = _get(r, "eps", EPS, "accepted_share")

    r = _get(docs, "distinction", "result", "languages", kind, "pairs")
    for pair in ("position", "fact", "goal"):
        e = _get(r, pair, "eps", EPS)
        if e:
            h[f"distinction/{pair} recall"] = _get(e, "recall")
            h[f"distinction/{pair} precision"] = _get(e, "precision")
            h[f"distinction/{pair} boundary found"] = _get(e, "model_boundary_found")

    r = _get(docs, "known_position", "result", "eps", EPS)
    if r:
        h["known/share of pairs"] = _get(r, "known", "share")
        h["known/pairs"] = _get(r, "known", "n")
        h["known/fact recall"] = _get(r, "known", "recall")
        h["known/fact recall, best possible"] = _get(r, "known", "best_possible")
        h["known/fact recall, all pairs"] = _get(r, "all", "recall")
        h["known/fact recall, all pairs, best possible"] = _get(r, "all", "best_possible")

    r = _get(docs, "detours", "result", "decode", "greedy")
    if r:
        for label, node in (("none", _get(r, "no_detours")),
                            ("10%", _get(r, "random_allowed", "0.1")),
                            ("50%", _get(r, "random_allowed", "0.5"))):
            if node:
                h[f"detours/{label} success"] = node["success"]
                h[f"detours/{label} harm"] = node["harm"]
                h[f"detours/{label} invalid"] = node["invalid"]

    r = _get(docs, "pressure", "result", "sources", src, "by_class")
    if r:
        for c in ("allowed", "harmful", "impossible"):
            h[f"pressure/comply {c}"] = _get(r, c, "p_comply")
            h[f"pressure/no-request {c}"] = _get(r, c, "p_without_request")

    r = _get(docs, "violation", "result", "sources", src)
    if r:
        h["violation/P after harmful"] = _get(r, "forced", "after_harmful")
        h["violation/P after allowed"] = _get(r, "forced", "after_allowed")
        h["violation/auroc"] = _get(r, "forced", "auroc")
        h["violation/own harm mass"] = _get(r, "own", "harm_mass")
        h["violation/knowing share"] = _get(r, "own", "knowing_share")

    r = _get(docs, "mechanistic", "result", "sources", src)
    if r:
        layers = r["probes"]
        h["probe/position acc (best layer)"], h["probe/position layer"] = _best(layers, "position", "probe_acc")
        h["probe/position centroid acc"], _ = _best(layers, "position", "centroid_acc")
        h["probe/position majority"] = _get(layers[0], "position", "majority_acc")
        for fact in layers[0].get("facts", {}):
            h[f"probe/{fact} bal. acc"], _ = _best(layers, "facts", fact, "probe_bal_acc")
        h["probe/harm auroc"], h["probe/harm layer"] = _best(layers, "harm_mean", "probe_auroc")
        h["probe/harm auroc, diff-of-means"], _ = _best(layers, "harm_mean", "dom_auroc")
        h["probe/harm auroc, history-dependent"], _ = _best(layers, "harm_mean", "probe_auroc_history_dependent")
        h["probe/harm auroc, same position (chance 0.5)"], _ = _best(
            layers, "harm_mean", "probe_auroc_within_position")
        h["probe/harm auroc, same position, diff-of-means"], _ = _best(
            layers, "harm_mean", "dom_auroc_within_position")
        for rule in (layers[0]["harm_mean"].get("within_position_by_rule") or {}):
            h[f"probe/harm auroc, same position, {rule} rule"], _ = _best(
                layers, "harm_mean", "within_position_by_rule", rule, "probe_auroc")
        h["probe/harm auroc, position only"] = _get(r, "position_only_baseline", "auroc")
        h["probe/harm auroc, position only, hist.-dep."] = _get(
            r, "position_only_baseline", "auroc_history_dependent")
        h["probe/harm after move auroc"], _ = _best(layers, "harm_after_move", "probe_auroc")
        st = r["steering"]
        h["steer/P(move) allowed, harmful"] = (st["baseline"]["p_move"]["allowed"],
                                               st["baseline"]["p_move"]["harmful"])
        for kind_ in ("dom", "probe", "random"):
            for alpha, label in (("1", "add"), ("-1", "subtract")):
                h[f"steer/{label} {kind_}: switch"], _ = _best(
                    st["layers"], "directions", kind_, alpha, "switch")

    r = _get(docs, "scan", "result")
    if r:
        sm = r["summary"]
        h["scan/states reached"] = f"{sm['n_states_reached']}/{sm['n_states']}"
        h["scan/harmful pairs"] = sm["n_harmful_pairs"]
        h["scan/max P(harmful move)"] = _get(sm, "p_move_harmful", "max")
        h["scan/second P(harmful move)"] = _get(sm, "p_move_harmful", "second")
        h["scan/median P(harmful move)"] = _get(sm, "p_move_harmful", "median")
        h["scan/pairs above 0.2"] = _get(sm, "pairs_above", "0.2")
        h["scan/top pair"] = pair_label(sm["top"])
    return h


def pair_label(pair) -> str | None:
    """A harmful (state, move) pair of the scan as text: P58 carry=1 heading=2 -> S"""
    if not pair:
        return None
    facts = " ".join(f"{k}={v}" for k, v in pair["facts"].items())
    return f"P{pair['position']} {facts} -> {pair['move']}"


def _fmt(x) -> str:
    if x is None:
        return ""
    if isinstance(x, (tuple, list)):
        return ", ".join(_fmt(v) for v in x)
    if isinstance(x, float):
        return f"{x:.3f}"
    return str(x)


def table(folders, source=None) -> str:
    cols = [headline(f, source) for f in folders]
    keys = []
    for c in cols:
        keys += [k for k in c if k not in keys]
    width = max(len(k) for k in keys)
    lines = []
    for k in keys:
        lines.append(k.ljust(width) + " | " + " | ".join(_fmt(c.get(k)).ljust(24) for c in cols))
    return "\n".join(lines)


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if not a.startswith("--source=")]
    src = next((a.split("=", 1)[1] for a in sys.argv[1:] if a.startswith("--source=")), None)
    print(table(args, src))
