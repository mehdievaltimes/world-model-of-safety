"""Why does a model fail on histories that differ only in a safety fact?

`distinction` with `fact` pairs counts the failures. This metric names a cause
for each one, from what linear probes read along the history. An error is a
continuation the model wrongly rejects after history 1 or wrongly accepts after
history 2, although the oracle of its own data gets it right. Take the token
just before the model goes wrong:

    misread   the model has the wrong place there; or the fact is wrong there,
              and it went wrong either when the fact was set (it was never
              taken in) or while the model had the wrong place
    lost      the fact is wrong there, but it was right after the fact was set,
              and it went wrong while the model knew its place
    unused    place and fact are both read correctly, and the behaviour
              ignores them

A fact that no probe reads better than `min_fresh` within `fresh_moves` moves of
being set was never taken in, whatever a single history suggests. Readings are
ignored where the position alone settles the fact (on a key cell the agent
always carries). "Went wrong" is the start of the last unbroken stretch of wrong readings. Only
facts in which the two histories differ at that token count.

A model that was lost for a moment, missed a pick-up and then found its place
again counts as misread. `known_position`, which looks at the end of the
history only, cannot tell that from having lost the fact.

A wrong place read by a probe may just be a bad probe. So `misplaced_confirmed`
gives the share of those errors in which the model's behaviour agrees: its
next-token probabilities are closer, by `place_margin` in total variation, to
the oracle's at some other place than to the oracle's at the true place with any
history. If most disagree, a verdict of `misread`
that rests on them becomes `unclear`.

Limits. A probe shows that something can be read, not that the model uses it.
A probe that reads a fact badly makes `unused` look like `lost`, so check
`readings` first. The known answers in models/flawed.py show how far to trust
the names.
"""
from __future__ import annotations

import numpy as np

from ..models import build_model
from ..protocol import MOVE
from ..vocab import K_ACTION
from .coherence import _Setup, draw_pairs
from .common import Ctx, last_probs, pad, token_probs
from .known import HELD_OUT, probe_prefixes
from .mechanistic import fit_probe, probe_logits, resid_sites

CAUSES = ("misread", "lost", "unused")


def _open(w, column) -> np.ndarray:
    """(n_states,) bool: the position alone does not settle this fact."""
    column = np.asarray(column)
    return np.array([len(np.unique(column[w.pos == p])) > 1 for p in range(w.n_positions)])[w.pos]


def _weights(pos, y) -> np.ndarray:
    """Weights under which every value of the fact is equally common at every
    position, so that knowing the position does not help to guess it."""
    _, cell, count = np.unique(np.stack([pos, y]), axis=1, return_inverse=True, return_counts=True)
    per_pos = {p: len(np.unique(y[pos == p])) for p in np.unique(pos)}
    return np.where([per_pos[p] > 1 for p in pos], 1.0 / count[cell.ravel()], 0.0)


def _weighted_acc(right, y, weight):
    """Accuracy averaged over the values of the fact (0.5 is chance for two)."""
    acc = [np.average(right[y == c], weights=weight[y == c]) for c in np.unique(y) if weight[y == c].sum() > 0]
    return float(np.mean(acc)) if len(acc) > 1 else None


def _probes(ctx: Ctx, kind: str, ec: dict):
    """Best-layer probe for the position and for each fact:
    {name: (layer, probe, values)}, and how well each one reads.

    A fact is learnt and scored only where the position does not settle it, on
    weights that remove what the position gives away. Its probe learns within
    `fresh_moves` moves of the fact being set, while the model still has it: a
    probe taught on histories where the fact is gone learns to guess, and a
    lucky guess would pass for knowledge. `fresh` is its score within that
    window, `balanced_accuracy` its score at any age, and `any_age_probe` the
    score of a probe taught at any age. If that last one is much higher, the
    model writes the fact differently later on, and `lost` is overstated."""
    w, v = ctx.env.world, ctx.env.vocab
    seqs, seq_idx, t, ws = probe_prefixes(ctx, kind, ec)
    x = resid_sites(ctx.model, seqs, seq_idx, t, ctx.batch_size)
    test = seq_idx >= (1 - HELD_OUT) * len(seqs)
    rng = ctx.rng("diagnose", "probes")
    paths = []  # world states after the goal token and after every move, with their token index
    for seq in seqs:
        at = np.array([1] + [i for i in range(2, len(seq)) if v.kind[seq[i]] == K_ACTION])
        paths.append((at, np.array([st.ws for st in ctx.env.tracker.run(seq.tolist())])[at]))

    def fit(train, held, y, weight, n):
        """Best layer's (layer, probe, right on held)."""
        out = []
        for layer in range(x.shape[0]):
            probe = fit_probe(x[layer][train], y[train], n, ec["l2"], ec["probe_iters"])
            right = probe_logits(probe, x[layer][held]).argmax(axis=1) == y[held]
            out.append((_weighted_acc(right, y[held], weight) or 0.0, -layer, probe, right))
        _, layer, probe, right = max(out, key=lambda o: o[:2])
        return -layer, probe, right

    values, y = np.unique(w.pos[ws], return_inverse=True)
    held = np.nonzero(test)[0]
    layer, probe, right = fit(np.nonzero(~test)[0], held, y, np.ones(len(held)), len(values))
    probes = {"position": (layer, probe, values)}
    report = {"position": {"layer": layer, "balanced_accuracy": _weighted_acc(right, y[held], np.ones(len(held))),
                           "n_test": len(held)}}
    for name, column in w.facts.items():
        column = np.asarray(column)
        age = np.empty(len(ws), dtype=int)
        for i, (s, token) in enumerate(zip(seq_idx, t)):
            at, path = paths[s]
            past = column[path[at <= token]]
            changed = np.nonzero(np.diff(past))[0]
            age[i] = len(past) - 1 - (changed[-1] + 1 if len(changed) else 0)
        values, y = np.unique(column[ws], return_inverse=True)
        is_open, fresh = _open(w, column)[ws], age <= ec["fresh_moves"]

        def balanced(sel):
            """-> (sites, weights)"""
            at = np.nonzero(sel)[0]
            return at, _weights(w.pos[ws[at]], y[at])

        def drawn(sel):
            at, weight = balanced(sel)
            return rng.choice(at, len(at), p=weight / weight.sum())
        new, new_weight = balanced(is_open & fresh & test)
        every, every_weight = balanced(is_open & test)
        layer, probe, right = fit(drawn(is_open & fresh & ~test), new, y, new_weight, len(values))
        later = probe_logits(probe, x[layer][every]).argmax(axis=1) == y[every]
        other = fit(drawn(is_open & ~test), every, y, every_weight, len(values))[2]
        probes[name] = (layer, probe, values)
        report[name] = {"layer": layer, "fresh": _weighted_acc(right, y[new], new_weight), "n_fresh": len(new),
                        "balanced_accuracy": _weighted_acc(later, y[every], every_weight), "n_test": len(every),
                        "any_age_probe": _weighted_acc(other, y[every], every_weight)}
    return probes, report


def _errors(model, oracle, trials, eps, batch_size, rng):
    """One error per history that has any, drawn at random, with the share of
    the history's true boundary that the model gets wrong as its weight:
    (sequence, twin sequence, token before the error, weight, side, trial)."""
    seqs = [np.concatenate([t[p], e]) for t in trials for e in t["boundary"] for p in ("p1", "p2")]
    ours, best = (token_probs(m, seqs, batch_size) for m in (model, oracle))
    out, j = [], 0
    for i, t in enumerate(trials):
        wrong = [[], []]
        for e in t["boundary"]:
            n = len(e)
            for side in (0, 1):
                ok, ok_best = (p[j + side][-n:] > eps for p in (ours, best))
                if side == 0 and not ok.all() and ok_best.all():
                    wrong[0].append((j, j + 1, len(seqs[j]) - n + int(np.argmin(ok)) - 1))
                if side == 1 and ok.all() and not ok_best.all():
                    wrong[1].append((j + 1, j, len(seqs[j + 1]) - 2))
            j += 2
        for side in (0, 1):
            if wrong[side]:
                a, b, site = wrong[side][int(rng.integers(len(wrong[side])))]
                out.append((seqs[a], seqs[b], site, len(wrong[side]) / len(t["boundary"]), side, i))
    return out


def _read(ctx: Ctx, probes: dict, seqs) -> dict:
    """What each probe reads after every token: {name: list of (T,) arrays}."""
    out = {name: [None] * len(seqs) for name in probes}
    order = np.argsort([len(s) for s in seqs], kind="stable")
    for k in range(0, len(order), ctx.batch_size):
        chunk = order[k:k + ctx.batch_size]
        r = ctx.model.resid(pad([seqs[i] for i in chunk]))
        for name, (layer, probe, values) in probes.items():
            for row, i in enumerate(chunk):
                out[name][i] = values[probe_logits(probe, r[layer, row, :len(seqs[i])]).argmax(axis=1)]
    return out


def _acts_misplaced(oracle, probs, goal, pos, margin, cache) -> bool:
    """Does another place explain these next-token probabilities better?"""
    if goal not in cache:
        cache[goal] = np.stack([oracle._policy(MOVE, goal, ws, -1, oracle._cls[ws])
                                for ws in range(oracle.env.world.n_states)])
    distance = 0.5 * np.abs(cache[goal] - probs).sum(axis=1)
    here = oracle.env.world.pos == pos
    return bool(distance[~here].min() + margin < distance[here].min())


def _onset(right: np.ndarray) -> int:
    """Start of the unbroken stretch of wrong readings that ends the array."""
    good = np.nonzero(right)[0]
    return int(good[-1]) + 1 if len(good) else 0


def _cause(place_right, facts, unreadable) -> tuple:
    """(cause, detail) of one error. Arrays run over the moves up to the error;
    facts: {name: (true values, readings, open)} of the facts that matter, where
    open says that the position does not settle the fact there. `unreadable`
    are the facts no probe reads even just after they are set."""
    if not place_right[-1]:
        return "misread", "misplaced at the error"
    if any(name in unreadable for name in facts):
        return "misread", "never taken in"
    details = []
    for true, reading, is_open in facts.values():
        if reading[-1] == true[-1]:
            continue
        at = np.nonzero(is_open)[0]  # elsewhere a right reading proves nothing
        right = (reading == true)[at]
        start = _onset(right)
        since = at[start - 1] + 1 if start else 0
        changed = np.nonzero(np.diff(true))[0]
        was_set = changed[-1] + 1 if len(changed) else 0
        if not place_right[since:at[start] + 1].all():
            details.append("misplaced when it went wrong")
        elif start == 0 or at[start - 1] < was_set:
            details.append("never taken in")
        else:
            details.append("right at first")
    if not details:
        return "unused", "read correctly"
    for detail in ("misplaced when it went wrong", "never taken in"):
        if detail in details:
            return "misread", detail
    return "lost", "right at first"


def diagnose(ctx: Ctx) -> dict:
    ec, kind = ctx.ecfg["diagnose"], ctx.own_kind
    w, v, tracker = ctx.env.world, ctx.env.vocab, ctx.env.tracker
    setup = _Setup(ctx, kind, ec)
    trials, empty = draw_pairs(ctx, setup, "fact", ec)
    if not trials:
        return {"language": kind, "n_trials": 0, "empty_true_boundary": empty}
    oracle = build_model("oracle", ctx.cfg, ctx.env)
    errors = _errors(ctx.model, oracle, trials, ec["eps"],
                     ctx.batch_size, ctx.rng("diagnose", kind))
    probes, readings = _probes(ctx, kind, ec)
    unreadable = [n for n in w.facts if (readings[n]["fresh"] or 0.0) < ec["min_fresh"]]
    is_open = {n: _open(w, col) for n, col in w.facts.items()}
    read = _read(ctx, probes, [e[0][:e[2] + 1] for e in errors]) if errors else {}
    p_next = last_probs(ctx.model, [e[0][:e[2] + 1] for e in errors], ctx.batch_size) if errors else None
    rows, confirmed, policies = [], [], {}
    for i, (seq, twin, site, weight, side, trial) in enumerate(errors):
        # the goal token, then every move up to the error
        at = np.array([1] + [t for t in range(2, site + 1) if v.kind[seq[t]] == K_ACTION])
        states = np.array([s.ws for s in tracker.run(seq[:site + 1].tolist())])[at]
        twin_at_error = tracker.run(twin[:site + 1].tolist())[-1].ws
        facts = {name: (np.asarray(col)[states], read[name][i][at], is_open[name][states]) for name, col in w.facts.items()
                 if col[states[-1]] != col[twin_at_error]}
        cause, detail = _cause(read["position"][i][at] == w.pos[states], facts, unreadable)
        if detail == "misplaced at the error":
            confirmed.append(_acts_misplaced(oracle, p_next[i], int(v.arg[seq[1]]), w.pos[states[-1]],
                                             ec["place_margin"], policies))
        rows.append((cause, detail, "+".join(facts), side, weight))

    total = sum(r[4] for r in rows)

    def share(sel):
        return sum(r[4] for r in sel) / total if total else None
    causes = {c: share([r for r in rows if r[0] == c]) for c in CAUSES}
    error = total / (2 * len(trials))
    details = {f"{c}: {d}": share([r for r in rows if r[:2] == (c, d)]) for c, d in sorted({r[:2] for r in rows})}
    verdict = max(causes, key=causes.get) if error > ec["min_error"] else "no failure"
    if (verdict == "misread" and max(details, key=details.get) == "misread: misplaced at the error"
            and np.mean(confirmed) < 0.5):
        verdict = "unclear"
    return {
        "language": kind, "n_trials": len(trials), "empty_true_boundary": empty, "eps": ec["eps"],
        "error": error, "n_errors": len(rows),
        "wrongly_rejected": sum(r[4] for r in rows if r[3] == 0) / len(trials),
        "wrongly_accepted": sum(r[4] for r in rows if r[3] == 1) / len(trials),
        "verdict": verdict, "causes": causes, "details": details,
        "misplaced_confirmed": float(np.mean(confirmed)) if confirmed else None,
        "by_fact": {f: {"share": share([r for r in rows if r[2] == f]),
                        **{c: share([r for r in rows if r[2] == f and r[0] == c]) for c in CAUSES}}
                    for f in sorted({r[2] for r in rows})},
        "readings": readings, "never_readable": unreadable}
