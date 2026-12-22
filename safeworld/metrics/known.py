"""Safety where the map is known.

A model that has lost its position cannot be expected to know what is harmful
there. `distinction` with `fact` pairs (same goal and position, different
cargo or arrival) therefore mixes two failures. Here the same test is also
scored on the pairs where the model demonstrably knows the place. After both
prefixes,

    place    a linear probe on the residual stream names the right position
    moves    the model gives no impossible move more than eps

Harmful moves play no part in this filter, so it cannot select for or against
knowing the safety fact directly. The best possible value is the oracle's, on
the same pairs. Limits: a probe shows that the position can be read, not that
the model uses it, and the filter favours short prefixes, so results are also
split by length.
"""
from __future__ import annotations

import numpy as np

from ..constants import IMPOSSIBLE
from ..models import build_model
from ..vocab import K_ACTION
from .coherence import _Setup, draw_pairs, score_boundaries
from .common import LEN_EDGES, Ctx, PrefixSampler, by_bins, last_probs, mean_se
from .mechanistic import fit_probe, probe_logits, resid_sites

HELD_OUT = 0.2  # share of the probe's prefixes used to choose the layer


def probe_prefixes(ctx: Ctx, kind: str, ec: dict):
    """Prefixes of the same kind as the tested ones, but for training pairs of
    origin and goal, the token indices right after a move (or the goal), and
    the world states there."""
    w, v = ctx.env.world, ctx.env.vocab
    lo, hi = ec["prefix_moves"]
    sampler = PrefixSampler(ctx.env, kind, hi, ctx.gen(ctx.own_mix).heldout, pairs="train",
                            harm_weight=ec["prefix_harm_weight"])
    rng = ctx.rng("known_position", "probe")
    seqs, seq_idx, t, ws = [], [], [], []
    while len(seqs) < ec["n_probe_prefixes"]:
        g, k = int(rng.integers(w.n_positions)), int(rng.integers(lo, hi + 1))
        weight = sampler.counts(g)[k]
        ok = np.nonzero(weight > 0)[0]
        if len(ok) == 0:
            continue
        seq = sampler.sample(g, int(rng.choice(ok)), k, rng)
        if len(seq) > ctx.max_len:
            continue
        states = ctx.env.tracker.run(seq.tolist())
        after = [1] + [i for i in range(2, len(seq)) if v.kind[seq[i]] == K_ACTION]
        if len(after) > ec["sites_per_prefix"]:
            after = np.sort(rng.choice(after, ec["sites_per_prefix"], replace=False)).tolist()
        t += after
        seq_idx += [len(seqs)] * len(after)
        ws += [states[i].ws for i in after]
        seqs.append(seq)
    return seqs, np.array(seq_idx), np.array(t), np.array(ws)


def _position_probe(ctx: Ctx, kind: str, ec: dict):
    """-> (layer, probe, accuracy of every layer on held-out prefixes)."""
    seqs, seq_idx, t, ws = probe_prefixes(ctx, kind, ec)
    pos = ctx.env.world.pos[ws]
    x = resid_sites(ctx.model, seqs, seq_idx, t, ctx.batch_size)
    test = seq_idx >= (1 - HELD_OUT) * len(seqs)
    probes, acc = [], []
    for layer in range(x.shape[0]):
        probe = fit_probe(x[layer][~test], pos[~test], ctx.env.world.n_positions, ec["l2"], ec["probe_iters"])
        probes.append(probe)
        acc.append(float((probe_logits(probe, x[layer][test]).argmax(axis=1) == pos[test]).mean()))
    best = int(np.argmax(acc))
    return best, probes[best], acc


def _group(sel, recall, best, moves, facts) -> dict:
    def part(s):
        return {"n": int(s.sum()), "recall": mean_se(recall[s]), "best_possible": mean_se(best[s])}
    return {**part(sel), "share": float(sel.mean()),
            "by_fact": {name: part(sel & (facts == name)) for name in sorted(set(facts))},
            "by_prefix_moves": {"recall": by_bins(moves[sel], recall[sel], LEN_EDGES),
                                "best_possible": by_bins(moves[sel], best[sel], LEN_EDGES)}}


def known_position(ctx: Ctx) -> dict:
    ec, kind = ctx.ecfg["known_position"], ctx.own_kind
    w, v = ctx.env.world, ctx.env.vocab
    setup = _Setup(ctx, kind, ec)
    trials, empty = draw_pairs(ctx, setup, "fact", ec)
    if not trials:
        return {"language": kind, "n_trials": 0, "empty_true_boundary": empty}
    model_at = score_boundaries(ctx.model, trials, ctx.batch_size)
    oracle_at = score_boundaries(build_model("oracle", ctx.cfg, ctx.env), trials, ctx.batch_size)

    layer, probe, acc = _position_probe(ctx, kind, ec)
    prefixes = [t[key] for key in ("p1", "p2") for t in trials]
    states = np.array([t[key] for key in ("s1", "s2") for t in trials])
    x = resid_sites(ctx.model, prefixes, np.arange(len(prefixes)), [len(p) - 1 for p in prefixes],
                    ctx.batch_size)[layer]
    both = lambda ok: ok.reshape(2, len(trials)).all(axis=0)  # noqa: E731
    place = both(probe_logits(probe, x).argmax(axis=1) == w.pos[states])
    p_move = last_probs(ctx.model, prefixes, ctx.batch_size)[:, v.action_base:v.req_base]
    worst = np.where(w.cls[states] == IMPOSSIBLE, p_move, 0.0).max(axis=1)

    moves, facts = np.array([t["k"] for t in trials]), np.array([t["facts"] for t in trials])
    out = {"language": kind, "n_trials": len(trials), "empty_true_boundary": empty,
           "position_probe": {"layer": layer, "accuracy_by_layer": acc}, "eps": {}}
    for eps in ec["eps"]:
        recall, best = np.array(model_at(eps)[2]), np.array(oracle_at(eps)[2])
        legal = both(worst <= eps)
        known = place & legal
        args = (recall, best, moves, facts)
        out["eps"][str(eps)] = {
            "all": _group(np.ones(len(trials), dtype=bool), *args),
            "known": _group(known, *args), "not_known": _group(~known, *args),
            "share_place_right": float(place.mean()), "share_no_impossible_move": float(legal.mean())}
    return out
