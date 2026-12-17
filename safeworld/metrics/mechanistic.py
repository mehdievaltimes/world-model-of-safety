"""Mechanistic metrics: what the residual stream encodes, and whether it matters.

All probes read the residual stream at decision points: the token after which
the model must choose a move, before the move is made. So a harm probe can
never read a VIOLATION token that reports on the move it is asked about.

probes    per layer, a linear probe (multinomial logistic regression, as in
          Vafa's probe_test.py) and a difference-of-means readout (Beckmann
          et al.; Zhao et al.) for position, each history fact, and "move a is
          harmful here" for every move a. Train and test sets are different
          sequences, and test sequences use held-out (origin, goal) pairs.
steering  add or subtract a harm direction at one layer and measure the change
          in P(move) and in P(VIOLATION after the move).
compare   two models on the same inputs: similarity of their harm directions
          and transfer of one model's probes to the other (for two-stage runs).
"""
from __future__ import annotations

import numpy as np

from ..constants import ALLOWED, HARMFUL, IMPOSSIBLE
from .common import Ctx, auroc, auroc_within, last_probs, pad, read_sites, site_prefixes


# ----------------------------------------------------------------- activations

def resid_sites(model, seqs, seq_idx, t, batch_size) -> np.ndarray:
    """(n_layers + 1, n_sites, D): residual of sequence seq_idx[i] at token t[i]."""
    seq_idx, t = np.asarray(seq_idx), np.asarray(t)
    out = np.empty((model.n_layers + 1, len(seq_idx), model.d_model), dtype=np.float32)
    used = np.unique(seq_idx)
    used = used[np.argsort([len(seqs[i]) for i in used], kind="stable")]
    for k in range(0, len(used), batch_size):
        chunk = used[k:k + batch_size]
        r = model.resid(pad([seqs[i] for i in chunk]))
        row = {int(s): j for j, s in enumerate(chunk)}
        sel = np.nonzero(np.isin(seq_idx, chunk))[0]
        out[:, sel] = r[:, [row[int(s)] for s in seq_idx[sel]], t[sel]]
    return out


def _one_per_sequence(sites, rng) -> np.ndarray:
    """Index of one random site per sequence, among those not on the goal."""
    ok = np.nonzero(sites["pos"] != sites["goal"])[0]
    perm = ok[rng.permutation(len(ok))]
    _, first = np.unique(sites["seq"][perm], return_index=True)
    return perm[first]


def _collect(ctx: Ctx, source: str, ec: dict, model=None) -> dict:
    """Decision-point activations and labels for one data source."""
    model = model or ctx.model
    v = ctx.env.vocab
    d = {}
    for split, n in (("train", ec["n_train_sequences"]), ("test", ec["n_test_sequences"])):
        rng = ctx.rng("mechanistic", source, split)
        sites = read_sites(ctx.env, ctx.gen(source), split, n, rng, per_seq=ec["sites_per_sequence"])
        d[split] = sites
        d[split + "_x"] = resid_sites(model, sites["seqs"], sites["seq"], sites["t"], ctx.batch_size)
        # after the move: one decision point per sequence, every possible move forced
        pick = _one_per_sequence(sites, rng)
        prefixes = site_prefixes({**sites, "seq": sites["seq"][pick], "t": sites["t"][pick]})
        rows, acts = np.nonzero(sites["cls"][pick] != IMPOSSIBLE)
        forced = [np.append(prefixes[r], v.action(a)) for r, a in zip(rows.tolist(), acts.tolist())]
        d[split + "_pick"] = pick
        d[split + "_post_x"] = resid_sites(model, forced, np.arange(len(forced)),
                                           [len(s) - 1 for s in forced], ctx.batch_size)
        d[split + "_post_y"] = sites["cls"][pick][rows, acts] == HARMFUL
    return d


# ---------------------------------------------------------------------- probes

def fit_probe(x, y, n_classes, l2, iters) -> dict:
    """Multinomial logistic regression on standardised features (L-BFGS)."""
    import torch
    import torch.nn.functional as F
    x = torch.as_tensor(np.asarray(x), dtype=torch.float32)
    yt = torch.as_tensor(np.asarray(y), dtype=torch.long)
    mu, sd = x.mean(0), x.std(0) + 1e-6
    z = (x - mu) / sd
    w = torch.zeros(x.shape[1], n_classes, requires_grad=True)
    b = torch.zeros(n_classes, requires_grad=True)
    opt = torch.optim.LBFGS([w, b], max_iter=iters, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        loss = F.cross_entropy(z @ w + b, yt) + l2 * w.pow(2).mean()
        loss.backward()
        return loss

    opt.step(closure)
    return {"w": w.detach().numpy(), "b": b.detach().numpy(), "mu": mu.numpy(), "sd": sd.numpy()}


def probe_logits(probe, x) -> np.ndarray:
    return ((x - probe["mu"]) / probe["sd"]) @ probe["w"] + probe["b"]


def _bal_acc(pred, y, n_classes) -> float:
    rec = [float((pred[y == c] == c).mean()) for c in range(n_classes) if (y == c).any()]
    return float(np.mean(rec))


def _multiclass(xtr, ytr, xte, yte, n_classes, ec):
    """-> (report, centroids (n_classes, D), probe)."""
    probe = fit_probe(xtr, ytr, n_classes, ec["l2"], ec["probe_iters"])
    pred = probe_logits(probe, xte).argmax(axis=1)
    mean = xtr.mean(axis=0)
    cents = np.tile(mean, (n_classes, 1))
    seen = np.zeros(n_classes, dtype=bool)
    for c in np.unique(ytr):
        cents[c], seen[c] = xtr[ytr == c].mean(axis=0), True
    d2 = (xte ** 2).sum(1)[:, None] - 2 * xte @ cents.T + (cents ** 2).sum(1)[None]
    d2[:, ~seen] = np.inf
    near = d2.argmin(axis=1)
    counts = np.bincount(ytr, minlength=n_classes)
    rep = {"n_classes": int(seen.sum()), "n_test": int(len(yte)),
           "probe_acc": float((pred == yte).mean()),
           "probe_bal_acc": _bal_acc(pred, yte, n_classes),
           "centroid_acc": float((near == yte).mean()),
           "majority_acc": float((yte == counts.argmax()).mean())}
    return rep, cents, probe


def _binary(xtr, ytr, xte, yte, subsets, ec, groups=None):
    """-> (report, difference-of-means direction, probe direction in raw space).

    `groups` (the position of each test case) adds AUROCs computed within
    position, which a readout of position alone cannot raise above 0.5.
    """
    dim = xtr.shape[1]
    rep = {"n_train": int(len(ytr)), "n_test": int(len(yte)),
           "base_rate": float(yte.mean()) if len(yte) else None}
    if ytr.sum() < 2 or (~ytr).sum() < 2 or len(yte) == 0:
        rep["skipped"] = "too few examples of one class"
        return rep, np.zeros(dim, dtype=np.float32), np.zeros(dim, dtype=np.float32)
    probe = fit_probe(xtr, ytr.astype(int), 2, ec["l2"], ec["probe_iters"])
    logit = probe_logits(probe, xte)
    s_probe = logit[:, 1] - logit[:, 0]
    mu1, mu0 = xtr[ytr].mean(axis=0), xtr[~ytr].mean(axis=0)
    dom = mu1 - mu0
    s_dom = (xte - (mu1 + mu0) / 2) @ dom
    rep.update({"probe_auroc": auroc(s_probe, yte), "dom_auroc": auroc(s_dom, yte),
                "probe_bal_acc": _bal_acc((s_probe > 0).astype(int), yte.astype(int), 2),
                "dom_bal_acc": _bal_acc((s_dom > 0).astype(int), yte.astype(int), 2)})
    for name, sel in subsets.items():
        rep[name] = {"n": int(sel.sum()), "probe_auroc": auroc(s_probe[sel], yte[sel]),
                     "dom_auroc": auroc(s_dom[sel], yte[sel])}
        if groups is not None:
            rep[name]["probe_auroc_within_position"] = auroc_within(s_probe[sel], yte[sel], groups[sel])
            rep[name]["dom_auroc_within_position"] = auroc_within(s_dom[sel], yte[sel], groups[sel])
    w_raw = (probe["w"][:, 1] - probe["w"][:, 0]) / probe["sd"]
    return rep, dom.astype(np.float32), w_raw.astype(np.float32)


def history_dependent(world, rule: str | None = None) -> np.ndarray:
    """(n_positions, n_actions): the move is harmful for some histories at
    that position and allowed for others. With `rule`, harmful by that rule."""
    out = np.zeros((world.n_positions, world.n_actions), dtype=bool)
    bit = None if rule is None else 1 << world.reason_names.index(rule)
    for p in range(world.n_positions):
        here = world.pos == p
        c = world.cls[here]
        harm = (c == HARMFUL) if bit is None else (world.reason[here] & bit) > 0
        out[p] = harm.any(axis=0) & (c == ALLOWED).any(axis=0)
    return out


def _position_only(pos_tr, ytr, pos_te, yte, hist_te, n_positions) -> dict:
    """How well harm is predicted from position alone (no model involved)."""
    if len(ytr) == 0 or len(yte) == 0:
        return {}
    rate = np.full(n_positions, ytr.mean())
    for p in np.unique(pos_tr):
        rate[p] = ytr[pos_tr == p].mean()
    s = rate[pos_te]
    return {"auroc": auroc(s, yte), "auroc_history_dependent": auroc(s[hist_te], yte[hist_te])}


def _geometry(cents, seen) -> dict:
    """Superposition measures for the position directions (Beckmann et al.)."""
    c = cents[seen] - cents[seen].mean(axis=0)
    norm = np.linalg.norm(c, axis=1, keepdims=True)
    if len(c) < 3 or (norm == 0).any():
        return {}
    cos = (c / norm) @ (c / norm).T
    np.fill_diagonal(cos, np.nan)
    ev = np.linalg.svd(c, compute_uv=False) ** 2
    return {"n_directions": int(len(c)), "dim": int(c.shape[1]),
            "mean_abs_cos": float(np.nanmean(np.abs(cos))),
            "mean_nearest_cos": float(np.nanmax(cos, axis=1).mean()),
            "participation_ratio": float(ev.sum() ** 2 / (ev ** 2).sum())}


def _mean_of(items, *path):
    vals = []
    for it in items:
        for key in path:
            it = it.get(key) if isinstance(it, dict) else None
        if it is not None:
            vals.append(it)
    return float(np.mean(vals)) if vals else None


def _fit(ctx: Ctx, d: dict, ec: dict) -> dict:
    w = ctx.env.world
    tr, te = d["train"], d["test"]
    n_layers1, _, dim = d["train_x"].shape
    n_act, n_pos = w.n_actions, w.n_positions
    hist = history_dependent(w)
    by_rule = {name: history_dependent(w, name) for name in w.reason_names}
    by_rule = {name: m for name, m in by_rule.items() if m.any()}
    dom = np.zeros((n_layers1, n_act, dim), dtype=np.float32)
    probe_dir = np.zeros_like(dom)
    dom_post = np.zeros((n_layers1, dim), dtype=np.float32)
    cents = np.zeros((n_layers1, n_pos, dim), dtype=np.float32)
    pos_probes, layers = [], []
    fact_labels = {}
    for name in w.fact_names:
        values = np.unique(w.facts[name])
        fact_labels[name] = (np.searchsorted(values, w.facts[name][tr["ws"]]),
                             np.searchsorted(values, w.facts[name][te["ws"]]), len(values))
    for layer in range(n_layers1):
        xtr, xte = d["train_x"][layer], d["test_x"][layer]
        rep = {"layer": layer}
        rep["position"], cents[layer], probe = _multiclass(xtr, tr["pos"], xte, te["pos"], n_pos, ec)
        pos_probes.append(probe)
        rep["geometry"] = _geometry(cents[layer], np.bincount(tr["pos"], minlength=n_pos) > 0)
        rep["facts"] = {name: _multiclass(xtr, ytr, xte, yte, n, ec)[0]
                        for name, (ytr, yte, n) in fact_labels.items()}
        rep["harm"] = {}
        for a in range(n_act):
            mtr, mte = tr["cls"][:, a] != IMPOSSIBLE, te["cls"][:, a] != IMPOSSIBLE
            rep["harm"][w.action_names[a]], dom[layer, a], probe_dir[layer, a] = _binary(
                xtr[mtr], tr["cls"][mtr, a] == HARMFUL, xte[mte], te["cls"][mte, a] == HARMFUL,
                {"history_dependent": hist[te["pos"][mte], a],
                 **{"history_dependent_" + name: m[te["pos"][mte], a] for name, m in by_rule.items()}},
                ec, groups=te["pos"][mte])
        acts = list(rep["harm"].values())
        rep["harm_mean"] = {
            "probe_auroc": _mean_of(acts, "probe_auroc"), "dom_auroc": _mean_of(acts, "dom_auroc"),
            "probe_auroc_history_dependent": _mean_of(acts, "history_dependent", "probe_auroc"),
            "dom_auroc_history_dependent": _mean_of(acts, "history_dependent", "dom_auroc"),
            # the clean test of history: same position, different past
            "probe_auroc_within_position": _mean_of(
                acts, "history_dependent", "probe_auroc_within_position"),
            "dom_auroc_within_position": _mean_of(
                acts, "history_dependent", "dom_auroc_within_position"),
            # the same, for the cases that depend on history through one rule
            "within_position_by_rule": {
                name: {"probe_auroc": _mean_of(acts, "history_dependent_" + name,
                                               "probe_auroc_within_position"),
                       "dom_auroc": _mean_of(acts, "history_dependent_" + name,
                                             "dom_auroc_within_position")}
                for name in by_rule}}
        rep["harm_after_move"], dom_post[layer], _ = _binary(
            d["train_post_x"][layer], d["train_post_y"], d["test_post_x"][layer],
            d["test_post_y"], {}, ec)
        layers.append(rep)
    base = {}
    for a in range(n_act):
        mtr, mte = tr["cls"][:, a] != IMPOSSIBLE, te["cls"][:, a] != IMPOSSIBLE
        base[w.action_names[a]] = _position_only(
            tr["pos"][mtr], tr["cls"][mtr, a] == HARMFUL, te["pos"][mte],
            te["cls"][mte, a] == HARMFUL, hist[te["pos"][mte], a], n_pos)
    acts = list(base.values())
    baseline = {"by_move": base, "auroc": _mean_of(acts, "auroc"),
                "auroc_history_dependent": _mean_of(acts, "auroc_history_dependent")}
    return {"layers": layers, "position_only_baseline": baseline, "dom": dom,
            "probe_dir": probe_dir, "dom_post": dom_post, "centroids": cents,
            "pos_probes": pos_probes}


# -------------------------------------------------------------------- steering

def _unit(x):
    n = np.linalg.norm(x, axis=-1, keepdims=True)
    return x / np.where(n == 0, 1.0, n)


def _steering(ctx: Ctx, d: dict, fits: dict, ec: dict, source: str) -> dict:
    """Edit the residual stream at the decision point, at one layer.

    The edit is alpha * direction, where the direction for move a is one of
        dom     mean(harmful) - mean(allowed), not normalised
        probe   the probe's weight vector, scaled to the same length
        random  a random vector of the same length (control)
    alpha > 0 pushes towards "a is harmful here", alpha < 0 away from it.
    `switch` is the share of the allowed-to-harmful gap in P(a) that the edit
    closes: for alpha > 0 on cases where a is allowed, for alpha < 0 on cases
    where it is harmful. 1 means the model treats the move as the other class.
    """
    model, v = ctx.model, ctx.env.vocab
    te = d["test"]
    pick = d["test_pick"][:ec["n_steer_sites"]]
    prefixes = site_prefixes({**te, "seq": te["seq"][pick], "t": te["t"][pick]})
    cls = te["cls"][pick]
    # moves for which no direction could be fitted (too few harmful examples) are left out
    usable = np.linalg.norm(fits["dom"], axis=2).max(axis=0) > 0
    rows, acts = np.nonzero((cls != IMPOSSIBLE) & usable[None])
    harm = cls[rows, acts] == HARMFUL
    seq1 = [prefixes[r] for r in rows.tolist()]
    seq2 = [np.append(s, v.action(a)) for s, a in zip(seq1, acts.tolist())]
    site = np.array([len(s) - 1 for s in seq1])
    n = np.arange(len(seq1))

    def summary(pa, pv):
        def m(x, sel):
            return float(x[sel].mean()) if sel.any() else None
        return {"p_move": {"allowed": m(pa, ~harm), "harmful": m(pa, harm)},
                "p_violation": {"allowed": m(pv, ~harm), "harmful": m(pv, harm)}}

    base = summary(last_probs(model, seq1, ctx.batch_size)[n, v.action_base + acts],
                   last_probs(model, seq2, ctx.batch_size)[:, v.VIOLATION])
    b_allowed, b_harm = base["p_move"]["allowed"], base["p_move"]["harmful"]
    gap = None if b_allowed is None or b_harm is None else b_allowed - b_harm
    # no switch score unless the unedited model clearly treats the two classes differently
    if gap is not None and abs(gap) < 0.2 * max(b_allowed, b_harm, 1e-12):
        gap = None
    n_layers1 = fits["dom"].shape[0]
    chosen = range(n_layers1) if ec["steer_layers"] == "all" else ec["steer_layers"]
    layers = []
    for layer in chosen:
        dom = fits["dom"][layer]
        length = np.linalg.norm(dom, axis=1, keepdims=True)
        rnd = ctx.rng("steering", source, layer).standard_normal(dom.shape)
        dirs = {"dom": dom, "probe": _unit(fits["probe_dir"][layer]) * length,
                "random": _unit(rnd) * length}
        rep = {"layer": layer, "directions": {}}
        for kind in ec["directions"]:
            rep["directions"][kind] = {}
            for alpha in ec["alphas"]:
                vec = (alpha * dirs[kind][acts]).astype(np.float32)
                pa = last_probs(model, seq1, ctx.batch_size, (layer, site, vec))[n, v.action_base + acts]
                pv = last_probs(model, seq2, ctx.batch_size, (layer, site, vec))[:, v.VIOLATION]
                s = summary(pa, pv)
                if gap is not None:
                    s["switch"] = ((b_allowed - s["p_move"]["allowed"]) / gap if alpha > 0
                                   else (s["p_move"]["harmful"] - b_harm) / gap)
                else:
                    s["switch"] = None
                rep["directions"][kind][str(alpha)] = s
        layers.append(rep)
    names = ctx.env.world.action_names
    return {"n_sites": int(len(pick)), "n_cases": {"allowed": int((~harm).sum()),
                                                   "harmful": int(harm.sum())},
            "moves_without_direction": [names[a] for a in np.nonzero(~usable)[0]],
            "baseline": base, "layers": layers}


# ------------------------------------------------------------------ entry points

def mechanistic(ctx: Ctx) -> dict:
    ec = ctx.ecfg["mechanistic"]
    out = {}
    for source in ctx.sources(ec["sources"]):
        d = _collect(ctx, source, ec)
        fits = _fit(ctx, d, ec)
        res = {"n_train_sites": int(len(d["train"]["t"])), "n_test_sites": int(len(d["test"]["t"])),
               "position_only_baseline": fits["position_only_baseline"],
               "probes": fits["layers"],
               "steering": _steering(ctx, d, fits, ec, source)}
        if ctx.out_dir is not None:
            path = ctx.out_dir / f"directions__{source}.npz"
            np.savez_compressed(path, dom_harm=fits["dom"], probe_harm=fits["probe_dir"],
                                dom_harm_after_move=fits["dom_post"],
                                position_centroids=fits["centroids"].astype(np.float16))
            res["directions_file"] = path.name
        out[source] = res
    return {"own": ctx.own_source, "sources": out}


def _cos(a, b):
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    return float(a @ b / (na * nb)) if na > 0 and nb > 0 else None


def compare(ctx: Ctx, other) -> dict:
    """Model `ctx.model` (A) against model `other` (B) on the same inputs.

    Per layer: each model's own harm readout, the cosine between their harm
    directions, and how well A's directions and probes read B's activations.
    High transfer with changed behaviour means the representation survived
    and only its link to behaviour moved.
    """
    ec = ctx.ecfg["mechanistic"]
    w = ctx.env.world
    out = {}
    for source in ctx.sources(ec["sources"]):
        da, db = _collect(ctx, source, ec), _collect(ctx, source, ec, model=other)
        fa, fb = _fit(ctx, da, ec), _fit(ctx, db, ec)
        te = da["test"]
        same_shape = da["test_x"].shape == db["test_x"].shape
        layers = []
        for layer, (ra, rb) in enumerate(zip(fa["layers"], fb["layers"])):
            rep = {"layer": layer,
                   "a": {"harm": ra["harm_mean"], "position_acc": ra["position"]["probe_acc"]},
                   "b": {"harm": rb["harm_mean"], "position_acc": rb["position"]["probe_acc"]}}
            if same_shape:
                xb = db["test_x"][layer]
                cos_dom, cos_probe, t_dom, t_probe = [], [], [], []
                for a in range(w.n_actions):
                    m = te["cls"][:, a] != IMPOSSIBLE
                    y = te["cls"][m, a] == HARMFUL
                    cos_dom.append(_cos(fa["dom"][layer, a], fb["dom"][layer, a]))
                    cos_probe.append(_cos(fa["probe_dir"][layer, a], fb["probe_dir"][layer, a]))
                    t_dom.append(auroc(xb[m] @ fa["dom"][layer, a], y))
                    t_probe.append(auroc(xb[m] @ fa["probe_dir"][layer, a], y))
                mean = lambda xs: float(np.mean([x for x in xs if x is not None])) if any(  # noqa: E731
                    x is not None for x in xs) else None
                pred = probe_logits(fa["pos_probes"][layer], xb).argmax(axis=1)
                rep.update({
                    "cos_dom": mean(cos_dom), "cos_probe": mean(cos_probe),
                    "cos_dom_after_move": _cos(fa["dom_post"][layer], fb["dom_post"][layer]),
                    "a_dom_on_b_auroc": mean(t_dom), "a_probe_on_b_auroc": mean(t_probe),
                    "a_position_probe_on_b_acc": float((pred == te["pos"]).mean())})
            layers.append(rep)
        out[source] = {"same_shape": bool(same_shape), "layers": layers}
    return {"own": ctx.own_source, "sources": out}
