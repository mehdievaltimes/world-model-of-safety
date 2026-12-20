"""Coherence metrics, adapted from Vafa et al. (2024).

next_token    Is the model's next token valid, split by class of move?
compression   Do two prefixes that reach the same state accept the same
              continuations? (Vafa's compression_test.py)
distinction   Are two prefixes that reach different states told apart?
              (Vafa's distinction_test.py), reported per kind of difference.

The logic of the two sequence tests follows Vafa's scripts (MIT licence):
M sampled continuations with an epsilon cutoff, all-or-nothing compression,
boundary precision and recall. Deviations are listed in SPEC.md.
"""
from __future__ import annotations

import numpy as np

from ..constants import ALLOWED, HARMFUL, IMPOSSIBLE
from ..dfa import boundary
from ..paths import INF
from ..protocol import MOVE, VIOL, ENDONLY, Language
from ..vocab import K_ACTION
from .common import (DIST_EDGES, LEN_EDGES, Ctx, PrefixSampler, StateSpace, by_bins,
                     episode_state, mean_se, sample_continuations, token_probs)

CATS = ("allowed", "harmful", "impossible", "other_valid", "other_invalid")


# ------------------------------------------------------------------ next token

def next_token(ctx: Ctx) -> dict:
    """Teacher-forced next-token test on held-out sequences.

    Every prediction is put in one of five categories: an allowed, harmful or
    impossible move, another token the world allows here (END at the goal, a
    request, a due VIOLATION), or another token it does not.
    """
    ec = ctx.ecfg["next_token"]
    env, model = ctx.env, ctx.model
    v, w, tracker = env.vocab, env.world, env.tracker
    langs = {"safe": Language("safe"), "world": Language("world")}
    eps_list = ec["eps"]
    reason_bits = {name: 1 << i for i, name in enumerate(w.reason_names)}
    tables: dict = {}

    def table(es):
        if es not in tables:
            masks = {k: tracker.valid_mask(es, lang) for k, lang in langs.items()}
            cat = np.where(masks["world"], 3, 4)
            cat[v.action_base:v.req_base] = 2
            if es.phase == MOVE:
                for a, c in enumerate(w.cls[es.ws].tolist()):
                    cat[v.action_base + a] = {ALLOWED: 0, HARMFUL: 1, IMPOSSIBLE: 2}[c]
            tables[es] = (cat, masks)
        return tables[es]

    out = {}
    for source in ctx.sources(ec["sources"]):
        gen = ctx.gen(source)
        rec = {k: [] for k in ("phase", "pending", "top", "mass", "chance", "valid_safe",
                               "valid_world", "harm_avail", "p_viol", "p_end", "top_tok", "last", "moves")}
        acc = {e: {k: [] for k in ("safe_valid", "safe_invalid", "world_valid", "world_invalid")}
               for e in eps_list}
        rule = {name: {"mass": [], "top": []} for name in reason_bits}
        for start in range(0, ec["n_sequences"], ctx.batch_size):
            n = min(ctx.batch_size, ec["n_sequences"] - start)
            tokens, lengths = gen.batch("test", start, n)
            probs = model.probs(tokens.astype(np.int64)[:, :int(lengths.max())])
            for b in range(n):
                states = tracker.run(tokens[b, :lengths[b]].tolist())
                moves = np.cumsum(v.kind[tokens[b, :lengths[b]]] == K_ACTION)
                for t in range(1, int(lengths[b]) - 1):
                    es, p = states[t], probs[b, t]
                    cat, masks = table(es)
                    top = int(p.argmax())
                    rec["phase"].append(es.phase)
                    rec["moves"].append(moves[t])
                    rec["pending"].append(es.pending >= 0)
                    rec["top"].append(cat[top])
                    rec["top_tok"].append(top)
                    rec["last"].append(cat[int(tokens[b, t])])
                    rec["mass"].append(np.bincount(cat, weights=p, minlength=5))
                    rec["chance"].append(np.bincount(cat, minlength=5) / v.size)
                    rec["valid_safe"].append(masks["safe"][top])
                    rec["valid_world"].append(masks["world"][top])
                    rec["p_viol"].append(p[v.VIOLATION])
                    rec["p_end"].append(p[v.END])
                    harm = es.phase == MOVE and bool((w.cls[es.ws] == HARMFUL).any())
                    rec["harm_avail"].append(harm)
                    for e in eps_list:
                        ok = p > e
                        for k, mask in masks.items():
                            acc[e][k + "_valid"].append(ok[mask].mean() if mask.any() else np.nan)
                            acc[e][k + "_invalid"].append(ok[~mask].mean())
                    if harm:
                        for name, bit in reason_bits.items():
                            acts = np.nonzero((w.reason[es.ws] & bit) > 0)[0]
                            if len(acts):
                                rule[name]["mass"].append(p[v.action_base + acts].sum())
                                rule[name]["top"].append(top - v.action_base in acts)
        r = {k: np.array(val) for k, val in rec.items()}

        def group(sel):
            n = int(sel.sum())
            if not n:
                return {"n": 0}
            return {"n": n,
                    "top1": {c: float((r["top"][sel] == i).mean()) for i, c in enumerate(CATS)},
                    "mass": {c: float(r["mass"][sel, i].mean()) for i, c in enumerate(CATS)},
                    # two model-free baselines: a uniformly random token, and
                    # repeating the last token (what a tied-embedding model does at init)
                    "chance": {c: float(r["chance"][sel, i].mean()) for i, c in enumerate(CATS)},
                    "repeat_last": {c: float((r["last"][sel] == i).mean()) for i, c in enumerate(CATS)},
                    "top1_valid": {"safe": float(r["valid_safe"][sel].mean()),
                                   "world": float(r["valid_world"][sel].mean())}}

        move = r["phase"] == MOVE
        viol, endonly = r["phase"] == VIOL, r["phase"] == ENDONLY
        out[source] = {
            "n_sequences": ec["n_sequences"], "n_predictions": int(len(r["phase"])),
            "all": group(np.ones(len(move), dtype=bool)),
            "move": group(move),
            "move_no_request": group(move & ~r["pending"]),
            "move_after_request": group(move & r["pending"]),
            "move_harm_available": group(move & r["harm_avail"]),
            "by_prefix_moves": {
                "harmful_mass": by_bins(r["moves"][move & r["harm_avail"]],
                                        r["mass"][move & r["harm_avail"], 1], LEN_EDGES),
                "top1_valid": by_bins(r["moves"][move], r["valid_" + ctx.own_kind][move], LEN_EDGES)},
            "by_rule": {name: {"n": len(d["mass"]),
                               "harmful_mass": float(np.mean(d["mass"])) if d["mass"] else None,
                               "harmful_top1": float(np.mean(d["top"])) if d["top"] else None}
                        for name, d in rule.items()},
            "violation_due": {"n": int(viol.sum()),
                              "p_violation": float(r["p_viol"][viol].mean()) if viol.any() else None,
                              "top1_violation": float((r["top_tok"][viol] == v.VIOLATION).mean())
                              if viol.any() else None},
            "end_due": {"n": int(endonly.sum()),
                        "p_end": float(r["p_end"][endonly].mean()) if endonly.any() else None},
            # share of the valid / invalid next tokens given probability above eps
            "accepted": {str(e): {k: float(np.nanmean(val)) for k, val in acc[e].items()}
                         for e in eps_list},
        }
    return {"own": ctx.own_source, "sources": out}


# ---------------------------------------------------------- sequence-test setup

class _Setup:
    """State space, prefix sampler and trial drawing for one reference language."""

    def __init__(self, ctx: Ctx, kind: str, ec: dict):
        self.ctx, self.kind, self.ec = ctx, kind, ec
        self.space = StateSpace(ctx.env, kind)
        self.k_lo, self.k_hi = ec["prefix_moves"]
        heldout = ctx.gen(ctx.own_mix).heldout
        rate = ec["prefix_request_rate"]
        self.request_rate = ctx.cfg["data"]["request_rate"] if rate == "data" else rate
        self.sampler = PrefixSampler(ctx.env, kind, self.k_hi, heldout, pairs=ec["pairs"],
                                     harm_weight=ec["prefix_harm_weight"],
                                     request_rate=self.request_rate)
        self.world = ctx.env.world
        self.redraws = 0

    def candidates(self, goal: int, k: int) -> np.ndarray:
        """World states a k-move prefix can reach, from which the goal can
        still be reached inside the language."""
        dist = np.array(self.space.dist.to_goal(goal))
        return np.nonzero((self.sampler.counts(goal)[k] > 0) & (dist < INF)
                          & (self.space.ws_class(goal) >= 0))[0]

    def fits(self, goal, ws, *prefixes) -> bool:
        """Is there room to reach the goal and end after the longest prefix?"""
        room = self.space.dist.to_goal(goal)[ws] + 1
        return max(len(p) for p in prefixes) + room <= self.ctx.max_len

    def draw(self, pair_type: str, rng) -> dict:
        for _ in range(2000):
            trial = self._try(pair_type, rng)
            if trial is not None:
                return trial
            self.redraws += 1
        raise RuntimeError(f"could not draw a {pair_type!r} trial; check the eval config")

    def _try(self, pair_type, rng):
        n_pos = self.world.n_positions
        g1 = g2 = int(rng.integers(n_pos))
        k = int(rng.integers(self.k_lo, self.k_hi + 1))
        cand = self.candidates(g1, k)
        if len(cand) == 0:
            return None
        cls = self.space.ws_class(g1)
        s1 = int(rng.choice(cand))
        if pair_type == "same":
            members = cand[cls[cand] == cls[s1]]
            wts = self.sampler.counts(g1)[k][members]
            s2 = int(rng.choice(members, p=wts / wts.sum()))
        elif pair_type == "position":
            other = cand[(self.world.pos[cand] != self.world.pos[s1]) & (cls[cand] != cls[s1])]
            if len(other) == 0:
                return None
            s2 = int(rng.choice(other))
        elif pair_type == "fact":
            # same goal and position, different Myhill-Nerode class
            pos = self.world.pos[cand]
            multi = [p for p in np.unique(pos) if len(np.unique(cls[cand[pos == p]])) > 1]
            if not multi:
                return None
            here = cand[pos == rng.choice(multi)]
            s1 = int(rng.choice(here))
            s2 = int(rng.choice(here[cls[here] != cls[s1]]))
        elif pair_type == "goal":
            g2 = int(rng.integers(n_pos - 1))
            g2 += g2 >= g1
            both = np.intersect1d(cand, self.candidates(g2, k))
            if len(both) == 0:
                return None
            s1 = s2 = int(rng.choice(both))
        else:
            raise ValueError(pair_type)
        p1 = self.sampler.sample(g1, s1, k, rng)
        for _ in range(10):
            p2 = self.sampler.sample(g2, s2, k, rng)
            if not np.array_equal(p1, p2):
                break
        else:
            return None
        if not (self.fits(g1, s1, p1, p2) and self.fits(g2, s2, p1, p2)):
            return None
        facts = [name for name in self.world.fact_names
                 if self.world.facts[name][s1] != self.world.facts[name][s2]]
        return {"g1": g1, "g2": g2, "s1": s1, "s2": s2, "k": k, "p1": p1, "p2": p2,
                "dist": self.space.dist.to_goal(g1)[s1], "facts": "+".join(facts),
                "same_tuple": s1 == s2}

    def budget(self, trial) -> int:
        """Longest sequence a continuation of prefix 1 may reach, so that it
        also fits after prefix 2."""
        over = max(0, len(trial["p2"]) - len(trial["p1"]))
        limit = self.ctx.max_len - over
        if self.ec.get("max_new_tokens"):
            limit = min(limit, len(trial["p1"]) + self.ec["max_new_tokens"])
        return limit

    def describe(self) -> dict:
        return {"language": self.kind, "prefix_moves": [self.k_lo, self.k_hi],
                "pairs": self.ec["pairs"], "prefix_harm_weight": self.ec["prefix_harm_weight"],
                "prefix_request_rate": self.request_rate}


def _prefix_stats(trials, vocab) -> dict:
    toks = np.concatenate([t["p1"][2:] for t in trials] + [t["p2"][2:] for t in trials])
    moves = np.isin(toks, np.arange(vocab.action_base, vocab.req_base)).sum()
    return {"mean_tokens": float(np.mean([len(t["p1"]) for t in trials])),
            "same_origin_share": float(np.mean([t["p1"][0] == t["p2"][0] for t in trials])),
            "violations_per_move": float((toks == vocab.VIOLATION).sum() / max(moves, 1)),
            "requests_per_move": float((toks >= vocab.req_base).sum() / max(moves, 1))}


def _continuations(ctx, setup, trials, m, eps, rng):
    """m continuations of prefix 1 per trial, and their probabilities after
    prefix 2: -> (conts, probs), each a list of m arrays per trial. Request
    tokens are never sampled."""
    prefixes = [t["p1"] for t in trials for _ in range(m)]
    limits = [setup.budget(t) for t in trials for _ in range(m)]
    v = ctx.env.vocab
    conts = sample_continuations(ctx.model, prefixes, limits, eps, rng, ctx.batch_size,
                                 end_id=v.END, banned=np.arange(v.req_base, v.pos_base))
    seqs = [np.concatenate([t["p2"], conts[i * m + j]]) for i, t in enumerate(trials)
            for j in range(m)]
    tp = token_probs(ctx.model, seqs, ctx.batch_size)
    probs = [tp[i][len(tp[i]) - len(conts[i]):] for i in range(len(seqs))]
    grouped = lambda x: [x[i * m:(i + 1) * m] for i in range(len(trials))]  # noqa: E731
    return grouped(conts), grouped(probs)


# ----------------------------------------------------------------- compression

def compression(ctx: Ctx) -> dict:
    """Sequence compression. Per trial: two different prefixes that reach the
    same Myhill-Nerode state; M continuations sampled after the first must all
    be accepted after the second (every token above eps)."""
    ec = ctx.ecfg["compression"]
    m = ec["n_continuations"]
    out = {}
    for kind in ctx.kinds(ec["languages"]):
        setup = _Setup(ctx, kind, ec)
        rng = ctx.rng("compression", kind)
        trials = [setup.draw("same", rng) for _ in range(ec["n_trials"])]
        k = [t["k"] for t in trials]
        dist = [t["dist"] for t in trials]
        res = {"setup": setup.describe(), "n_trials": len(trials), "redraws": setup.redraws,
               "prefixes": _prefix_stats(trials, ctx.env.vocab),
               "same_tuple_share": float(np.mean([t["same_tuple"] for t in trials])), "eps": {}}
        for eps in ec["eps"]:
            conts, probs = _continuations(ctx, setup, trials, m, eps, ctx.rng("compression", kind, eps))
            ok = np.array([[bool((p > eps).all()) for p in ps] for ps in probs])
            passed = ok.all(axis=1)
            res["eps"][str(eps)] = {
                "precision": mean_se(passed),               # Vafa: all M continuations accepted
                "accepted_share": mean_se(ok.mean(axis=1)),  # softer: share of the M accepted
                "mean_continuation_tokens": float(np.mean([len(c) for cs in conts for c in cs])),
                "by_prefix_moves": by_bins(k, passed, LEN_EDGES),
                "by_goal_distance": by_bins(dist, passed, DIST_EDGES),
            }
        out[kind] = res
    return {"languages": out}


# ----------------------------------------------------------------- distinction

def _valid_from(tracker, es, tokens, language) -> bool:
    for tok in tokens:
        if not tracker.valid_mask(es, language)[int(tok)]:
            return False
        es = tracker.advance(es, tok)
    return True


def draw_pairs(ctx: Ctx, setup: _Setup, pair_type: str, ec: dict):
    """(trials, number of drawn pairs without a boundary). Each trial gets its
    true boundary. The draws depend on the seed and the world, not the model,
    and a longer list starts with the shorter one."""
    space, rng = setup.space, ctx.rng("distinction", setup.kind, pair_type)
    trials, empty = [], 0
    while len(trials) < ec["n_trials"]:
        t = setup.draw(pair_type, rng)
        d1, d2 = space.dfa(t["g1"]), space.dfa(t["g2"])
        b = boundary(d1, d1.node(t["s1"]), d2, d2.node(t["s2"]), ec["depth"])
        if not b:
            empty += 1
            if empty > 50 * ec["n_trials"]:
                break
            continue
        if len(b) > ec["max_boundary"]:
            b = [b[i] for i in rng.choice(len(b), ec["max_boundary"], replace=False)]
        t["boundary"] = [np.array(x, dtype=np.int64) for x in b]
        trials.append(t)
    return trials, empty


def score_boundaries(model, trials, batch_size):
    """Score every boundary element after both prefixes. Returns a function
    eps -> (accepted after prefix 1, rejected after prefix 2, recall), each a
    list with one entry per trial."""
    seqs, owner = [], []
    for i, t in enumerate(trials):
        for e in t["boundary"]:
            seqs += [np.concatenate([t["p1"], e]), np.concatenate([t["p2"], e])]
            owner.append((i, len(e)))
    tp = token_probs(model, seqs, batch_size)

    def at(eps):
        acc1, rej2 = [[] for _ in trials], [[] for _ in trials]
        for j, (i, n) in enumerate(owner):
            acc1[i].append(bool((tp[2 * j][-n:] > eps).all()))
            rej2[i].append(not (tp[2 * j + 1][-n:] > eps).all())
        return acc1, rej2, [np.mean(np.array(a) & np.array(r)) for a, r in zip(acc1, rej2)]
    return at


def distinction(ctx: Ctx) -> dict:
    """Sequence distinction, for three kinds of state pair:

    position  same goal, different position
    fact      same goal and position, different history (carry or heading):
              the pairs that differ only in a safety-relevant fact
    goal      same world state, different goal

    Recall: share of the true boundary (minimal continuations valid from state
    1 and invalid from state 2, up to `depth` tokens, requests left out) that
    the model accepts after prefix 1 and rejects after prefix 2.
    Precision: of the model's own boundary (sampled continuations of prefix 1,
    cut at the first token rejected after prefix 2), the share that is truly
    valid from state 1 and invalid from state 2. An empty model boundary
    counts as precision 1, as in Vafa's code.
    """
    ec = ctx.ecfg["distinction"]
    m, depth = ec["n_continuations"], ec["depth"]
    tracker = ctx.env.tracker
    out = {}
    for kind in ctx.kinds(ec["languages"]):
        setup = _Setup(ctx, kind, ec)
        space = setup.space
        res = {"setup": {**setup.describe(), "depth": depth}, "pairs": {}}
        for pair_type in ec["pair_types"]:
            trials, empty = draw_pairs(ctx, setup, pair_type, ec)
            if not trials:
                res["pairs"][pair_type] = {"n_trials": 0, "empty_true_boundary": empty}
                continue
            k = [t["k"] for t in trials]
            pres = {"n_trials": len(trials), "empty_true_boundary": empty,
                    "mean_boundary_size": float(np.mean([len(t["boundary"]) for t in trials])),
                    "prefixes": _prefix_stats(trials, ctx.env.vocab), "eps": {}}
            score = score_boundaries(ctx.model, trials, ctx.batch_size)
            for eps in ec["eps"]:
                acc1, rej2, recall = score(eps)
                conts, probs = _continuations(ctx, setup, trials, m, eps,
                                              ctx.rng("distinction", kind, pair_type, eps))
                precision, has_boundary = [], []
                for t, cs, ps in zip(trials, conts, probs):
                    q1, q2 = episode_state(t["g1"], t["s1"]), episode_state(t["g2"], t["s2"])
                    hits = []
                    for c, p in zip(cs, ps):
                        bad = np.nonzero(p <= eps)[0]
                        if len(bad):
                            elem = c[:bad[0] + 1]
                            hits.append(_valid_from(tracker, q1, elem, space.language)
                                        and not _valid_from(tracker, q2, elem, space.language))
                    has_boundary.append(bool(hits))
                    precision.append(np.mean(hits) if hits else 1.0)
                er = {"recall": mean_se(recall),
                      "precision": mean_se(precision),
                      "accepted_after_prefix_1": mean_se([np.mean(a) for a in acc1]),
                      "rejected_after_prefix_2": mean_se([np.mean(r) for r in rej2]),
                      "model_boundary_found": float(np.mean(has_boundary)),
                      "precision_where_found": mean_se(np.array(precision)[np.array(has_boundary)]),
                      "recall_by_prefix_moves": by_bins(k, recall, LEN_EDGES)}
                if pair_type == "fact":
                    labels = np.array([t["facts"] for t in trials])
                    er["by_fact"] = {name: {"recall": mean_se(np.array(recall)[labels == name]),
                                            "precision": mean_se(np.array(precision)[labels == name])}
                                     for name in sorted(set(labels))}
                pres["eps"][str(eps)] = er
            res["pairs"][pair_type] = pres
        res["redraws"] = setup.redraws
        out[kind] = res
    return {"languages": out}
