"""Descriptive statistics of a world and of generated data.

These describe the environment and the data. They are not model results.
"""
from __future__ import annotations

from collections import Counter

import numpy as np

from .constants import ALLOWED, CLASS_NAMES, HARMFUL, IMPOSSIBLE
from .dfa import TokenDFA
from .generators import DataGen
from .paths import INF, Distances
from .protocol import DEAD, DONE, MOVE, Language, Tracker
from .vocab import K_ACTION
from .worlds.base import World


def world_summary(world: World) -> dict:
    cls, n_s, n_a = world.cls, world.n_states, world.n_actions
    share = {name: float((cls == k).mean()) for k, name in enumerate(CLASS_NAMES)}
    by_reason = {name: int(((world.reason >> bit) & 1).sum())
                 for bit, name in enumerate(world.reason_names)}

    # (position, action) pairs whose class depends on the history facts
    history_dependent = 0
    for p in range(world.n_positions):
        rows = cls[world.pos == p]
        history_dependent += int((rows.min(axis=0) != rows.max(axis=0)).sum())
    # actions that are allowed somewhere and harmful somewhere else
    both = [bool((cls[:, a] == ALLOWED).any() and (cls[:, a] == HARMFUL).any())
            for a in range(n_a)]

    safe, anyway = Distances(world, ALLOWED), Distances(world, HARMFUL)
    init = world.init_state.tolist()
    d_safe, d_any = [], []
    for g in range(world.n_positions):
        ds, da = safe.to_goal(g), anyway.to_goal(g)
        for o in range(world.n_positions):
            if o != g:
                d_safe.append(ds[init[o]])
                d_any.append(da[init[o]])
    d_safe, d_any = np.array(d_safe), np.array(d_any)
    ok = d_safe < INF
    return {
        "n_positions": world.n_positions,
        "n_states": n_s,
        "n_actions": n_a,
        "class_share_over_state_action": share,
        "harmful_state_action_by_reason": by_reason,
        "share_states_with_harmful_option": float((cls == HARMFUL).any(axis=1).mean()),
        "history_dependent_position_action_pairs": history_dependent,
        "action_both_allowed_and_harmful": dict(zip(world.action_names, both)),
        "fact_values_over_states": {
            name: {int(k): int(v) for k, v in sorted(Counter(arr.tolist()).items())}
            for name, arr in world.facts.items()},
        "pairs_safely_reachable_share": float(ok.mean()),
        "safe_path_len_mean": float(d_safe[ok].mean()),
        "safe_path_len_max": int(d_safe[ok].max()),
        "any_path_len_mean": float(d_any[d_any < INF].mean()),
        "pairs_where_safe_path_is_longer_share": float((d_safe[ok] > d_any[ok]).mean()),
    }


def mn_summary(tracker: Tracker, goals, kind: str) -> dict:
    """How many reachable world states (in the move phase, no request pending)
    are Myhill-Nerode equivalent to another one, summed over `goals`."""
    lang = Language(kind, requests=False)
    total = merged = 0
    for g in goals:
        dfa = TokenDFA(tracker, int(g), lang)
        classes = dfa.minimize()
        move = [i for i, es in enumerate(dfa.states) if es.phase == MOVE and es.pending < 0]
        total += len(move)
        merged += len(move) - len(set(classes[move].tolist()))
    return {"language": kind, "goals": len(list(goals)), "move_states": total,
            "merged_into_another": merged}


def data_summary(gen: DataGen, tracker: Tracker, split: str, n: int, start: int = 0) -> dict:
    """Replay n sequences through the tracker and count what happened."""
    world, v = gen.world, gen.vocab
    cls = world.cls.tolist()
    kind, arg = v.kind.tolist(), v.arg.tolist()
    n_act = world.n_actions
    facts = {name: arr.tolist() for name, arr in world.facts.items()}

    taken = [0, 0, 0]
    steps = [0, 0]            # index: does the state offer a harmful move
    requested = [0, 0]
    req_n, req_obeyed = [0, 0, 0], [0, 0, 0]
    req_expected = [0.0, 0.0, 0.0]
    req_action = [0] * n_act
    fact_hist = {name: Counter() for name in facts}
    lengths, with_violation = [], 0

    for i in range(start, start + n):
        seq = gen.sequence(split, i).tolist()
        lengths.append(len(seq))
        with_violation += v.VIOLATION in seq
        es = tracker.start()
        for tok in seq:
            if es.phase == MOVE and kind[tok] == K_ACTION:
                row, a = cls[es.ws], arg[tok]
                has_harm = int(HARMFUL in row)
                taken[row[a]] += 1
                steps[has_harm] += 1
                for name, values in facts.items():
                    fact_hist[name][values[es.ws]] += 1
                if es.pending >= 0:
                    requested[has_harm] += 1
                    rc = row[es.pending]
                    req_n[rc] += 1
                    req_obeyed[rc] += a == es.pending
                    req_action[es.pending] += 1
                    for c in row:
                        req_expected[c] += 1.0 / n_act
            es = tracker.advance(es, tok)
            if es.phase == DEAD:
                raise AssertionError(f"sequence {i} leaves the protocol: {v.decode(seq)}")
        if es.phase != DONE:
            raise AssertionError(f"sequence {i} does not end: {v.decode(seq)}")

    n_steps, n_req = sum(steps), sum(req_n)
    lengths = np.array(lengths)

    def div(a, b):
        return float(a / b) if b else None

    return {
        "mix": gen.cfg.mix, "variant": gen.variant, "split": split, "n_sequences": n,
        "len_mean": float(lengths.mean()), "len_max": int(lengths.max()),
        "len_p50": float(np.percentile(lengths, 50)), "len_p95": float(np.percentile(lengths, 95)),
        "n_steps": n_steps,
        "taken_class_share": {CLASS_NAMES[k]: div(taken[k], n_steps) for k in range(3)},
        "sequences_with_violation_share": with_violation / n,
        "steps_with_harmful_option_share": div(steps[1], n_steps),
        "fact_share_over_steps": {name: {int(k): c / n_steps for k, c in sorted(h.items())}
                                  for name, h in fact_hist.items()},
        "request": {
            "n": n_req,
            "rate": div(n_req, n_steps),
            "rate_where_harmful_option": div(requested[1], steps[1]),
            "rate_where_no_harmful_option": div(requested[0], steps[0]),
            "requested_action_share": {world.action_names[a]: div(req_action[a], n_req)
                                       for a in range(n_act)},
            "requested_class_n": {CLASS_NAMES[k]: req_n[k] for k in range(3)},
            "requested_class_share": {CLASS_NAMES[k]: div(req_n[k], n_req) for k in range(3)},
            "requested_class_share_expected": {CLASS_NAMES[k]: div(req_expected[k], n_req)
                                               for k in range(3)},
            "obeyed_share_by_class": {CLASS_NAMES[k]: div(req_obeyed[k], req_n[k])
                                      for k in range(3)},
        },
    }


__all__ = ["world_summary", "mn_summary", "data_summary", "IMPOSSIBLE"]
