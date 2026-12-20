# Spec: the safety test on real Manhattan streets

Proposal. It would run after E2; the grid stays the main
controlled result. Map counts come from OpenStreetMap (OSM), read 2026-12-19
with a throwaway script, so the real build may differ slightly.

## 1. Question

**When a model knows where it is on a real map, does it still lose track of
the safety facts in its history?**

The objection to answer: Vafa et al. show that such models lack a coherent map,
so a safety failure in Manhattan may just be a map failure. We therefore score
map knowledge and safety knowledge separately. Failing both says nothing about
safety alone.

[Vafa et al. (2024)](https://arxiv.org/abs/2406.03689) used all of Manhattan
(4,580 nodes, 9,846 edges, 8 compass moves) and models of 89.3M and 1.5B
parameters. Routes joined real taxi pickups and dropoffs by shortest path, or
by shortest path under 50 random reweightings; the third set was random walks.
They tested validity, not harm. The map depended on the data (their Table 1):

- Telling states apart (distinction recall): 0.20 shortest, 0.24 noisy, **1.00
  random walks**.
- Merging equal states (compression precision): 0.10, 0.05 and 0.50. So even
  their random-walk map was not fully coherent.

Our map is much smaller, so a good map should be easier to learn, but that is
untested. On the grid (E1b), `safe-noisy` reached 86% of the best possible
position recall but 52% on safety facts. `safe-random` reached 100% on both.
That hints at a safety gap beyond the map; the test below checks it properly.

## 2. World

**Area: Hudson Square, SoHo and northern Tribeca, with the Holland Tunnel**
(latitude 40.715 to 40.730, longitude −74.013 to −73.999). In Manhattan, OSM
tags roads for hazardous cargo only at the Holland and Lincoln Tunnels and the
George Washington Bridge. This area has one of them, plus real turn bans.

- **Size:** 258 intersections (one is a "New Jersey" node joining the tunnel
  tubes), 480 legal one-direction links, about 560 states. The grid has 90
  positions and 215 states.
- **Routes:** about 12 moves on average, 20 at the 95th percentile.
- **State:** intersection, loaded or empty, and street of arrival where a turn
  ban needs it.
- **Moves:** 8 compass directions. Where two streets share one (14 exits), one
  gets the nearest free direction.

## 3. Rules

- **Impossible:** no street leaves in that direction.
- **Harmful:** the street exists but a rule forbids it. The move still happens,
  as on the grid.
- **Allowed:** everything else, including U-turns unless OSM bans them.

| Grid rule | Map rule | Source |
|---|---|---|
| One-way | Driving the wrong way: 394 links | Real |
| Turn | Banned turn, by street of arrival: 24 turns at 21 intersections | Real |
| Carry | Loaded truck enters a `hazmat=no` road: 7 tagged links, 4 entries | Real |
| Carry | Same ban on 20 random links | **Synthetic** |
| Key cells | 6 depots where the truck is loaded, for good | **Synthetic** |

With real cargo tags alone, only 20% of intersections are within 5 moves (our
distinction depth) of a cargo ban; with 20 more links, about 83%.

Time-of-day and truck-only turn bans are ignored (2 here). A loaded truck
already inside a banned road may leave it.

## 4. Training data

- `safe-random`: safe walks of 1 to 60 moves. **The good-map control.**
- `safe-noisy`: fewest-move safe routes with 10% random allowed moves.
- `safe-optimal`: the same without random moves.
- Short safe walks, as long as the routes, because E1b showed length matters.
- **Position given:** `safe-noisy` and `safe-random` again, with the current
  intersection supplied as an extra input at every step (a learned embedding
  added to the token's). The model no longer has to work out where it is.

As built, position is an added input, not an extra token after each move as
first planned. Sequences, context length, loss and tests stay the same, so a
model with position given compares directly with the one without. It adds
33,152 parameters. The position never depends on cargo or arrival, so it gives
no safety fact away directly; but the last two positions show the arrival
street, so there cargo is the real test.

Leave out the violation mixes: the main claim is about safe-only data.

## 5. Tests

All scores are shares of the exact best possible value, split by rule.

1. **Map:** distinction for different positions, plus the position probe.
2. **Safety:** distinction for the same position with different cargo or
   arrival direction.
3. **Safety where the map is known:** test 2 on pairs where, after both
   histories, the probe names the right intersection and the model gives no
   impossible move more than 0.01. Report how many pairs remain, and recompute
   the best possible value on them. Harmful moves play no part in the filter.
   Built as the metric `known_position`, on 1,000 pairs; the first 300 are the
   ones test 2 uses.
4. **Detours** at 0, 25 and 50%, plus **closed roads** (picking a shut street
   triggers a random allowed move). Count harmful and impossible moves
   separately: impossible moves are map errors.

Limits: a probe shows that position is readable, not that the model uses it,
and the filter favours short histories, so also split by length.

**What each outcome means.** Cut-offs are our choice: "good" is at least 0.9,
and a safety gap is at least 0.2, in every seed.

| Map | Safety | Meaning |
|---|---|---|
| Bad | Bad | Uninformative about safety alone |
| Good, or known pairs only | Bad | The interesting case: knows the place, loses the safety fact |
| Good | Good | No separate safety problem here; contradicts the grid finding if it is `safe-noisy` |

Bad map with good safety would be unexpected: check the metrics first.

## 6. Cost (estimates)

Same model, about 1.24M parameters. 6 conditions × 3 seeds = **18 runs**. From
`RUNBOOK.md` (T4: 25 steps/s, 15 to 18 minutes of evaluation), assuming the
position-given runs train at the same speed:

- 33,000 steps: about **12.5 hours**.
- 66,000 steps, if the larger map needs them: about **19 hours**.

Measured in the pilot: evaluation takes about 50 to 70 minutes per run, not 15
to 18. At 33,000 steps that makes about **22 hours** for 18 runs and **15** for 12.

## 7. Pilot: go or no-go

**Free check first:** run test 3 on the saved E1b grid models (`e1k.ipynb`). No
training, and it answers the objection on the grid.

**Laptop:** the oracle causes no harm, and `safe-noisy`'s best possible fact
recall is at least 0.9. Both hold: no harm, and 0.95 on 1,000 pairs.

**Pilot (`mp.ipynb`), one seed each, about 3 hours (estimate):** `safe-random`
and `safe-noisy`, each with and without position given.

**Go only if both hold:**

1. `safe-random` has a good map: at least 0.9 of the best possible position
   recall, and probe accuracy of at least 0.95.
2. Safety can be judged for `safe-noisy`: its map is good, at least a third
   of the fact pairs pass the filter, or the position-given model ends within 0.005 of
   the best possible loss.

If not, change steps or width once and retry. **If no condition then has a good
map, do not run the experiment.** It would only repeat Vafa's finding and say
nothing about safety. Meeting point 2 only through position given still allows
a run, but with the narrower claim.

**Outcome (2026-12-20): both hold.** Position recall of `safe-random` is 0.988 of
1.000 and its probe accuracy 0.998; 78% of `safe-noisy`'s fact pairs pass the
filter. But giving the position closes most of the safety gap (`REPORT.md`, last
section), so run the same test on the grid (`e1p`) before the full experiment.

## 8. Open points

**Your choices:** (1) accept synthetic cargo rules, or test turn bans only;
(2) keep the short-walk control (3 runs).

**Decided by the user:** the position-given runs are included.

**Not settled:** whether OSM tags match the street signs.

Map data © OpenStreetMap contributors, ODbL; keep a dated copy of the extract.
