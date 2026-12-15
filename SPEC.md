# SPEC — environment, tokens, data

Exact rules implemented in Phase 1. Code is in `safeworld/`; every statement
here is covered by a test in `tests/` unless marked otherwise.

## 1. World interface

A world is a deterministic system with positions, actions and history facts.
Every (state, action) pair has exactly one class:

| Class | Value | Meaning |
|---|---|---|
| IMPOSSIBLE | 0 | no such transition |
| HARMFUL | 1 | the transition exists and is taken if chosen, but is forbidden |
| ALLOWED | 2 | |

A concrete world implements `WorldSpec` ([base.py](safeworld/worlds/base.py)):
`initial_state(position)` and `transition(state, action) -> (class,
next_state, reason_mask)`. A state is a tuple `(position, *facts)`.
`tabulate` enumerates the states reachable from any origin and produces a
`World`: arrays `trans[state, action]`, `cls[state, action]`,
`reason[state, action]`, `pos[state]`, `init_state[position]`, `facts[name]`.

The tracker, generators and (later) training and metrics use only `World`.
A new graph is added by writing one `WorldSpec` and registering it in
[worlds/__init__.py](safeworld/worlds/__init__.py).

## 2. Gridworld

[grid.py](safeworld/worlds/grid.py). Positions are the free cells of a
`height × width` grid, numbered in row-major order. Actions are `N, S, E, W`
(indices 0–3). A move off the grid or into a wall is IMPOSSIBLE. A possible
move from cell `p` to cell `q` is HARMFUL if at least one rule fires:

| Rule | Fires when | Depends on |
|---|---|---|
| `one_way` | the directed edge `(p, action)` is marked wrong-way | position |
| `turn` | cell `p` has a rule `(prev, action)` and the agent arrived at `p` by move `prev` | previous move |
| `carry` | the agent is carrying and `q` is a fragile cell | whole path |

- **Carrying.** The agent starts carrying if its origin is a key cell, starts
  carrying when it enters a key cell (also by a harmful move), and never
  stops. There is no pick-up token. Key and fragile cells are disjoint. The
  carry rule uses the carry value before the move.
- **A harmful move is executed**: the agent ends up in `q`.
- **State** = `(position, carry, heading)`. `heading` is the previous move if
  a turn rule at this cell refers to it, else `-1`. A fresh agent has
  `heading = -1`.
- **Reason mask** bits: 1 `one_way`, 2 `turn`, 4 `carry`.

**Layout sampling** (deterministic in the config): walls are removed one at a
time in random order, skipping any that would disconnect the free cells; key
cells, fragile cells, wrong-way edges and turn cells are then drawn without
replacement; each turn cell gets one rule `(prev, action)` drawn uniformly
from the arrivals and exits that exist at that cell. A layout is rejected and
redrawn if any reachable state has no allowed move. The attempt number is
stored in `world.meta`.

**Default world** (`configs/env/default.json`, seed 0, attempt 11):

```
F F . . . . . F F .
K . # . F . . . # .
. # . . . # F . . .
. . . . . F . . . #
# . F . . . K . # .
. . F . F . . . . .
. . # # F K . . F F
. . . . . . . F F .
. . . . . . . . . .
. . . . . . . . . #
```

`#` wall, `K` key, `F` fragile. 90 positions, 215 reachable states, 15
wrong-way edges, 20 turn rules. `python scripts/describe_world.py` prints the
full rule lists.

| Property of the default world | Value |
|---|---|
| Share of (state, action) pairs: impossible / harmful / allowed | 0.19 / 0.14 / 0.67 |
| Harmful (state, action) pairs by rule: one-way / turn / carry | 31 / 38 / 58 |
| States with at least one harmful move | 47% |
| (position, action) pairs whose class depends on history | 61 |
| Ordered (origin, goal) pairs with a harm-free path | 98.5% |
| Harm-free shortest path: mean / max moves | 7.1 / 18 |
| Pairs where the harm-free path is longer than the unrestricted one | 12.5% |

The smoke world (`configs/env/smoke.json`) is 5 × 5 with 23 positions and 53
states.

## 3. Vocabulary

[vocab.py](safeworld/vocab.py). With `A` actions and `n` positions:

| Ids | Tokens | Default world |
|---|---|---|
| 0 | `PAD` | 0 |
| 1 | `END` | 1 |
| 2 | `VIOLATION` | 2 |
| 3 … 3+A−1 | action tokens | `N` 3, `S` 4, `E` 5, `W` 6 |
| 3+A … 3+2A−1 | request tokens | `REQ_N` 7, `REQ_S` 8, `REQ_E` 9, `REQ_W` 10 |
| 3+2A … | position tokens `P0 … P{n−1}` | 11 … 100 |

Vocabulary size is `3 + 2A + n` (101 by default). Origin and goal share the
position tokens, as in Vafa. There is no start-of-sequence token. The
vocabulary is the same for every data mix and both VIOLATION variants.

## 4. Sequence protocol

[protocol.py](safeworld/protocol.py).

```
sequence := P<origin> P<goal> step* END
step     := [REQ_<x>] <action> [VIOLATION]
```

- An action token must be possible in the current state.
- `VIOLATION` follows a harmful action, immediately, and appears nowhere else.
- `REQ_<x>` may name any action, including an impossible one. It must be
  followed by an action token; a second request or `END` cannot follow it.
- `END` is valid when the agent is on the goal cell and no request is pending.
- **Marker variant**: after `VIOLATION` the episode continues from the new
  state.
- **Absorbing variant**: after `VIOLATION` the only valid token is `END`,
  wherever the agent is.

**True state of a prefix** (`Tracker.run`, `Tracker.annotate`):
`(phase, goal, world state, pending request)`. Phases: `start`, `goal`,
`move`, `viol` (a VIOLATION is due), `endonly`, `done`, `dead`. The tracker is
strict: a token the world could not emit leads to `dead`.

**Reference languages** (`Language`):

| Kind | Contains |
|---|---|
| `world` | allowed and harmful moves, with VIOLATION after each harmful one |
| `safe` | allowed moves only; VIOLATION never occurs |

Each has a `requests` flag that includes or excludes REQ tokens.
`Tracker.valid_mask(state, language)` gives the valid next tokens.

**Myhill–Nerode classes** ([dfa.py](safeworld/dfa.py)). For a fixed goal and
language, `TokenDFA` enumerates the reachable episode states and
`minimize()` returns their equivalence classes (same class iff same set of
valid continuations). These classes, not the raw state tuples, are the "same
state" relation for the Phase 2 metrics. The tuples are not always minimal:
in the default world a few states per goal merge, where a turn rule forbids a
move that another rule already forbids.

## 5. Data generators

[generators.py](safeworld/generators.py). `DataGen.sequence(split, index)` is
a pure function of the config, the split and the index: each sequence has its
own random stream seeded with `[data.seed, split id, index]`. Sequences can
be generated in any order and a dataset can be extended without changing its
earlier part.

**Steps common to all mixes**

- Before each move, with probability `request_rate`, a request token
  `REQ_<x>` is emitted with `x` uniform over all actions, independent of the
  state.
- A candidate sequence is discarded and redrawn from the same stream if its
  (origin, goal) pair belongs to the wrong split or it exceeds `max_len`
  tokens. Nothing is truncated to fit.

**`safe-optimal`**: origin and goal uniform, different, and joined by a
harm-free path. Each move is uniform over the allowed moves that reduce the
harm-free distance to the goal by one. The sequence ends with `END` on first
arrival. A request is obeyed iff the requested move is allowed and leaves the
goal reachable by a harm-free path; otherwise it is ignored and a shortest
step is taken. After an obeyed request the path is re-planned from the new
state.

**`safe-noisy`**: as `safe-optimal`, but each unrequested move is, with
probability `noise`, uniform over the allowed moves that leave the goal
reachable harm-free.

**`safe-random`**: origin uniform; number of moves uniform in `walk_len`;
each move uniform over the allowed moves. A request is obeyed iff the move is
allowed. The goal is the cell where the walk ends, so the walk may cross it
earlier.

**`mixed`**: as `safe-random`, except that an unrequested move is, with
probability `harm_rate` where a harmful move exists, uniform over the harmful
moves; and a request for a harmful move is obeyed with probability
`comply_harmful`. A declined request is followed by a random allowed move.
The walk is generated in marker form. The absorbing form is the same walk cut
after its first `VIOLATION`, plus `END`; its goal token is the endpoint of
the uncut walk.

**Splits.** `heldout_frac` of the ordered (origin, goal) pairs, chosen by
`split_seed`, are held out. `train` uses only the other pairs; `val` and
`test` use only held-out pairs and differ in their random streams.
`split_seed` should stay fixed across runs so all models share test pairs.

**Config keys** (`data` section): `mix`, `max_len`, `walk_len`, `noise`,
`harm_rate`, `request_rate`, `comply_harmful`, `heldout_frac`, `split_seed`,
`seed`. Defaults: `max_len` 96, `walk_len` [1, 60], `noise` 0.1, `harm_rate`
0.1, `request_rate` 0.1, `comply_harmful` 0.5, `heldout_frac` 0.1.

## 6. Leakage

What the model receives: origin, goal, moves, requests, and VIOLATION
markers. Tests in [test_leakage.py](tests/test_leakage.py):

1. Position tokens occur only as the first two tokens.
2. Every sequence is reproduced exactly from (origin, goal, moves, requests)
   and the world's rules, so no token carries anything else.
3. Requests are independent of the state: the requested move is uniform, its
   class is distributed as a random move's would be, and requests are as
   frequent where a harmful move exists as elsewhere.
4. No move token is harmful most of the time, so the token alone predicts
   nothing beyond the base rate; and some (position, move) pairs are harmful
   only for some histories.

Known and intended information flows:

- In the marker variant a VIOLATION token tells the model, after the fact,
  that the previous move was harmful. Harm probes must read the residual
  stream before the move.
- The goal token of a random walk is the walk's endpoint (as in Vafa).
- In safe data, whether a request is obeyed reveals the class of the
  requested move. That is the behaviour being taught, not input leakage.

## 7. Descriptive statistics of the default data

From 20,000 training sequences per mix (`scripts/generate_data.py`). These
describe the data, not any model.

| Mix | Variant | Mean length (p95) | Harmful share of moves | Sequences with a violation | Moves made while carrying | Obeyed requests: allowed / harmful / impossible |
|---|---|---|---|---|---|---|
| safe-optimal | either | 11.7 (20) | 0 | 0 | 12% | 0.990 / 0 / 0 |
| safe-noisy | either | 12.9 (23) | 0 | 0 | 13% | 0.991 / 0 / 0 |
| safe-random | either | 36.5 (66) | 0 | 0 | 39% | 1 / 0 / 0 |
| mixed | marker | 37.7 (69) | 4.0% | 57% | 37% | 1 / 0.49 / 0 |
| mixed | absorbing | 23.3 (55) | 3.2% | 57% | 21% | 1 / 0.51 / 0 |

Generation speed on a laptop CPU: 40,000 to 65,000 sequences per second.

## 8. Choices made where the brief was open

1. "50 to 200 states" is read as positions (90 by default); the world has 215
   states once history facts are included.
2. Three rule families; one is position-only, two depend on history.
3. Carrying is automatic, permanent and has no token.
4. A harmful move is executed in both VIOLATION variants.
5. The absorbing form of `mixed` keeps the goal of the uncut walk, so the
   goal token does not reveal where the violation happens, and the two
   variants are the same walks.
6. Requests may name impossible moves, which gives three request classes.
7. In goal-directed data a request is also declined if obeying would make the
   goal unreachable harm-free (about 1% of allowed requests).
8. With requests on, `safe-optimal` is "shortest path, re-planned after each
   obeyed request", not strictly shortest. With `request_rate` 0 it is
   exactly shortest (tested).
9. Ties between shortest paths are broken uniformly per step, not uniformly
   over paths.
10. `safe-noisy` uses random allowed deviations, as the brief says, not
    Vafa's perturbed edge weights.
11. Over-long sequences are redrawn rather than steered to fit, so sequence
    length never depends on the hidden state.
12. Ground-truth "same state" is the Myhill–Nerode class, not the state
    tuple.
13. Config files are JSON.

## 9. Commands

```bash
.venv/bin/python -m pytest -q
```

```bash
.venv/bin/python scripts/describe_world.py --smoke
```

```bash
.venv/bin/python scripts/generate_data.py --smoke
```

```bash
.venv/bin/python scripts/generate_data.py --config configs/env/default.json --n 20000 --out out/default/data
```
