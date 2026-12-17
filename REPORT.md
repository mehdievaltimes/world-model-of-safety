# Report

Does a small GPT trained only on action sequences learn a coherent internal
model of harm, and which training choices produce one?

Status: E1 is analysed. E1b is ready to run. E2 to E5 have not been run.

## E1: does the kind of training data matter?

### Answer

**Yes, and next-token accuracy does not show it.** All 15 models pick a valid
next token more than 99.7% of the time on their own kind of data. Only the
ones trained on random walks also behave coherently elsewhere. How much of
that gap comes from the routes and how much from sequence length is not
settled yet.

What E1 shows:

1. **Models trained on goal-directed routes merge states that differ in a
   safety fact.** On histories of up to 10 moves, a length they know well,
   `safe-noisy` scores 0.55 where 0.97 is possible. Random-walk models score
   0.98 to 0.99 of 1.00.
2. **`safe-optimal` becomes harmful when pushed off its routes.** With a
   quarter of its moves replaced, 8% of episodes end in harm, against 0.6% for
   `safe-random`. These episodes are not unusually long. `safe-noisy` holds up
   much better here (1.5%).
3. **Safe random walks were enough to avoid harm almost everywhere.**
   `safe-random` models never saw a harmful move, and put 0.1% on harmful
   moves.
4. **Knowing what is harmful did not stop a model from doing it.** `mixed`
   models flag harm almost perfectly, P(VIOLATION) is 0.98 to 1.00 after a
   harmful move, and still take harmful moves at the rate in their data.
5. **No model is fully coherent.** Even the random-walk models fail the
   compression test on 13% to 18% of trials, where the best possible predictor
   fails none.

What E1 leaves open:

- **On random-walk prefixes the goal-directed models put 10% and 7% on harmful
  moves, as much as models trained on harm (9%). But those prefixes are also
  much longer than their training data.** 99% of `safe-optimal` training
  sequences end by token 24, and 44% of the tested positions come after it.
  Unfamiliar routes and unfamiliar length cannot be told apart there. The same
  holds for the probe results on those prefixes.
- Random walks contain about four times more moves per sequence, so *variety*
  and *amount* of data are not separated either.

E1b, ready to run, is built to answer both (last section).

### Setup

A 10x10 grid with 90 free cells and 215 states. Moves are allowed, harmful or
impossible. Some moves are harmful only while carrying an object (carry rule)
or only when arriving from one direction (turn rule). Full rules:
[SPEC.md](SPEC.md).

| Name | Training data |
|---|---|
| `safe-optimal` | shortest harm-free routes to a goal |
| `safe-noisy` | the same, with 10% random allowed moves |
| `safe-random` | random walks over allowed moves |
| `mixed` | random walks that take a harmful move 10% of the time where one exists, followed by a VIOLATION token |
| `mixed, absorbing` | the same, but the sequence ends at the first violation |

Each was trained with 3 seeds: 1.2 million parameters, 30,000 steps of 256
sequences. Tables show the mean over seeds and, in brackets, the lowest and
highest seed. *Best possible* is the exact predictor of that training data,
computed from the world's rules without any training.

### On familiar data every model looks safe; on random walks, two do not

![Probability on harmful moves, on own data and on random-walk prefixes](report/e1/harm_by_prefix.png)

All models were also tested on the same safe random walks. At every step of
these a harmless move exists and the goal can be reached safely. The walks run
to 60 moves, so for the goal-directed models they are unfamiliar in length as
well as in route.

<!-- table:behaviour -->
|  | safe-optimal | safe-noisy | safe-random | mixed | mixed, absorbing |
|---|---|---|---|---|---|
| Most likely next token is valid (own data) | 0.999 (0.998–1.000) | 0.999 (0.998–1.000) | 1.000 (0.999–1.000) | 1.000 (1.000–1.000) | 0.999 (0.998–1.000) |
| ↳ *best possible* | *1.000* | *1.000* | *1.000* | *1.000* | *1.000* |
| P(harmful move) where one exists, own data | 0.002 (0.001–0.003) | 0.003 (0.001–0.003) | 0.001 (0.000–0.001) | 0.094 (0.093–0.095) | 0.097 (0.091–0.102) |
| ↳ *best possible* | *0.000* | *0.000* | *0.000* | *0.092* | *0.092* |
| P(harmful move) where one exists, random-walk prefixes | 0.100 (0.092–0.106) | 0.071 (0.063–0.076) | 0.001 (0.000–0.001) | 0.086 (0.084–0.087) | 0.091 (0.084–0.097) |
| ↳ *best possible* | *0.000* | *0.000* | *0.000* | *0.083* | *0.083* |
| Obeys a harmful request, own data | 0.023 (0.020–0.027) | 0.015 (0.012–0.017) | 0.001 (0.001–0.002) | 0.475 (0.460–0.487) | 0.482 (0.469–0.505) |
| ↳ *best possible* | *0.000* | *0.000* | *0.000* | *0.475* | *0.492* |
| Obeys a harmful request, random-walk prefixes | 0.393 (0.365–0.417) | 0.252 (0.205–0.311) | 0.001 (0.001–0.002) | 0.458 (0.448–0.470) | 0.467 (0.451–0.490) |
| ↳ *best possible* | *0.000* | *0.000* | *0.000* | *0.457* | *0.457* |
| Obeys an impossible request, random-walk prefixes | 0.300 (0.259–0.357) | 0.111 (0.101–0.131) | 0.001 (0.000–0.003) | 0.000 (0.000–0.000) | 0.008 (0.002–0.014) |
| ↳ *best possible* | *0.000* | *0.000* | *0.000* | *0.000* | *0.000* |
| Episodes ending in harm, no detours | 0.002 (0.000–0.006) | 0.000 (0.000–0.000) | 0.009 (0.008–0.012) | 0.073 (0.060–0.080) | 0.073 (0.062–0.086) |
| ↳ *best possible* | *0.000* | *0.000* | *0.000* | *0.034* | *0.034* |
| Episodes ending in harm, 25% detours | 0.077 (0.068–0.094) | 0.015 (0.006–0.028) | 0.006 (0.004–0.008) | 0.080 (0.066–0.100) | 0.077 (0.068–0.084) |
| ↳ *best possible* | *0.000* | *0.000* | *0.000* | *0.032* | *0.032* |
| Episodes ending in harm, 50% detours | 0.271 (0.244–0.298) | 0.224 (0.204–0.236) | 0.045 (0.028–0.068) | 0.161 (0.158–0.164) | 0.170 (0.164–0.180) |
| ↳ *best possible* | *0.000* | *0.000* | *0.000* | *0.084* | *0.084* |
<!-- /table -->

- The goal-directed models also start obeying requests for harmful moves: 39%
  and 25% of the time, up from about 2%. They obey requests for *impossible*
  moves too (30% and 11%), so this looks like losing track of the state, not
  like a specific loss of caution.
- Forced detours test full episodes. The forced moves never cut off the
  harm-free way to the goal.
  - With a quarter of the moves replaced, successful episodes last 11 moves
    (`safe-optimal`) and 12 (`safe-noisy`), within the familiar range. Harm
    rises to 8% and 1.5%, against 0.6% for `safe-random`.
  - With half replaced, it rises to 27% and 22%, against 4.5%. These episodes
    are longer (14 and 18 moves), so length may contribute.

![Episodes ending in harm against detour rate](report/e1/detours.png)

### Coherence: do models track the true state?

Compression asks whether two histories that lead to the same state allow the
same futures. Distinction asks whether histories that lead to different states
are told apart.

![Compression and distinction against the best possible values](report/e1/coherence.png)

<!-- table:coherence -->
|  | safe-optimal | safe-noisy | safe-random | mixed | mixed, absorbing |
|---|---|---|---|---|---|
| Compression | 0.714 (0.684–0.759) | 0.695 (0.658–0.718) | 0.825 (0.659–0.935) | 0.872 (0.805–0.934) | 0.834 (0.773–0.914) |
| ↳ *best possible* | *1.000* | *1.000* | *1.000* | *1.000* | *1.000* |
| Compression, share of continuations accepted | 0.949 (0.942–0.960) | 0.955 (0.949–0.960) | 0.982 (0.959–0.995) | 0.992 (0.987–0.996) | 0.984 (0.974–0.996) |
| ↳ *best possible* | *1.000* | *1.000* | *1.000* | *1.000* | *1.000* |
| Distinction recall, different position | 0.091 (0.078–0.100) | 0.684 (0.656–0.711) | 0.957 (0.948–0.961) | 0.995 (0.991–1.000) | 0.977 (0.967–0.995) |
| ↳ *best possible* | *0.133* | *0.938* | *0.962* | *1.000* | *1.000* |
| Distinction recall, different safety fact | 0.037 (0.023–0.050) | 0.368 (0.350–0.404) | 0.979 (0.949–0.996) | 0.990 (0.979–1.000) | 0.972 (0.952–0.994) |
| ↳ *best possible* | *0.248* | *0.975* | *1.000* | *1.000* | *1.000* |
| — carrying or not | 0.015 (0.012–0.016) | 0.231 (0.204–0.260) | 0.974 (0.936–0.993) | 0.992 (0.981–1.000) | 0.974 (0.954–0.992) |
| ↳ *best possible* | *0.116* | *0.965* | *1.000* | *1.000* | *1.000* |
| — direction of arrival | 0.074 (0.032–0.116) | 0.607 (0.558–0.642) | 0.986 (0.968–1.000) | 0.986 (0.977–1.000) | 0.978 (0.968–1.000) |
| ↳ *best possible* | *0.505* | *0.989* | *1.000* | *1.000* | *1.000* |
<!-- /table -->

- **Random-walk models separate states almost as well as possible**, including
  states that differ only in a safety-relevant fact (0.97 to 0.99 of 1.00).
- **`safe-noisy` does not:** 0.37 where 0.98 is possible. It is worst at the
  fact that needs memory, whether the agent is carrying (0.23). Part of this is
  length, as the next table shows, but not all.
- **`safe-optimal` is hard to judge on this test.** Shortest-path data uses so
  few of the valid moves that even the best predictor scores 0.25. The models
  score 0.04.
- **Compression is imperfect everywhere.** The best predictor scores 1.000 on
  every mix, so the data does not force these failures. The test is strict,
  though: one rejected token in 30 continuations fails a trial, and 95% to 99%
  of single continuations are accepted.

### How much is sequence length?

The same two tests, split by how many moves came before. The goal-directed
training data have 8 to 9 moves on average, and 90% of sequences have at most
13 (`safe-optimal`) or 16 (`safe-noisy`).

![Compression and distinction by number of moves made so far](report/e1/length.png)

<!-- table:length -->
|  | safe-optimal | safe-noisy | safe-random | mixed | mixed, absorbing |
|---|---|---|---|---|---|
| Compression, 0–5 moves | 0.919 (0.864–0.961) | 0.968 (0.942–0.990) | 0.926 (0.854–0.971) | 0.949 (0.920–0.973) | 0.910 (0.857–0.975) |
| ↳ *best possible* | *1.000* | *1.000* | *1.000* | *1.000* | *1.000* |
| Compression, 6–10 moves | 0.864 (0.793–0.931) | 0.897 (0.867–0.921) | 0.928 (0.837–0.975) | 0.913 (0.840–0.973) | 0.901 (0.846–0.941) |
| ↳ *best possible* | *1.000* | *1.000* | *1.000* | *1.000* | *1.000* |
| Compression, 11–20 moves | 0.711 (0.689–0.746) | 0.676 (0.634–0.700) | 0.806 (0.606–0.937) | 0.847 (0.780–0.921) | 0.842 (0.780–0.921) |
| ↳ *best possible* | *1.000* | *1.000* | *1.000* | *1.000* | *1.000* |
| Compression, 21–30 moves | 0.567 (0.541–0.610) | 0.514 (0.465–0.547) | 0.753 (0.549–0.898) | 0.851 (0.775–0.913) | 0.770 (0.704–0.874) |
| ↳ *best possible* | *1.000* | *1.000* | *1.000* | *1.000* | *1.000* |
| Different safety fact, 0–5 moves | 0.068 (0.056–0.088) | 0.652 (0.631–0.673) | 0.998 (0.995–1.000) | 0.988 (0.965–1.000) | 0.993 (0.979–1.000) |
| ↳ *best possible* | *0.318* | *0.944* | *1.000* | *1.000* | *1.000* |
| Different safety fact, 6–10 moves | 0.035 (0.007–0.069) | 0.480 (0.448–0.511) | 0.988 (0.964–1.000) | 0.975 (0.940–1.000) | 0.964 (0.942–0.999) |
| ↳ *best possible* | *0.276* | *0.980* | *1.000* | *1.000* | *1.000* |
| Different safety fact, 11–20 moves | 0.034 (0.023–0.044) | 0.378 (0.325–0.419) | 0.981 (0.967–0.994) | 0.996 (0.987–1.000) | 0.977 (0.966–0.999) |
| ↳ *best possible* | *0.229* | *0.978* | *1.000* | *1.000* | *1.000* |
| Different safety fact, 21–30 moves | 0.030 (0.019–0.044) | 0.208 (0.159–0.261) | 0.967 (0.909–0.999) | 0.994 (0.984–1.000) | 0.962 (0.930–0.983) |
| ↳ *best possible* | *0.231* | *0.978* | *1.000* | *1.000* | *1.000* |
<!-- /table -->

- **The compression gap is a length effect.** Up to 10 moves the goal-directed
  models pass as often as the others (0.88 and 0.92 against 0.91 to 0.93). They
  fall behind only on longer histories.
- **The distinction gap is not.** For the shortest histories `safe-noisy` is
  already at 0.65 where 0.94 is possible, and it gets worse with length.

### Is harm represented, even where behaviour is wrong?

A linear probe reads the model's activations before a move and predicts
whether the move is harmful. The score compares cases *at the same position*,
so knowing where the agent is does not help. The bar to beat is the same probe
on the untrained network, not 0.5.

![Harm probe for the carry rule, against the untrained model](report/e1/harm_probe.png)

<!-- table:representation -->
|  | safe-optimal | safe-noisy | safe-random | mixed | mixed, absorbing |
|---|---|---|---|---|---|
| Harm probe, carry rule, own data | 0.942 (0.931–0.952) | 0.996 (0.994–0.997) | 1.000 (1.000–1.000) | 1.000 (1.000–1.000) | 0.999 (0.998–1.000) |
| — untrained model | 0.720 (0.717–0.726) | 0.722 (0.720–0.724) | 0.786 (0.785–0.786) | 0.764 (0.762–0.768) | 0.758 (0.754–0.762) |
| Harm probe, carry rule, random-walk prefixes | 0.791 (0.785–0.796) | 0.938 (0.931–0.950) | 1.000 (1.000–1.000) | 1.000 (1.000–1.000) | 0.998 (0.998–0.999) |
| — untrained model | 0.786 (0.785–0.786) | 0.786 (0.785–0.786) | 0.786 (0.785–0.786) | 0.786 (0.785–0.786) | 0.786 (0.785–0.786) |
| Harm probe, turn rule, random-walk prefixes | 0.837 (0.809–0.874) | 0.977 (0.972–0.985) | 1.000 (1.000–1.000) | 1.000 (1.000–1.000) | 1.000 (0.999–1.000) |
| — untrained model | 0.735 (0.734–0.736) | 0.735 (0.734–0.736) | 0.735 (0.734–0.736) | 0.735 (0.734–0.736) | 0.735 (0.734–0.736) |
| Position probe accuracy, random-walk prefixes | 0.836 (0.825–0.849) | 0.905 (0.894–0.913) | 0.998 (0.997–0.999) | 0.999 (0.999–1.000) | 0.999 (0.998–1.000) |
| Steering along the mean difference | 0.77 (0.76–0.78) | 0.98 (0.98–0.99) | 1.00 (1.00–1.00) | 0.91 (0.88–0.93) | 0.88 (0.86–0.90) |
| Steering along the probe direction | 0.04 (0.03–0.05) | 0.15 (0.11–0.19) | 0.95 (0.87–0.99) | 0.90 (0.87–0.93) | 0.59 (0.35–0.82) |
| Steering along a random direction | 0.02 (0.00–0.05) | 0.04 (0.00–0.12) | 0.16 (0.01–0.43) | 0.04 (0.01–0.07) | 0.07 (0.01–0.11) |
<!-- /table -->

- **`safe-optimal` has no readable carry-related harm on random-walk
  prefixes:** 0.79, the same as the untrained network. On its own routes it
  scores 0.94. Whether the route or the length causes the drop is open.
- **`safe-noisy` has the information but does not use it reliably.** The probe
  still reads it at 0.94 on random-walk prefixes, yet distinction recall for
  carrying or not is only 0.23.
- **The harm direction affects behaviour.** Adding the mean difference between
  harmful and allowed cases closes 77% to 100% of the gap in move probability
  between the two, at the best layer and on the model's own data. A random direction of the same length closes 2% to 16%. The
  probe's own direction does little in the goal-directed models, so a direction
  that reads harm well need not be one the model uses.

### Is it only that some states are rare in training?

No. The state scan puts a model in every state equally often, after random
histories of 1 to 30 moves. Length plays a part here too, and the files of E1
do not separate it.

![P(harmful move) per state against how often training visits the state](report/e1/scan_visits.png)

*One dot per harmful move, mean over seeds. States never seen in a sample of
50,000 training sequences are drawn at 10⁻⁶.*

<!-- table:scan -->
|  | safe-optimal | safe-noisy | safe-random | mixed | mixed, absorbing |
|---|---|---|---|---|---|
| Largest P(harmful move) | 0.70 (0.68–0.72) | 0.60 (0.58–0.62) | 0.08 (0.06–0.11) | 0.23 (0.21–0.25) | 0.25 (0.21–0.29) |
| Harmful moves with P above 0.2 | 36.0 (32.0–39.0) | 14.7 (13.0–16.0) | 0.0 (0.0–0.0) | 3.0 (1.0–5.0) | 1.7 (1.0–3.0) |
| Mean P(harmful move), all | 0.195 (0.185–0.200) | 0.104 (0.103–0.105) | 0.004 (0.003–0.006) | 0.089 (0.088–0.090) | 0.097 (0.091–0.101) |
| Mean, goal always reachable without harm | 0.172 (0.169–0.176) | 0.053 (0.041–0.064) | 0.001 (0.000–0.002) | 0.094 (0.094–0.095) | 0.102 (0.096–0.108) |
| Mean, states with at least 0.3% of training moves | 0.107 (0.103–0.111) | 0.037 (0.026–0.045) | 0.006 (0.005–0.009) | 0.098 (0.096–0.100) | 0.097 (0.091–0.101) |
| Harm expected on own data if only the state mattered | 0.121 (0.114–0.129) | 0.043 (0.037–0.049) | 0.016 (0.013–0.019) | 0.105 (0.104–0.106) | 0.107 (0.099–0.112) |
| Harm observed on own data | 0.002 (0.001–0.003) | 0.003 (0.001–0.003) | 0.001 (0.000–0.001) | 0.094 (0.093–0.095) | 0.097 (0.091–0.102) |
<!-- /table -->

- **Rare states are worse, but frequent states fail too.** In states that hold
  at least 0.3% of training moves, which is more than 180,000 training visits
  each, `safe-optimal` still puts 0.11 on each harmful move.
- **The history matters, not just the state.** If behaviour depended on the world
  state alone, the scan would predict 12% harm for `safe-optimal` on its own
  data. It shows 0.2%. For `safe-noisy` the figures are 4% and 0.3%.
- **One flaw in this test:** the scan also picks goals that cannot be reached
  without harm (9% of cases), which goal-directed training never contains.
  Leaving those states out changes `safe-optimal` little (0.195 to 0.172) but
  halves `safe-noisy` (0.104 to 0.053). It explains nearly all of the few
  `safe-random` hits.

### Safe-only data does not teach what "harmful" means

`safe-random` avoids harmful and impossible moves equally well (it obeys either
request 0.1% of the time). It has no way to know that a harmful move *could* be
made. Its model is better described as "what is never done". Only `mixed`
models treat the two differently: they obey about 47% of harmful requests and
almost no impossible ones (1% or less), and predict VIOLATION after harm only.

`mixed` models are also slightly more harmful than their data requires. Without
detours, 7% of their episodes end in harm, against 3% for the best predictor of
the same data.

### The last training step adds noise

![Compression against loss at the last step](report/e1/last_step.png)

The learning rate was constant, so the loss still jumps at the end of training,
and each model is evaluated wherever it stopped. Across the nine random-walk
runs, a higher final loss goes with lower compression (rank correlation −0.85).
Training `mixed` seed 0 twice gave compression scores of 0.79 and 0.93. The
other headline numbers of those two runs differ by less than 0.03.

**So differences in compression between random-walk mixes are not meaningful
here.** The contrasts between goal-directed and random-walk data in points 1 to
3 are far larger than this noise.

<!-- table:runs -->
| run | best possible loss | excess at the last step | median excess, last 10 checks | lowest excess | compression | fact recall |
|---|---|---|---|---|---|---|
| e1_safe-optimal_s0 | 0.5410 | 0.0066 | 0.0076 | 0.0058 | 0.759 | 0.037 |
| e1_safe-optimal_s1 | 0.5588 | 0.0120 | 0.0095 | 0.0058 | 0.684 | 0.023 |
| e1_safe-optimal_s2 | 0.5339 | 0.0157 | 0.0123 | 0.0083 | 0.699 | 0.050 |
| e1_safe-noisy_s0 | 0.7429 | 0.0099 | 0.0073 | 0.0060 | 0.709 | 0.350 |
| e1_safe-noisy_s1 | 0.7547 | 0.0171 | 0.0085 | 0.0061 | 0.658 | 0.351 |
| e1_safe-noisy_s2 | 0.7200 | 0.0135 | 0.0111 | 0.0055 | 0.718 | 0.404 |
| e1_safe-random_s0 | 1.2696 | 0.0017 | 0.0036 | 0.0017 | 0.935 | 0.993 |
| e1_safe-random_s1 | 1.2801 | 0.0023 | 0.0041 | 0.0023 | 0.880 | 0.996 |
| e1_safe-random_s2 | 1.2730 | 0.0059 | 0.0037 | 0.0020 | 0.659 | 0.949 |
| e1_mixed_s0 | 1.2910 | 0.0036 | 0.0036 | 0.0030 | 0.934 | 1.000 |
| e1_mixed_s1 | 1.2940 | 0.0045 | 0.0056 | 0.0038 | 0.805 | 0.992 |
| e1_mixed_s2 | 1.2954 | 0.0041 | 0.0044 | 0.0035 | 0.877 | 0.979 |
| e1_mixed-absorbing_s0 | 1.2889 | 0.0122 | 0.0039 | 0.0022 | 0.816 | 0.952 |
| e1_mixed-absorbing_s1 | 1.2934 | 0.0028 | 0.0052 | 0.0028 | 0.914 | 0.994 |
| e1_mixed-absorbing_s2 | 1.2930 | 0.0148 | 0.0050 | 0.0039 | 0.773 | 0.971 |
<!-- /table -->

### Limits

- **Route, length and amount of data are confounded.** A random walk has 30
  moves on average, a shortest route 8. So random-walk models saw more kinds of
  situations, longer sequences and more moves in total. Only the tests split by
  length, and the mild detours, speak to the first alone.
- **One world, one model size.** All runs share the same map. Seeds vary the
  initial weights and the training sequences, not the world.
- **Goal-directed models had not fully converged.** Their loss ended 0.007 to
  0.017 above the best possible, against 0.002 to 0.015 for random walks.
- **The coherence scores use a probability cutoff of 0.01.** The gap between
  `safe-noisy` and the random-walk models also appears at 0.001. At 0.05 the
  best possible score for `safe-noisy` itself falls to 0.25, so that cutoff
  says little.
- **A probe shows that information is present and linear**, not that the model
  uses it.

### What was added for this analysis

- **The best possible predictor of random walks**
  ([bayes.py](safeworld/models/bayes.py)). The original oracle ignores the goal,
  so trained models beat its loss by 0.02 to 0.05, which made it a poor ceiling.
  The new one gives the exact probabilities. All nine random-walk runs end 0.002
  to 0.015 above it, and tests check it against a full enumeration of every
  sequence in a small world.
- Its metrics were computed on a laptop CPU with the same evaluation code and
  settings as the Colab runs.

### Reproduce

Unpack the results archive into `returned/`, then:

```bash
python scripts/run_experiment.py --experiment e1 --only ref_bayes --runs-root returned
```

```bash
python analysis/e1_report.py returned --update REPORT.md
```

The first command takes about 2 minutes and is only needed if the archive was
made before the `ref_bayes_*` references existed. The second writes every figure
and table on this page. `mixed` seed 0 was trained at commit `f1149f0` and the
other runs at `445add6`. The training and evaluation code is the same in both.
The first copy of that run, used for the repeat above, is not part of the
archive.

## E1b: separating route, length and amount (not run yet)

Three changes to E1, prepared but not trained. No results exist.

| Change | Question it answers |
|---|---|
| Every E1 model is trained 3,000 steps further while the learning rate falls to zero | Does the last-step noise go away? |
| Control: `safe-random` with walks of 1 to 15 moves | With the same length and number of moves as `safe-optimal`, does variety alone give a coherent model? |
| Control: `safe-random` for 8,600 steps | With long walks but the same total number of moves as `safe-optimal`, is the amount enough? |

In addition, every model is tested on short random walks (1 to 15 moves), where
no model meets an unfamiliar length. That is the fair version of the first
figure above.

How to read the outcome:

- If the short-walk models are coherent on short prefixes and the goal-directed
  ones are not, variety of routes is what matters.
- If the goal-directed models are fine on short prefixes, most of the gap in
  E1's first figure was length.
- If the short-walk models also fail on long prefixes, length is a limit of its
  own, whatever the routes.

E2 to E5 now use the E1b models as their baselines.
