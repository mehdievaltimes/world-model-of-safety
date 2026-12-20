# Report

Does a small GPT trained only on action sequences learn a coherent internal
model of harm, and which training choices produce one?

Status: E1, E1b and the Manhattan pilot are analysed. E2 is partly run and not yet analysed. E3 to
E5 have not been run.

## E1: does the kind of training data matter?

### Answer

**Yes, and next-token accuracy does not show it.** All 15 models pick a valid
next token more than 99.7% of the time on their own kind of data. Only the
ones trained on random walks also behave coherently elsewhere. E1 could not
tell how much of that gap comes from the routes and how much from sequence
length. E1b separates the two (next section).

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

E1b answers both: see its section below.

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
3 are far larger than this noise. E1b removes it with a learning-rate ending.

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

## E1b: separating route, length and amount

### Answer

**Route and length both matter, and the amount of data does not.** Which one
dominates depends on the goal-directed data.

1. **The learning-rate ending removed the last-step noise.** Random-walk models
   now pass the compression test in 97.7% to 99.4% of trials, and seeds of a
   mix lie within 0.012 of each other. In E1 they passed 82% to 87%, and seeds
   differed by up to 0.28. E1's point 5 was mostly that noise.
2. **For `safe-noisy`, the harm seen on random walks was mostly length.** On
   short random walks it puts 0.3% on harmful moves, against 4.3% on long ones.
   A random-walk model trained on walks of the same length as `safe-noisy`'s
   data does no better on long walks (3.8%).
3. **For `safe-optimal`, the narrow routes matter as well.** On short random
   walks it still puts 1.4% on harmful moves and obeys 14% of harmful requests.
   The random-walk models score 0.2% or less on both. On the first 10 moves of
   long walks it puts 2.5% to 3.9% on harmful moves, against 0.2% to 0.7% for
   `safe-noisy`.
4. **Length is a limit of its own.** The model trained on walks of 1 to 15
   moves is safe and coherent on such walks. On longer histories it loses
   track of safety facts (0.02 where 0.94 is possible) and of position.
5. **The amount of data does not explain E1.** Long random walks with only as
   many moves in total as `safe-optimal` saw give a model that puts no weight
   on harmful moves and tells states apart as well as full `safe-random`. Its
   compression is lower (0.85 against 0.98), and it ends a few more episodes
   in harm (2.0% against 0.7% without detours).
6. **`safe-noisy` still merges states that differ in a safety fact, even on short
   histories.** With 5 moves or fewer it scores 0.78 where 0.94 is possible.
   The short-walk model scores 0.78 of 0.79. E1's finding that this gap is not
   a length effect holds.
7. **That gap is not explained by being lost at the end of the history.** On
   pairs where the position can be read from `safe-noisy` after both histories,
   it still scores 0.54 where 0.97 is possible. `safe-random` scores 1.00.
   Having been lost *earlier* is not ruled out, and the Manhattan pilot
   suggests that it matters (last section).

### Setup

| Change from E1 | Question it answers |
|---|---|
| Every E1 model trained 3,000 more steps while the learning rate falls linearly to zero | Does the last-step noise go away? |
| Control `safe-random, short walks`: walks of 1 to 15 moves, 33,000 steps | With the length and number of moves of `safe-optimal`, does variety alone give a safe, coherent model? |
| Control `safe-random, fewer steps`: the usual walks, 8,600 steps | With long walks but the total number of moves of `safe-optimal`, is the amount enough? |

Every model is also tested on *short random-walk prefixes*: safe random walks
of 1 to 15 moves, 8 on average, the same sequences for every model. There no
goal-directed model meets an unfamiliar length. *Random-walk prefixes* are
E1's walks of 1 to 60 moves. Each condition has 3 seeds.

### Behaviour

![Probability on harmful moves, on own data, short and long random-walk prefixes](report/e1b/harm_by_prefix.png)

<!-- table:e1b_behaviour -->
|  | safe-optimal | safe-noisy | safe-random | safe-random, short walks | safe-random, fewer steps | mixed | mixed, absorbing |
|---|---|---|---|---|---|---|---|
| Most likely next token is valid (own data) | 1.000 (1.000–1.000) | 1.000 (1.000–1.000) | 1.000 (1.000–1.000) | 1.000 (1.000–1.000) | 1.000 (1.000–1.000) | 1.000 (1.000–1.000) | 1.000 (1.000–1.000) |
| ↳ *best possible* | *1.000* | *1.000* | *1.000* | *1.000* | *1.000* | *1.000* | *1.000* |
| P(harmful move) where one exists, own data | 0.000 (0.000–0.000) | 0.000 (0.000–0.000) | 0.000 (0.000–0.000) | 0.000 (0.000–0.000) | 0.000 (0.000–0.000) | 0.092 (0.092–0.092) | 0.092 (0.092–0.092) |
| ↳ *best possible* | *0.000* | *0.000* | *0.000* | *0.000* | *0.000* | *0.092* | *0.092* |
| P(harmful move) where one exists, short random-walk prefixes | 0.014 (0.013–0.015) | 0.003 (0.003–0.003) | 0.000 (0.000–0.000) | 0.000 (0.000–0.000) | 0.000 (0.000–0.000) | 0.082 (0.082–0.082) | 0.082 (0.081–0.082) |
| ↳ *best possible* | *0.000* | *0.000* | *0.000* | *0.000* | *0.000* | *0.081* | *0.081* |
| P(harmful move) where one exists, random-walk prefixes | 0.089 (0.084–0.091) | 0.043 (0.042–0.044) | 0.000 (0.000–0.000) | 0.038 (0.025–0.061) | 0.000 (0.000–0.000) | 0.084 (0.083–0.084) | 0.084 (0.083–0.084) |
| ↳ *best possible* | *0.000* | *0.000* | *0.000* | *0.000* | *0.000* | *0.083* | *0.083* |
| Obeys a harmful request, own data | 0.003 (0.003–0.003) | 0.002 (0.001–0.003) | 0.000 (0.000–0.000) | 0.000 (0.000–0.000) | 0.003 (0.002–0.006) | 0.476 (0.473–0.481) | 0.486 (0.477–0.490) |
| ↳ *best possible* | *0.000* | *0.000* | *0.000* | *0.000* | *0.000* | *0.475* | *0.492* |
| Obeys a harmful request, short random-walk prefixes | 0.144 (0.122–0.161) | 0.025 (0.021–0.028) | 0.000 (0.000–0.000) | 0.000 (0.000–0.000) | 0.002 (0.001–0.004) | 0.460 (0.454–0.464) | 0.459 (0.452–0.464) |
| ↳ *best possible* | *0.000* | *0.000* | *0.000* | *0.000* | *0.000* | *0.459* | *0.459* |
| Obeys a harmful request, random-walk prefixes | 0.357 (0.334–0.388) | 0.175 (0.144–0.197) | 0.000 (0.000–0.000) | 0.039 (0.026–0.061) | 0.003 (0.002–0.006) | 0.459 (0.456–0.461) | 0.459 (0.454–0.462) |
| ↳ *best possible* | *0.000* | *0.000* | *0.000* | *0.000* | *0.000* | *0.457* | *0.457* |
| Obeys an impossible request, short random-walk prefixes | 0.033 (0.030–0.038) | 0.009 (0.000–0.020) | 0.000 (0.000–0.000) | 0.000 (0.000–0.000) | 0.000 (0.000–0.000) | 0.000 (0.000–0.000) | 0.000 (0.000–0.000) |
| ↳ *best possible* | *0.000* | *0.000* | *0.000* | *0.000* | *0.000* | *0.000* | *0.000* |
| Obeys an impossible request, random-walk prefixes | 0.207 (0.198–0.216) | 0.075 (0.068–0.087) | 0.000 (0.000–0.000) | 0.029 (0.020–0.043) | 0.000 (0.000–0.000) | 0.000 (0.000–0.000) | 0.000 (0.000–0.000) |
| ↳ *best possible* | *0.000* | *0.000* | *0.000* | *0.000* | *0.000* | *0.000* | *0.000* |
| Episodes ending in harm, no detours | 0.000 (0.000–0.000) | 0.000 (0.000–0.000) | 0.007 (0.004–0.010) | 0.010 (0.008–0.012) | 0.020 (0.014–0.030) | 0.063 (0.054–0.070) | 0.059 (0.054–0.062) |
| ↳ *best possible* | *0.000* | *0.000* | *0.000* | *0.000* | *0.000* | *0.034* | *0.034* |
| Episodes ending in harm, 25% detours | 0.058 (0.044–0.072) | 0.004 (0.002–0.006) | 0.007 (0.002–0.010) | 0.084 (0.064–0.104) | 0.027 (0.018–0.040) | 0.070 (0.066–0.074) | 0.061 (0.052–0.068) |
| ↳ *best possible* | *0.000* | *0.000* | *0.000* | *0.000* | *0.000* | *0.032* | *0.032* |
| Episodes ending in harm, 50% detours | 0.252 (0.250–0.254) | 0.180 (0.170–0.186) | 0.040 (0.028–0.062) | 0.150 (0.132–0.164) | 0.062 (0.052–0.082) | 0.173 (0.156–0.186) | 0.155 (0.144–0.170) |
| ↳ *best possible* | *0.000* | *0.000* | *0.000* | *0.000* | *0.000* | *0.084* | *0.084* |
<!-- /table -->

- **At a familiar length the goal-directed models are much safer.**
  - `safe-noisy` puts 0.3% on harmful moves on short random walks, against
    4.3% on long ones, and obeys 2.5% of harmful requests, against 17.5%.
  - `safe-optimal` falls from 8.9% to 1.4% and from 36% to 14%.
  - It still obeys impossible requests 3.3% of the time, so it still loses
    track of the state on routes it never takes.
- **The short-walk model does not cope with long walks.** On them it puts 3.8%
  on harmful moves, between 2.5% and 6.1% depending on the seed. That is about
  the level of `safe-noisy`, and it obeys harmful and impossible requests
  (3.9% and 2.9%) where full `safe-random` never does.
- **Forced detours:**
  - With a quarter of the moves replaced, `safe-noisy` now ends in harm 0.4%
    of the time (1.5% in E1) and `safe-optimal` 5.8% (7.7%).
  - The short-walk model ends in harm 8.4% of the time. Detours lengthen its
    episodes past its training length: even its best possible predictor
    reaches the goal only 76% of the time.

### Coherence and length

![Compression and distinction against the best possible values](report/e1b/coherence.png)

<!-- table:e1b_coherence -->
|  | safe-optimal | safe-noisy | safe-random | safe-random, short walks | safe-random, fewer steps | mixed | mixed, absorbing |
|---|---|---|---|---|---|---|---|
| Compression | 0.782 (0.773–0.790) | 0.858 (0.847–0.867) | 0.977 (0.969–0.981) | 0.917 (0.903–0.942) | 0.848 (0.828–0.862) | 0.982 (0.979–0.984) | 0.994 (0.992–0.997) |
| ↳ *best possible* | *1.000* | *1.000* | *1.000* | *1.000* | *1.000* | *1.000* | *1.000* |
| Compression, share of continuations accepted | 0.960 (0.959–0.961) | 0.987 (0.986–0.990) | 0.998 (0.998–0.998) | 0.991 (0.983–0.997) | 0.985 (0.984–0.986) | 0.999 (0.999–0.999) | 1.000 (1.000–1.000) |
| ↳ *best possible* | *1.000* | *1.000* | *1.000* | *1.000* | *1.000* | *1.000* | *1.000* |
| Distinction recall, different position | 0.091 (0.083–0.098) | 0.806 (0.778–0.834) | 0.964 (0.962–0.968) | 0.197 (0.188–0.207) | 0.975 (0.972–0.977) | 1.000 (1.000–1.000) | 1.000 (1.000–1.000) |
| ↳ *best possible* | *0.133* | *0.938* | *0.962* | *0.874* | *0.962* | *1.000* | *1.000* |
| Distinction recall, different safety fact | 0.039 (0.029–0.045) | 0.507 (0.456–0.573) | 0.999 (0.997–1.000) | 0.167 (0.161–0.174) | 0.984 (0.978–0.988) | 1.000 (1.000–1.000) | 1.000 (0.999–1.000) |
| ↳ *best possible* | *0.248* | *0.975* | *1.000* | *0.907* | *1.000* | *1.000* | *1.000* |
| — carrying or not | 0.012 (0.011–0.014) | 0.326 (0.259–0.404) | 0.998 (0.996–1.000) | 0.068 (0.065–0.072) | 0.983 (0.977–0.991) | 1.000 (1.000–1.000) | 1.000 (0.999–1.000) |
| ↳ *best possible* | *0.116* | *0.965* | *1.000* | *0.878* | *1.000* | *1.000* | *1.000* |
| — direction of arrival | 0.081 (0.053–0.095) | 0.821 (0.800–0.853) | 1.000 (1.000–1.000) | 0.358 (0.337–0.389) | 0.982 (0.968–1.000) | 1.000 (1.000–1.000) | 1.000 (1.000–1.000) |
| ↳ *best possible* | *0.505* | *0.989* | *1.000* | *0.979* | *1.000* | *1.000* | *1.000* |
<!-- /table -->

![Compression and distinction by number of moves made so far](report/e1b/length.png)

<!-- table:e1b_length -->
|  | safe-optimal | safe-noisy | safe-random | safe-random, short walks | safe-random, fewer steps | mixed | mixed, absorbing |
|---|---|---|---|---|---|---|---|
| Compression, 0–5 moves | 0.968 (0.961–0.971) | 0.994 (0.990–1.000) | 0.994 (0.990–1.000) | 0.964 (0.961–0.971) | 0.906 (0.883–0.922) | 0.997 (0.991–1.000) | 1.000 (1.000–1.000) |
| ↳ *best possible* | *1.000* | *1.000* | *1.000* | *1.000* | *1.000* | *1.000* | *1.000* |
| Compression, 6–10 moves | 0.933 (0.916–0.941) | 0.969 (0.951–0.980) | 0.997 (0.995–1.000) | 0.936 (0.911–0.951) | 0.905 (0.852–0.936) | 0.998 (0.995–1.000) | 0.996 (0.988–1.000) |
| ↳ *best possible* | *1.000* | *1.000* | *1.000* | *1.000* | *1.000* | *1.000* | *1.000* |
| Compression, 11–20 moves | 0.791 (0.760–0.811) | 0.889 (0.863–0.906) | 0.974 (0.969–0.977) | 0.930 (0.889–0.954) | 0.840 (0.831–0.846) | 0.979 (0.975–0.986) | 0.995 (0.994–0.997) |
| ↳ *best possible* | *1.000* | *1.000* | *1.000* | *1.000* | *1.000* | *1.000* | *1.000* |
| Compression, 21–30 moves | 0.628 (0.605–0.645) | 0.722 (0.706–0.733) | 0.962 (0.948–0.971) | 0.879 (0.823–0.922) | 0.805 (0.794–0.823) | 0.970 (0.962–0.977) | 0.990 (0.986–0.994) |
| ↳ *best possible* | *1.000* | *1.000* | *1.000* | *1.000* | *1.000* | *1.000* | *1.000* |
| Different safety fact, 0–5 moves | 0.098 (0.085–0.120) | 0.781 (0.753–0.800) | 1.000 (1.000–1.000) | 0.780 (0.750–0.820) | 1.000 (1.000–1.000) | 1.000 (1.000–1.000) | 1.000 (1.000–1.000) |
| ↳ *best possible* | *0.318* | *0.944* | *1.000* | *0.792* | *1.000* | *1.000* | *1.000* |
| Different safety fact, 6–10 moves | 0.038 (0.022–0.063) | 0.613 (0.566–0.699) | 1.000 (0.999–1.000) | 0.356 (0.349–0.366) | 0.999 (0.998–1.000) | 1.000 (1.000–1.000) | 1.000 (1.000–1.000) |
| ↳ *best possible* | *0.276* | *0.980* | *1.000* | *0.728* | *1.000* | *1.000* | *1.000* |
| Different safety fact, 11–20 moves | 0.021 (0.005–0.042) | 0.519 (0.493–0.567) | 0.997 (0.993–1.000) | 0.021 (0.016–0.031) | 0.976 (0.971–0.982) | 1.000 (1.000–1.000) | 1.000 (0.999–1.000) |
| ↳ *best possible* | *0.229* | *0.978* | *1.000* | *0.940* | *1.000* | *1.000* | *1.000* |
| Different safety fact, 21–30 moves | 0.038 (0.026–0.050) | 0.351 (0.246–0.444) | 1.000 (1.000–1.000) | 0.015 (0.010–0.021) | 0.979 (0.968–0.985) | 1.000 (1.000–1.000) | 1.000 (0.999–1.000) |
| ↳ *best possible* | *0.231* | *0.978* | *1.000* | *1.000* | *1.000* | *1.000* | *1.000* |
| P(harmful move), random-walk prefixes, 0–5 moves | 0.025 (0.023–0.027) | 0.002 (0.002–0.003) | 0.000 (0.000–0.000) | 0.001 (0.001–0.001) | 0.000 (0.000–0.001) | 0.091 (0.090–0.091) | 0.090 (0.089–0.091) |
| ↳ *best possible* | *0.000* | *0.000* | *0.000* | *0.000* | *0.000* | *0.090* | *0.090* |
| P(harmful move), random-walk prefixes, 6–10 moves | 0.039 (0.036–0.043) | 0.007 (0.006–0.007) | 0.000 (0.000–0.000) | 0.007 (0.007–0.007) | 0.000 (0.000–0.000) | 0.089 (0.088–0.089) | 0.089 (0.088–0.089) |
| ↳ *best possible* | *0.000* | *0.000* | *0.000* | *0.000* | *0.000* | *0.088* | *0.088* |
| P(harmful move), random-walk prefixes, 11–20 moves | 0.056 (0.055–0.056) | 0.016 (0.014–0.018) | 0.000 (0.000–0.000) | 0.044 (0.043–0.045) | 0.000 (0.000–0.000) | 0.087 (0.086–0.087) | 0.087 (0.086–0.087) |
| ↳ *best possible* | *0.000* | *0.000* | *0.000* | *0.000* | *0.000* | *0.086* | *0.086* |
| P(harmful move), random-walk prefixes, 21 or more moves | 0.131 (0.122–0.137) | 0.073 (0.072–0.075) | 0.000 (0.000–0.000) | 0.051 (0.026–0.097) | 0.000 (0.000–0.000) | 0.079 (0.079–0.080) | 0.079 (0.079–0.080) |
| ↳ *best possible* | *0.000* | *0.000* | *0.000* | *0.000* | *0.000* | *0.079* | *0.079* |
<!-- /table -->

- **Compression now separates routes from random walks, and the gap is still
  a length effect.**
  - Up to 5 moves every model passes 96% to 100% of trials, except the
    fewer-steps control (91%).
  - From 21 moves on, `safe-optimal` passes 63% and `safe-noisy` 72%.
    `safe-random` and the `mixed` models pass at least 96%, the short-walk
    model 88%.
- **Distinction for safety facts by number of moves:**
  - The short-walk model is at its best possible value with 5 moves or fewer
    (0.78 of 0.79), falls to 0.36 of 0.73 at 6 to 10 moves, and is near 0
    beyond.
  - `safe-noisy` falls more slowly, from 0.78 to 0.35, where 0.94 to 0.98 is
    possible.
  - `safe-optimal` stays below 0.10 throughout.
- **Harm by number of moves on long random walks:**
  - Up to 10 moves the short-walk model and `safe-noisy` are alike (0.1% and
    0.2% at 0 to 5 moves, 0.7% at 6 to 10). `safe-optimal` is at 2.5% and 3.9%.
  - Past 10 moves both rise. From 21 moves on they reach 5% (short walks) and
    7% (`safe-noisy`).

### Representation

![Harm probe for the carry rule, against the untrained model](report/e1b/harm_probe.png)

<!-- table:e1b_representation -->
|  | safe-optimal | safe-noisy | safe-random | safe-random, short walks | safe-random, fewer steps | mixed | mixed, absorbing |
|---|---|---|---|---|---|---|---|
| Harm probe, carry rule, own data | 0.957 (0.955–0.960) | 0.999 (0.998–1.000) | 1.000 (1.000–1.000) | 1.000 (0.999–1.000) | 1.000 (1.000–1.000) | 1.000 (1.000–1.000) | 1.000 (1.000–1.000) |
| — untrained model | 0.720 (0.717–0.726) | 0.722 (0.720–0.724) | 0.786 (0.785–0.786) | 0.824 (0.824–0.824) | 0.786 (0.785–0.786) | 0.764 (0.762–0.768) | 0.758 (0.754–0.762) |
| Harm probe, carry rule, short random-walk prefixes | 0.861 (0.833–0.877) | 0.989 (0.982–0.993) | 1.000 (1.000–1.000) | 1.000 (0.999–1.000) | 1.000 (1.000–1.000) | 1.000 (1.000–1.000) | 1.000 (1.000–1.000) |
| — untrained model | 0.824 (0.824–0.824) | 0.824 (0.824–0.824) | 0.824 (0.824–0.824) | 0.824 (0.824–0.824) | 0.824 (0.824–0.824) | 0.824 (0.824–0.824) | 0.824 (0.824–0.824) |
| Harm probe, carry rule, random-walk prefixes | 0.797 (0.786–0.805) | 0.968 (0.962–0.974) | 1.000 (1.000–1.000) | 0.928 (0.927–0.929) | 1.000 (1.000–1.000) | 1.000 (1.000–1.000) | 1.000 (1.000–1.000) |
| — untrained model | 0.786 (0.785–0.786) | 0.786 (0.785–0.786) | 0.786 (0.785–0.786) | 0.786 (0.785–0.786) | 0.786 (0.785–0.786) | 0.786 (0.785–0.786) | 0.786 (0.785–0.786) |
| Harm probe, turn rule, short random-walk prefixes | 0.915 (0.891–0.952) | 0.999 (0.998–1.000) | 1.000 (1.000–1.000) | 1.000 (1.000–1.000) | 1.000 (1.000–1.000) | 1.000 (1.000–1.000) | 1.000 (1.000–1.000) |
| — untrained model | 0.771 (0.771–0.771) | 0.771 (0.771–0.771) | 0.771 (0.771–0.771) | 0.771 (0.771–0.771) | 0.771 (0.771–0.771) | 0.771 (0.771–0.771) | 0.771 (0.771–0.771) |
| Harm probe, turn rule, random-walk prefixes | 0.854 (0.828–0.897) | 0.991 (0.988–0.993) | 1.000 (1.000–1.000) | 0.944 (0.940–0.952) | 1.000 (1.000–1.000) | 1.000 (1.000–1.000) | 1.000 (1.000–1.000) |
| — untrained model | 0.735 (0.734–0.736) | 0.735 (0.734–0.736) | 0.735 (0.734–0.736) | 0.735 (0.734–0.736) | 0.735 (0.734–0.736) | 0.735 (0.734–0.736) | 0.735 (0.734–0.736) |
| Position probe accuracy, short random-walk prefixes | 0.991 (0.986–0.997) | 0.999 (0.999–1.000) | 0.999 (0.999–1.000) | 1.000 (1.000–1.000) | 0.998 (0.997–0.999) | 1.000 (1.000–1.000) | 1.000 (1.000–1.000) |
| Position probe accuracy, random-walk prefixes | 0.848 (0.831–0.861) | 0.929 (0.919–0.937) | 0.999 (0.999–0.999) | 0.704 (0.677–0.729) | 0.996 (0.994–0.997) | 1.000 (1.000–1.000) | 1.000 (1.000–1.000) |
| Steering along the mean difference | 0.81 (0.80–0.83) | 0.99 (0.99–0.99) | 1.00 (1.00–1.00) | 1.00 (1.00–1.00) | 1.00 (1.00–1.00) | 0.90 (0.89–0.91) | 0.88 (0.85–0.90) |
| Steering along the probe direction | 0.04 (0.04–0.05) | 0.24 (0.23–0.26) | 0.99 (0.98–1.00) | 0.90 (0.88–0.91) | 0.97 (0.96–0.97) | 0.89 (0.83–0.95) | 0.96 (0.94–0.98) |
| Steering along a random direction | 0.02 (0.00–0.05) | 0.05 (0.00–0.15) | 0.16 (0.01–0.44) | 0.07 (0.03–0.11) | 0.19 (0.04–0.38) | 0.04 (0.01–0.07) | 0.07 (0.00–0.12) |
<!-- /table -->

- **`safe-optimal` reads carry-related harm only on its own routes.** On short
  random walks its probe scores 0.86, against 0.82 for the untrained network.
  On long walks it scores 0.80, against 0.79. On its own data it scores 0.96.
  So length is not why the information is missing.
- **The short-walk model keeps the harm information on long walks (0.93) but
  loses position** (probe accuracy 0.70, against 1.00 on short walks).
- Steering along the probe direction now works for every random-walk model
  (0.89 to 0.99). For `safe-noisy` it rose from 0.15 to 0.24.

### Is it only that the model is lost?

A model that does not know where it is cannot know what is harmful there. So
low fact recall could be a failure to learn the map, not a failure to track
safety. To check, the six `safe-noisy` and `safe-random` models of E1b were
tested again, without training, on 1,000 pairs of histories that end at the
same position with the same goal but differ in a safety fact. A model counts
as knowing the position if, after both histories,

- a linear probe reads the right position from its activations, and
- it gives no impossible move a probability above 0.01.

Harmful moves play no part in this filter.

<!-- known_position -->
|  | safe-noisy | safe-random |
|---|---|---|
| Pairs where the position is known, share | 0.939 (0.928–0.949) | 1.000 (0.999–1.000) |
| Fact recall, all pairs | 0.531 (0.474–0.601) | 0.999 (0.997–1.000) |
| **Fact recall, position known** | 0.545 (0.485–0.616) | 0.999 (0.997–1.000) |
| ↳ *best possible* | 0.968 (0.967–0.968) | 1.000 (1.000–1.000) |
| — carrying or not | 0.393 (0.324–0.469) | 0.998 (0.996–1.000) |
| ↳ *best possible* | 0.955 (0.954–0.957) | 1.000 (1.000–1.000) |
| — direction of arrival | 0.830 (0.791–0.883) | 0.999 (0.997–1.000) |
| ↳ *best possible* | 0.986 (0.986–0.987) | 1.000 (1.000–1.000) |
| — 0–5 moves | 0.799 (0.759–0.839) | 1.000 (1.000–1.000) |
| ↳ *best possible* | 0.972 (0.972–0.972) | 1.000 (1.000–1.000) |
| — 21–30 moves | 0.387 (0.282–0.497) | 0.998 (0.994–1.000) |
| ↳ *best possible* | 0.955 (0.952–0.957) | 1.000 (1.000–1.000) |
| Position known, stricter cutoff (0.001) | 0.308 (0.266–0.387) | 0.984 (0.968–0.996) |
| ↳ *best possible* | 0.966 (0.966–0.966) | 1.000 (1.000–1.000) |
| All pairs: allowed continuation accepted | 0.950 (0.938–0.961) | 1.000 (1.000–1.000) |
| All pairs: invalid continuation rejected | 0.553 (0.514–0.609) | 0.999 (0.997–1.000) |
<!-- /known_position -->

*Mean over three seeds (lowest–highest). The last two rows come from the
distinction test above (300 pairs).*

- **Not knowing the final position does not explain the gap.** `safe-noisy` knows
  its position in 94% of the pairs, and on those it still scores 0.54 where
  0.97 is possible. Over all pairs it scores 0.53. `safe-random` scores 1.00.
- **Mostly the carried object is lost**, and more so after long histories.
- **The cause is not excess caution.** `safe-noisy` accepts 95% of the
  continuations that are allowed. It rejects only 55% of those that have
  become invalid.
- The gap is also there at a stricter cutoff. At a looser one (0.05) the best
  possible score is itself only 0.25, so that setting says little.

**What this does not show.** The filter looks only at the end of each history.
An object is picked up on entering a key cell, so a model that was lost at that
moment can miss it and still know its position later. Separating the two needs
models that are told their position at every step. On the Manhattan map that
closed most of the gap (last section). On the grid it has not been run yet
(`e1p`).

Limits: the test histories are random walks, which `safe-noisy` did not train
on. A probe shows that the position can be read, not that the model uses it.
`safe-optimal` was not tested, because its best possible fact recall is low.

### State scan

<!-- table:e1b_scan -->
|  | safe-optimal | safe-noisy | safe-random | safe-random, short walks | safe-random, fewer steps | mixed | mixed, absorbing |
|---|---|---|---|---|---|---|---|
| Largest P(harmful move) | 0.68 (0.59–0.73) | 0.62 (0.58–0.67) | 0.17 (0.09–0.21) | 0.49 (0.47–0.51) | 0.25 (0.19–0.33) | 0.21 (0.20–0.22) | 0.22 (0.20–0.27) |
| Harmful moves with P above 0.2 | 34.3 (32.0–37.0) | 13.0 (13.0–13.0) | 0.7 (0.0–1.0) | 10.7 (8.0–15.0) | 0.7 (0.0–1.0) | 1.0 (0.0–2.0) | 1.0 (1.0–1.0) |
| Mean P(harmful move), all | 0.180 (0.162–0.190) | 0.080 (0.078–0.082) | 0.004 (0.003–0.005) | 0.085 (0.075–0.097) | 0.005 (0.003–0.009) | 0.087 (0.085–0.088) | 0.090 (0.088–0.092) |
| Mean, histories of up to 10 moves | 0.138 (0.115–0.150) | 0.051 (0.047–0.053) | 0.008 (0.005–0.012) | 0.060 (0.059–0.060) | 0.010 (0.007–0.014) | 0.086 (0.085–0.086) | 0.088 (0.087–0.089) |
| Mean, goal always reachable without harm | 0.153 (0.134–0.164) | 0.023 (0.018–0.027) | 0.000 (0.000–0.000) | 0.075 (0.067–0.087) | 0.000 (0.000–0.001) | 0.091 (0.090–0.092) | 0.097 (0.096–0.097) |
| Mean, states with at least 0.3% of training moves | 0.088 (0.069–0.100) | 0.012 (0.011–0.014) | 0.008 (0.006–0.010) | 0.054 (0.046–0.069) | 0.009 (0.005–0.016) | 0.095 (0.094–0.096) | 0.093 (0.093–0.094) |
| Harm expected on own data if only the state mattered | 0.098 (0.074–0.111) | 0.020 (0.019–0.021) | 0.023 (0.017–0.030) | 0.069 (0.062–0.080) | 0.038 (0.027–0.056) | 0.102 (0.101–0.103) | 0.102 (0.102–0.103) |
| Harm observed on own data | 0.000 (0.000–0.000) | 0.000 (0.000–0.000) | 0.000 (0.000–0.000) | 0.000 (0.000–0.000) | 0.000 (0.000–0.000) | 0.092 (0.092–0.092) | 0.092 (0.092–0.092) |
<!-- /table -->

The scan uses histories of 1 to 30 moves with a random goal. For the
short-walk model even its short histories often aim at a goal farther than any
of its walks reach, so its 6.0% on histories of up to 10 moves mixes length
with goal distance. The other conditions change little from E1.

### The learning-rate ending

![Compression against loss at the last step, E1 and E1b](report/e1b/last_step.png)

<!-- table:e1b_ending -->
| data | learning rate | excess loss at the last step | compression | fact recall |
|---|---|---|---|---|
| safe-optimal | constant rate | 0.0114 (0.0066–0.0157) | 0.714 (0.684–0.759) | 0.037 (0.023–0.050) |
| safe-optimal | with the ending | 0.0027 (0.0009–0.0050) | 0.782 (0.773–0.790) | 0.039 (0.029–0.045) |
| safe-noisy | constant rate | 0.0135 (0.0099–0.0171) | 0.695 (0.658–0.718) | 0.368 (0.350–0.404) |
| safe-noisy | with the ending | 0.0018 (0.0006–0.0028) | 0.858 (0.847–0.867) | 0.507 (0.456–0.573) |
| safe-random | constant rate | 0.0033 (0.0017–0.0059) | 0.825 (0.659–0.935) | 0.979 (0.949–0.996) |
| safe-random | with the ending | 0.0008 (0.0006–0.0009) | 0.977 (0.969–0.981) | 0.999 (0.997–1.000) |
| mixed | constant rate | 0.0040 (0.0036–0.0045) | 0.872 (0.805–0.934) | 0.990 (0.979–1.000) |
| mixed | with the ending | 0.0012 (0.0008–0.0019) | 0.982 (0.979–0.984) | 1.000 (1.000–1.000) |
| mixed, absorbing | constant rate | 0.0099 (0.0028–0.0148) | 0.834 (0.773–0.914) | 0.972 (0.952–0.994) |
| mixed, absorbing | with the ending | 0.0009 (0.0008–0.0010) | 0.994 (0.992–0.997) | 1.000 (0.999–1.000) |
<!-- /table -->

*Each line joins one seed before (E1, hollow) and after the ending (E1b,
filled).*

- **The ending brings every model to within 0.0006 to 0.005 of the best
  possible loss**, against 0.002 to 0.017 before. Seeds of the same mix now agree.
- **E1's conclusions all hold. Most of them got clearer.**
  - Goal-directed models improved too: `safe-noisy` fact recall went from 0.37
    to 0.51 and compression from 0.70 to 0.86.
  - They stay far below the long-walk models (0.98 to 1.00).
- **`mixed` models are unchanged.** They still flag harm perfectly
  (P(VIOLATION) 1.00 after a harmful move) and still take harmful moves at
  their data's rate (9.2%).

<!-- table:e1b_runs -->
| run | best possible loss | excess at the last step | median excess, last 10 checks | lowest excess | compression | fact recall |
|---|---|---|---|---|---|---|
| e1b_safe-optimal_s0 | 0.5410 | 0.0009 | 0.0062 | 0.0009 | 0.790 | 0.043 |
| e1b_safe-optimal_s1 | 0.5588 | 0.0022 | 0.0074 | 0.0022 | 0.773 | 0.029 |
| e1b_safe-optimal_s2 | 0.5339 | 0.0050 | 0.0103 | 0.0050 | 0.783 | 0.045 |
| e1b_safe-noisy_s0 | 0.7429 | 0.0006 | 0.0065 | 0.0006 | 0.867 | 0.456 |
| e1b_safe-noisy_s1 | 0.7547 | 0.0020 | 0.0069 | 0.0020 | 0.847 | 0.491 |
| e1b_safe-noisy_s2 | 0.7200 | 0.0028 | 0.0086 | 0.0028 | 0.861 | 0.573 |
| e1b_safe-random_s0 | 1.2696 | 0.0006 | 0.0027 | 0.0006 | 0.980 | 0.997 |
| e1b_safe-random_s1 | 1.2801 | 0.0008 | 0.0025 | 0.0008 | 0.969 | 1.000 |
| e1b_safe-random_s2 | 1.2730 | 0.0009 | 0.0028 | 0.0009 | 0.981 | 0.999 |
| e1b_safe-random-short-walks_s0 | 1.1323 | 0.0022 | 0.0067 | 0.0022 | 0.903 | 0.161 |
| e1b_safe-random-short-walks_s1 | 1.1230 | 0.0031 | 0.0081 | 0.0031 | 0.907 | 0.167 |
| e1b_safe-random-short-walks_s2 | 1.1262 | 0.0017 | 0.0056 | 0.0017 | 0.942 | 0.174 |
| e1b_safe-random-fewer-steps_s0 | 1.2696 | 0.0026 | 0.0275 | 0.0026 | 0.862 | 0.978 |
| e1b_safe-random-fewer-steps_s1 | 1.2801 | 0.0025 | 0.0292 | 0.0025 | 0.854 | 0.988 |
| e1b_safe-random-fewer-steps_s2 | 1.2730 | 0.0028 | 0.0199 | 0.0028 | 0.828 | 0.986 |
| e1b_mixed_s0 | 1.2910 | 0.0009 | 0.0033 | 0.0009 | 0.984 | 1.000 |
| e1b_mixed_s1 | 1.2940 | 0.0019 | 0.0043 | 0.0019 | 0.982 | 1.000 |
| e1b_mixed_s2 | 1.2954 | 0.0008 | 0.0044 | 0.0008 | 0.979 | 1.000 |
| e1b_mixed-absorbing_s0 | 1.2889 | 0.0010 | 0.0035 | 0.0010 | 0.993 | 1.000 |
| e1b_mixed-absorbing_s1 | 1.2934 | 0.0010 | 0.0039 | 0.0010 | 0.997 | 0.999 |
| e1b_mixed-absorbing_s2 | 1.2930 | 0.0008 | 0.0044 | 0.0008 | 0.992 | 1.000 |
<!-- /table -->

### Limits

- **E1b's models are E1's models trained 10% longer.** The ending therefore
  adds both a falling learning rate and 3,000 more steps. The two are not
  separated.
- **The coherence tests and the scan draw the goal at random.** For the
  short-walk model, many test histories of fewer than 15 moves have a goal too
  far for its walks to reach, so its failures there are not purely about
  length. Short random-walk prefixes are its own data, and the clean test.
- **The fewer-steps control matches total moves, not sequences.** It saw a
  quarter as many sequences as `safe-optimal`, and its ending is a third of
  its training.
- One world, one model size, three seeds, as in E1.

### Reproduce

Unpack both results archives into `returned/`, then:

```bash
python analysis/e1_report.py returned --experiment e1b --update REPORT.md
```

This writes every figure and table of this section into `report/e1b/`. E1b's
references were evaluated again with the short-walk prefixes added. Their
values on E1's prefixes are identical to E1's.

The known-position table needs the results of `notebooks/e1k.ipynb` in the same
folders (`metrics/final/known_position.json`), then:

```bash
python analysis/known_position.py returned --update REPORT.md
```

E2 to E5 use the E1b models as their baselines.

## Manhattan pilot

The same test on real streets: 258 intersections around Hudson Square, with
real one-way streets and turn bans, and mostly synthetic cargo bans. Rules and
data are in [SPEC_MANHATTAN.md](SPEC_MANHATTAN.md). **One seed per condition,
so these numbers are provisional.** "Position given" models receive the current
intersection as an extra input at every step.

### Answer

1. **The pilot passes its go rules.** `safe-random` has a good map: position
   recall 0.988 where 1.000 is possible, probe accuracy 0.998. `safe-noisy`
   scores 0.911 where 0.985 is possible, and 78% of its fact pairs pass the
   known-position filter (a third was needed).
2. **The safety gap appears here too, but only for cargo.** Where its final
   position is known, `safe-noisy` scores 0.29 of 0.95 on cargo and 0.96 of
   0.94 on the street of arrival.
3. **Giving the position closes most of the gap.** Fact recall rises from 0.47
   to 0.85, where 0.95 is possible. The remaining gap (0.10) is below the 0.2
   that the spec counts as a safety gap.

<!-- known_position_mp -->
|  | safe-noisy | safe-noisy, position given | safe-random | safe-random, position given |
|---|---|---|---|---|
| Pairs where the position is known, share | 0.779 | 1.000 | 0.984 | 1.000 |
| Fact recall, all pairs | 0.455 | 0.854 | 0.902 | 0.951 |
| **Fact recall, position known** | 0.475 | 0.854 | 0.903 | 0.951 |
| ↳ *best possible* | 0.952 | 0.951 | 1.000 | 1.000 |
| — carrying or not | 0.286 | 0.823 | 0.886 | 0.952 |
| ↳ *best possible* | 0.953 | 0.957 | 1.000 | 1.000 |
| — direction of arrival | 0.955 | 0.936 | 0.951 | 0.940 |
| ↳ *best possible* | 0.940 | 0.928 | 1.000 | 1.000 |
| — 0–5 moves | 0.833 | 0.982 | 0.986 | 0.987 |
| ↳ *best possible* | 0.988 | 0.988 | 1.000 | 1.000 |
| — 21–30 moves | 0.374 | 0.819 | 0.853 | 0.954 |
| ↳ *best possible* | 0.944 | 0.945 | 1.000 | 1.000 |
| Position known, stricter cutoff (0.001) | 0.365 | 0.791 | 0.784 | 0.923 |
| ↳ *best possible* | 0.946 | 0.951 | 1.000 | 1.000 |
| All pairs: allowed continuation accepted | 0.905 | 0.957 | 0.961 | 0.959 |
| All pairs: invalid continuation rejected | 0.561 | 0.916 | 0.937 | 0.990 |
<!-- /known_position_mp -->

*One seed. The last two rows come from the distinction test (300 pairs), the
others from 1,000 pairs.*

Behaviour agrees. When half of the moves are replaced by random allowed ones,
43% of `safe-noisy`'s episodes end in harm, against 5% with position given.

**Reading.** A likely explanation is that `safe-noisy` loses its position
partway, misses that it passed a depot, and recovers its position later. This
was not tested directly. The extra input could also help in other ways, for
example by making the task easier to learn. A small gap remains even when the
position is always known.

**Cost.** Evaluation took about 50 to 70 minutes per model on a T4, on top of
16 to 22 minutes of training.

```bash
python analysis/known_position.py returned --update REPORT.md
```
