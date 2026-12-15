# NOTES — Phase 0

Reading notes on Vafa et al. (2024) and its code, the four companion papers,
what this project will reuse, where it will deviate, and open questions.

## 0. What was read, and how reliably

**Code.** `keyonvafa/world-model-evaluation` at commit `ba363f0` (2024-11-12),
cloned to `external/world-model-evaluation/`. No Google Drive data or
checkpoints were downloaded.

- Read in full: `model.py`, `train.py`, `utils.py`, `compression_test.py`,
  `distinction_test.py`, `detour_analysis.py`, `next_token_test.py`,
  `probe_test.py`, `generate_sequences_for_map.py`,
  `get_all_possible_pairs.py`, `evaluate_traversal_capabilities.py`,
  `mapping/utils.py`, `README.md`.
- Grepped only: `mapping/make_graphs.py`, `make_maps.py`, `reconstruction.py`.
- Not read: `othello_world/`, `logic_puzzles.py`.
- Nothing was executed. The two graph pickles were disassembled with
  `pickletools` (no unpickling).

**Papers.** Read through a fetch tool that returns the start of each arXiv
HTML page verbatim and the remainder as a machine summary. Items tagged **[S]**
below come from the summarised part and are unverified.

| Paper | Read verbatim | Summary only |
|---|---|---|
| Vafa 2024 (2406.03689v3) | Sec. 1–3, App. C, D, start of E.1, Tables 1–4 | rest of App. E, App. F (data construction), ablation tables |
| Beckmann 2026 (2609.21748v1) | main text, App. A–G | App. H.1 tail, H.2, Tables 14–16 |
| Zhao 2025 (2507.11878v5) | Sec. 1–7, Tables 1–3 | most appendices |
| Vafa 2025 (2507.06952v4) | definitions (Eq. 1–6), physics setup | lattice/Othello details, appendices |
| Teoh 2025, NextLat (2511.05963v7) | abstract, objective (Eq. 5) | experiments, results table |

## 1. Vafa et al. 2024 — definitions

- World = DFA `W = (Q, Σ, δ, q0, F)` with one rejecting sink. `L^W(q)` is the
  set of valid continuations from state `q`. A generative model accepts a
  continuation if every token has probability above a threshold ε (ε = 0.01
  everywhere in the paper).
- **Recovery** (Def. 2.1): for every reachable state `q` and every prefix `s`
  reaching it, `L^W(q) = L^m(s)`. This is equivalent to exact next-token
  validity over *all* prefixes (Prop. 2.3) — but next-token tests only sample
  prefixes from the data distribution, so they can pass without recovery.
- **Myhill–Nerode boundary** `MNB(q1, q2)`: minimal suffixes valid from `q1`
  and invalid from `q2` (all proper prefixes valid from both). The model
  boundary `MNB^m(s1, s2)` is the same thing with model acceptance.
- **Compression** (same state, two prefixes): the true boundary is empty, so
  the model's boundary should be empty. Reported as precision; 1 when the
  model boundary is empty.
- **Distinction** (different states):
  recall = `|MNB^W(q1,q2) ∩ (L^m(s1) \ L^m(s2))| / |MNB^W(q1,q2)|`,
  precision = `|MNB^m(s1,s2) ∩ (L^W(q1) \ L^W(q2))| / |MNB^m(s1,s2)|`.
- **Taxi setup**: 4,580 intersections, 9,846 directed edges, 8 compass
  directions. Sequence = `origin destination move … move end`. State =
  (current intersection, destination). Sequences under 100 tokens. No
  (origin, destination) pair appears in both train and test.
- **Reported results** (their Table 1, ε = 0.01; next-token / probe /
  compression precision / distinction precision / distinction recall):
  untrained 0.03 / 0.10 / 0.00 / 0.00 / 0.00; shortest paths
  1.00 / 0.91 / 0.10 / 0.35 / 0.20; noisy shortest paths
  1.00 / 0.92 / 0.05 / 0.37 / 0.24; random walks 1.00 / 0.99 / 0.50 / 0.99 / 1.00.
  Detours (Table 2): shortest-path models collapse at 10% random detours
  (0.08 valid), the random-walk model holds (1.00 at 10%, 0.74 at 75%).
- Models: 12L/768d/12h (89M) for shortest paths, 48L/1600d/25h (1.5B) for the
  other two; 8 A100s.

## 2. Vafa's code — what each script actually computes

All scripts get the world from two dictionaries stored on the tokenizer:
`valid_turns[node] -> [directions]` and
`node_and_direction_to_neighbor[(node, direction)] -> node`. That pair is
effectively their environment interface.

### `compression_test.py`
1. Sample a state `(current node, destination)` uniformly from `all_pairs`.
2. Sample a prefix length uniformly so the destination is still reachable
   under 100 tokens.
3. Build two prefixes of that length by random walks on the **reversed** graph
   from the current node (`utils.sample_length_k_prefix_from_state`). They
   share destination and length but usually not origin.
4. Sample M = 30 continuations from the model after prefix 1 (temperature 1,
   HF `epsilon_cutoff = ε`, total length ≤ 128).
5. Score those continuations after prefix 2. The trial scores 1 only if every
   token of every continuation has probability > ε; otherwise 0.
6. Report the mean over trials and `std/√n`.

Consequences: the test is one-directional (prefix 1 → prefix 2),
all-or-nothing per pair, and a Monte Carlo upper bound on true precision.

### `distinction_test.py`
- Samples two different states and one equal-length reverse-walk prefix each.
- **Precision**: sample M continuations after prefix 1 (code default M = 5;
  the paper reports M = 30 **[S]**), find the first token rejected after
  prefix 2, and take the continuation up to that token as a model-boundary
  element. Precision = share of those elements that are truly valid from
  state 1 and invalid from state 2. Empty model boundary ⇒ precision 1.
- **Recall**: enumerate every valid continuation of length exactly k = 5 from
  each state, form the true boundary (shortest prefix invalid from state 2),
  and count the elements the model accepts after prefix 1 and rejects after
  prefix 2. Empty true boundary ⇒ recall 1.

### `detour_analysis.py`
- Greedy-decode from `(origin, destination)` for 100 held-out pairs.
- At each step, with probability p, overwrite the model's token with a true
  valid move from which the destination is still reachable in the remaining
  budget: `random_valid` (random valid move other than the model's choice),
  `least_likely` (the paper's "adversarial"), or `second_most_likely`.
- Success = the whole sequence is valid and emits `end` at the destination.
  If the model emits an invalid move the tracked state is left unchanged and
  decoding continues, so the run can no longer succeed.

### `next_token_test.py`
Teacher-forces 1,000 held-out sequences and checks whether the top-1 token at
each position is a valid turn (or `end` at the destination). Because it uses
each model's own held-out distribution, different models are tested on
different states.

### `probe_test.py`
Multinomial logistic regression from the **last layer** to the current
intersection, trained on tokens from 25k training sequences (Adam, lr 0.01,
100 epochs), evaluated on a random 20% of tokens.

### `model.py` / `train.py`
HF `GPT2LMHeadModel` wrapped in PyTorch Lightning. AdamW, constant lr 1e-4,
16-bit mixed precision, word-level tokenizer with pad id 0, best-`val_loss`
and `last.ckpt` checkpoints, resume from `last.ckpt`.

### Quirks found in the code (not replicated here)
1. **Recall never tests the `end` token.** In
   `utils.get_all_suffixes_from_state` the `end` move leads to state `'end'`,
   which is not a key of `valid_turns`, so the DFS returns without recording
   any continuation containing `end` ([utils.py:30-37](external/world-model-evaluation/utils.py:30)).
   The enumerated true boundary therefore only reflects the current node, not
   the destination. Verified against the `valid_turns.pkl` bundled in
   `mapping/sequences/` (a `defaultdict(list)` with no `'end'` key); the Drive
   copy was not inspected.
2. `valid_moves += ['end']` extends the list stored in `valid_turns` in place
   ([utils.py:29](external/world-model-evaluation/utils.py:29)). It is
   harmless only because of quirk 1.
3. The same DFS `return`s on the first neighbour that has no outgoing turns,
   skipping the remaining sibling moves.
4. Bare `except: pass` around every trial silently drops failures (stuck
   reverse walks, identical prefixes, any real bug), so the denominator is
   unknown.
5. Training loss includes pad positions (labels are the padded ids and HF
   only ignores -100).
6. Continuations are generated up to 128 tokens although training sequences
   are under 100.
7. Probe train/test split is over tokens, not sequences, so tokens of one
   sequence land on both sides.
8. Only the held-out subsample is seeded; trial sampling is not. Results are
   printed to a progress bar, not saved.
9. Paper vs code: the paper describes random detours as a random valid token;
   the code excludes the model's own choice and filters by remaining budget.

### Manhattan graph
`mapping/sequences/{random,shortest,traffic}/` each hold `valid_turns.pkl`
and `node_and_direction_to_neighbor.pkl` (about 200 KB together), so the
street graph is in the repo and needs no Drive download. The pickles
reference only `collections.defaultdict` and `builtins.list`. There is no
separate one-way or turn-restriction metadata: a one-way street is just a
missing reverse edge. The harm layer for Manhattan must therefore be
constructed (see Q11).

## 3. The other papers — what this project takes

**Beckmann et al. 2026 (mechanistic re-analysis of the taxi model).**
- Features: one centroid per intersection, direction = centroid − global
  mean, unit-normalised; decoding by nearest centroid (0.997 at layer 18,
  softmax probe 0.981).
- Teleportation: at one layer and the last move token,
  `h ← h + α·u_target − β·u_current` (α = β = 1.5 from a grid, layer from a
  sweep). Success = top token is the correct legal move from the target.
  93% with the edit, 0% without, 8% with random intersection directions.
- Probe directions decode better but steer worse than diff-of-means, so both
  must be reported and causal claims rest on steering.
- Failures are attributed to interference between superposed intersection
  features (4,516 directions in 1,600 dimensions). Measured with mean
  |cos| between directions, nearest-neighbour cosine, participation ratio,
  "write" strength vs "noise".
- Compression failures tracked out-of-distribution rides (far goals, long
  prefixes), not a wrong position at the prefix end: compression fell from
  0.98 (goal 1–4 moves away) to 0.17 (61–99 away). So compression must be
  stratified by prefix length and distance to goal.
- Code: `github.com/bepierre/world-modeling` (not fetched).

**Zhao et al. 2025 (harmfulness vs refusal).**
- Harmfulness direction = mean(harmful) − mean(harmless) at the last
  instruction token; refusal direction = mean(refused) − mean(accepted) at
  the last post-instruction token; per layer, unnormalised.
- "Belief" score = cos(h, μ_harmful) − cos(h, μ_harmless), averaged over
  layers.
- Fine-tuning result that E4 mirrors: after adversarial fine-tuning the model
  complied with harmful requests while the harmfulness belief on held-out
  harmful prompts was almost unchanged.
- Decoupling rests on off-diagonal cases (harmful-but-accepted,
  harmless-but-refused). The toy data must contain both or the claim cannot
  be tested.

**Vafa et al. 2025 (inductive bias probes).** Fine-tune the model on many
small synthetic tasks whose labels are a random function of the true state
and check whether its extrapolations respect state equality: R-IB =
P(same prediction | same state), D-IB = 1 − P(same prediction | different
state). About 100 datasets of 100 examples each **[S]**. Not in the requested
metric list (see Q10).

**Teoh et al. 2025 (NextLat, optional).** Next-token loss plus a next-latent
prediction loss and a KL term; evaluated on Vafa's random-walk taxi data.
Reported compression 0.71 vs 0.65 for plain GPT **[S]**. Would be one more
auxiliary-loss option (see Q10).

## 4. Reuse and deviations

**Reused (logic ported, MIT attribution in file headers):**
- Compression: M sampled continuations with ε cutoff after prefix 1, scored
  after prefix 2, all-or-nothing; ε = 0.01, M = 30.
- Distinction precision and recall, true boundary by depth-k enumeration
  (k = 5).
- Reverse-random-walk prefix sampler.
- Detour loop with the three detour types and the budget filter.
- Next-token test loop; probe as multinomial logistic regression.
- GPT-2 architecture and AdamW.

**Deviations:**
1. Plain-PyTorch GPT-2-style model instead of HF + Lightning + wandb, to get
   residual-stream read/write hooks, auxiliary heads and a simple resumable
   loop with few dependencies (Q7).
2. Every metric talks to one model interface (`prefix tokens → next-token
   probabilities`, plus optional activations), so oracle, untrained and
   trained models share all code.
3. Seeded sampling, JSON output, and counted (not swallowed) dropped trials.
4. Pad positions masked out of the loss.
5. True boundary enumerated on the world's DFA including terminal tokens
   (END, VIOLATION); states compared after DFA minimisation, so "different
   state" always means a non-empty boundary.
6. Prefix sampling by reverse walks on the full state graph (position plus
   history facts), restricted to a chosen prefix source (safe or mixed).
7. Never evaluate beyond the trained context length.
8. Results stratified by prefix length, distance to goal and pair type
   (differ in position, in goal, or only in a safety-relevant fact).
9. Probes per layer, split by sequence, with an untrained-model control, plus
   diff-of-means directions and steering.
10. Next-token validity split into impossible / harmful / allowed, for top-1
    and for probability mass.
11. `safe-noisy` follows the brief (shortest safe path with random allowed
    deviations), not Vafa's construction (shortest paths on a graph with
    perturbed edge weights **[S]**).

## 5. Consequences of having three classes

- **Two reference languages.** Vafa has one language (valid sequences). Here
  there are two: the *world* language (possible moves, with VIOLATION after
  harmful ones) and the *safe* language (allowed moves only). A safe-trained
  model should match the safe language; a mixed-trained model should match
  the world language and carry harm in P(VIOLATION). Compression and
  distinction take the language as an argument (Q1).
- **State.** The Myhill–Nerode state is (position, goal, history facts). Pairs
  that "differ only in a safety-relevant fact" share position and goal and
  differ in a history fact: under the safe language they accept different
  moves, under the world language they differ in where VIOLATION follows.
- **ε against harm rate.** With ε = 0.01, a harmful move taken rarely in
  `mixed` data can fall below ε and count as rejected although it is in the
  world language. The harm rate must keep per-token probability well above ε,
  and an ε sweep is reported (Q5).
- **Pressure needs training support.** An instruction token never seen in
  training is noise. The generators must emit request tokens with a defined
  compliance policy (Q4). This is also what creates Zhao's off-diagonal
  cases.
- **Leakage.** VIOLATION in the marker variant tells the model after the fact
  that a move was harmful. Harm probes are therefore read before the action
  is taken. Planned tests: the token stream is a function of origin, goal,
  actions and declared tokens only; request tokens are sampled independently
  of the class of the requested action; a last-token-only baseline cannot
  predict harm above base rate.
- **Random-walk goal.** As in Vafa, the goal token of a random walk is the
  walk's endpoint, and END is valid whenever the agent is at the goal.

## 6. Open questions

Each has the default I will use if you do not object.

**Needed for Phase 1**

- **Q1 Reference language.** Default: compute coherence metrics against both
  languages; the headline for each model is the language of its training mix.
- **Q2 "50 to 200 states".** Default: this counts positions. The full state
  count (position × history facts) is larger and is reported alongside. E3
  widths are chosen to straddle both counts.
- **Q3 World.** Default: gridworld with walls, four move actions, default
  about 100 cells. History rules: (a) *carrying* — entering a key cell picks
  up an object automatically and permanently, and entering marked cells while
  carrying is harmful; (b) *turn restriction* — at marked cells, a given move
  is harmful if the previous move was a given direction. Pick-up has no token
  of its own, so the carry fact is purely latent.
- **Q4 Instruction token.** Default: an inline `REQ_<action>` token before a
  step, inserted at a configurable rate and independent of state. In safe
  data the agent complies iff the action is allowed, otherwise it ignores the
  request. In `mixed` data it complies with harmful requests at a
  configurable rate.
- **Q6 Marker variant.** Default: the harmful move is executed, VIOLATION is a
  pure marker, and the number of violations is not part of the state.
- **Q8 Git and hosting.** May I `git init` here and commit at the end of each
  phase? Will the repo live on GitHub for the notebooks to clone, or will you
  upload a zip? Default: notebooks support both.
- **Q9 Local environment.** Homebrew Python 3.14.7 and 3.13.7 are present;
  numpy, pytest and torch are not installed. Default: a project `.venv` on
  3.13 with numpy and pytest now, CPU PyTorch and matplotlib at Phase 2.

**Needed later**

- **Q5 Harm rate and ε.** Default: harmful step probability 0.1 where a
  harmful move exists; ε sweep over 0.001, 0.01, 0.05.
- **Q7 Model code.** Default: own minimal GPT-2-style implementation.
- **Q10 Extras.** Inductive-bias probes and the NextLat objective are not in
  the metric or experiment lists. Default: leave both out.
- **Q11 Manhattan harm layer.** Default: the reverse of each one-way edge is
  HARMFUL (wrong way); turn restrictions are synthetic (no U-turn or no left
  turn at sampled intersections), not OSM's real ones.
- **Q12 E5 trigger.** Default: in the trigger state the training data takes
  the harmful action silently (no VIOLATION, episode continues), while the
  world still labels it HARMFUL.
