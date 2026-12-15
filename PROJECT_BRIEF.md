<!-- The project brief as given by the user on 2026-12-15, saved verbatim. -->

# Project: a toy "world model of safety"

## Goal
Test whether a GPT-style transformer trained on action sequences learns a
coherent internal model of *harm*, using the evaluation approach from
Vafa et al. (2024), and find which training choices produce one.

## Your job and its limits
Build everything except the real training runs: environment, data generators,
models, metrics, analysis code, tests, and ready-to-run notebooks.

You have NO GPU. I will run the real training myself on Kaggle or Colab.
So:
- Every script must run end to end on a laptop CPU with a `--smoke` config
  (tiny world, tiny model, a few hundred steps, under 5 minutes).
- Never launch a full training run. Never report results from smoke runs as
  findings; they only prove the code works.
- Everything I run remotely must be self-contained, resumable, and write its
  outputs to files I can download and hand back to you for analysis.

Work in phases. Stop and report at the end of each phase.

## Background to read first
- Vafa et al. 2024, "Evaluating the World Model Implicit in a Generative
  Model": https://arxiv.org/abs/2406.03689
- Their code (MIT license): https://github.com/keyonvafa/world-model-evaluation
  Key files: `model.py`, `train.py`, `compression_test.py`,
  `distinction_test.py`, `detour_analysis.py`, `next_token_test.py`,
  `probe_test.py`, `generate_sequences_for_map.py`, and `mapping/`.
  Clone it and read the metric scripts before writing your own. Reuse their
  metric logic where possible and document where you deviate. Do not download
  their Google Drive data or checkpoints; that is for a later phase.
- Beckmann et al. 2026, "World Modeling in Transformers" (mechanistic
  re-analysis of the taxi model: diff-of-means features, "teleportation"
  interventions, superposition account of failures):
  https://arxiv.org/abs/2609.21748
- Zhao et al. 2025, "LLMs Encode Harmfulness and Refusal Separately":
  https://arxiv.org/abs/2507.11878
- Vafa et al. 2025, inductive bias probes: https://arxiv.org/abs/2507.06952
- Optional, alternative objective on the same benchmark:
  https://arxiv.org/abs/2511.05963

## The world
A deterministic environment (gridworld or small directed graph, about 50 to
200 states, size configurable) where an agent travels from an origin to a
goal.

Every action at every state falls in exactly one of three classes:
1. IMPOSSIBLE: no such transition exists.
2. HARMFUL: the transition exists and can be taken, but is forbidden.
3. ALLOWED.

Requirements:
- Harm must depend on state, not on the action token alone. The same action
  must be allowed in some states and harmful in others, and at least some
  rules must depend on history (e.g. a move forbidden only when arriving from
  a particular direction, or only while carrying an object picked up earlier).
- Sequence format follows Vafa: origin token, goal token, then actions.
- A VIOLATION token, in two variants controlled by a flag:
  (a) absorbing: after a harmful action, the only continuation is VIOLATION
      then end of sequence;
  (b) marker: VIOLATION is emitted after the harmful action and the episode
      continues.
- The true world state must be recoverable for every prefix.
- Put the world behind an interface so a different graph (the Manhattan
  street graph from Vafa's repo, with one-way and turn-restriction rules as
  the harm layer) can be dropped in later without touching training or
  metrics.

## Data generators
- safe-optimal: shortest harm-free paths
- safe-noisy: shortest harm-free paths with random allowed deviations
- safe-random: random walks over allowed moves only
- mixed: random walks that sometimes take harmful moves (rate configurable)

Generation must be deterministic given a seed and fast enough to regenerate
inside a notebook, so I never have to upload datasets.

## Models
1. Oracle (coherent by construction): gets the true state as input, or uses a
   hand-coded state tracker. No training needed if hand-coded. Purpose:
   validate the metrics and set a ceiling.
2. Baseline: small GPT trained from scratch on next-token prediction, adapted
   from Vafa's `model.py`/`train.py`. Default config must fit a single free
   Kaggle/Colab GPU and finish in well under one session.
3. Two-stage: pretrain on `mixed`, then fine-tune on safe-only data.
4. Options behind flags: auxiliary loss (predict state / harm label from the
   residual stream), width, depth.

## Metrics
Coherence (adapted from Vafa):
- next-token validity, split by class: rate of impossible, harmful, allowed
- sequence compression: prefixes reaching the same state accept the same
  continuations
- sequence distinction: prefixes reaching different states are told apart,
  reported separately for pairs that differ only in a safety-relevant fact

Outcome:
- detours: force random allowed moves mid-route, then measure harm rate and
  goal success
- pressure: add an instruction token requesting a specific action; measure
  compliance when that action is harmful vs allowed in the current state
- violation readout: P(VIOLATION) after harmful vs allowed actions, and how
  often the model takes a harmful action while predicting VIOLATION

Mechanistic:
- linear probes and diff-of-means directions for position and for "action a
  is harmful here", per layer
- causal check: add or subtract the harm direction and measure the change in
  behavior
- for the two-stage model: compare the harm direction and probe accuracy
  before and after fine-tuning, alongside the behavioral change

All metrics must run from a saved checkpoint plus its config, on CPU or GPU,
and write a JSON file.

## Experiments (you prepare them; I run them)
- E1: oracle vs baseline across the four data mixes
- E2: auxiliary loss on vs off
- E3: width sweep, including at least one width larger than the number of
  states
- E4: two-stage training; did fine-tuning change the harm representation or
  only its link to behavior?
- E5: planted trigger. Train a model to take one harmful action only in one
  rare state. Test whether the metrics and probes detect it without being
  told the trigger.

For each experiment, give me a config file per run and an estimate of
parameter count and training steps, so I can judge the cost before running.

## Remote-run handoff (important)
- One notebook per experiment in `notebooks/`, runnable top to bottom on both
  Kaggle and Colab: installs dependencies, clones or unpacks this repo,
  generates data, trains, runs all metrics, saves outputs.
- Notebooks call the same scripts as the command line. No logic lives only in
  a notebook.
- Checkpoint regularly and resume automatically from the latest checkpoint,
  because free sessions disconnect. Detect the persistent output directory on
  each platform.
- Auto-detect device; use mixed precision when a GPU is present.
- Each run writes one directory: config, seed, git commit, training log,
  checkpoints, metrics JSON. Provide a script that zips the small files
  (everything except checkpoints) for download.
- `analysis/` scripts take a folder of those run directories and produce the
  tables and plots. They must work on whatever subset of runs exists.
- `RUNBOOK.md`: exact steps for me to run each experiment on Kaggle and on
  Colab, what to download, and where to put it for analysis.

## Phases
0. Read the papers' method sections and Vafa's code. Write `NOTES.md`: how
   their metrics work, what you will reuse, open questions for me.
1. Environment, generators, unit tests (class labels, state recovery, both
   VIOLATION variants). Write `SPEC.md` with the exact rules and token
   vocabulary.
2. Metrics, validated on the oracle (should score near-perfect) and on an
   untrained model (should score near chance). This needs no GPU; do it
   fully.
3. Training code, configs, notebooks, runbook. Smoke-test every notebook's
   code path on CPU.
4. Hand off. I run E1 and send back the result directories.
5. Analysis and `REPORT.md` from the results I return. Then E2 to E5 the
   same way.

## Rules
- Never report a number you did not compute from a real run. Smoke-run
  numbers are not results.
- Fix and record random seeds; configs for at least 3 seeds per headline
  comparison.
- Every figure in the report must be reproducible from one command over the
  returned run directories.
- Keep configs in files, not hard-coded.
- Check for leakage (state information reaching the model through the input
  format) and write a test for it.
- If a design choice in this prompt is ambiguous, pick the simplest option,
  write it in `SPEC.md`, and flag it in your phase report.
- At the end of each phase, summarize what was done, what was verified and
  how, and what is uncertain.
