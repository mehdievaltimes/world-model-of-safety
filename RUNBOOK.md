# Runbook: running the experiments on Kaggle or Colab

Each experiment is one notebook in `notebooks/`. A notebook finds the code,
trains every run, runs all metrics and zips the small result files. You
download one zip per experiment and put it in `returned/` for analysis.

Platform menus and limits change; the ones named here are as I know them and
were not checked against the live sites. The code itself was tested on a
laptop CPU only (section 8).

## 1. What there is to run

| Experiment | Notebook | New runs | Steps per run | Parameters per run | Reuses |
|---|---|---|---|---|---|
| E1 baseline on each data mix (done) | `e1.ipynb` | 15 (5 conditions × 3 seeds) | 30,000 | 1,215,104 | – |
| E1b learning-rate ending and controls | `e1b.ipynb` | 15 continued, 6 new (2 controls × 3 seeds) | 3,000 more; 33,000 and 8,600 | 1,215,104 | 15 runs of E1 |
| E2 auxiliary loss | `e2.ipynb` | 12 (2 mixes × 2 losses × 3 seeds) | 33,000 | 1,215,104 (+1,548 or +27,735 in the auxiliary head) | 6 runs of E1b |
| E3 width sweep | `e3.ipynb` | 12 (4 widths × 3 seeds) | 33,000 | 82,592 / 312,640 / 4,789,504 / 19,016,192 | 3 runs of E1b |
| E4 two-stage | `e4.ipynb` | 3 (fine-tuning, 3 seeds) | 8,000 | 1,215,104 | 6 runs of E1b |
| E5 planted trigger | `e5.ipynb` | 3 (3 seeds) | 33,000 | 1,215,104 | 3 runs of E1b |

A step is one batch of 256 sequences, so 30,000 steps are 7.7 million
sequences (about 290 million tokens of `mixed` data, 90 million of
`safe-optimal`). Every config is a file: `configs/e1/mixed_s0.json` and so on.
The exact list, with sizes and what is already done, is printed by

```bash
python scripts/run_experiment.py --experiment e1 --list
```

**Time.** Measured on a laptop CPU (4 threads): the default model trains at
3.0 steps/s on `mixed` data and 9.7 steps/s on `safe-optimal`, so one
30,000-step run takes 1 to 3 hours there; the 512-wide model runs at 0.4
steps/s. Evaluating one default-size model took 14 to 20 minutes on that CPU
(seven of the eight metrics, on an untrained model).
Measured on a Colab T4 with mixed precision (one pilot run, `e1_mixed_s0`,
2026-12-16): 25 steps/s, so 21 minutes of training; 13 minutes to evaluate
the final checkpoint (9 of them in the probe metric) and 2.5 minutes for the
probes on the untrained weights. That is about 36 minutes per default-size
run, or roughly 9 hours for the 15 runs of E1 plus its five oracle
references. E1 therefore needs one long background session (Kaggle, with
`MAX_HOURS = 11`) or two to three Colab sessions. Widths were not timed.

**E1b: about 8 hours on a T4**, estimated from the times recorded in E1's
files: 4.8 for the 15 continued runs (2 minutes of training and 15 to 18 of
evaluation each, one test source more than in E1), 1.8 for the short-walk
control, 1.0 for the control with fewer steps.

### Manhattan pilot and the known-position check

`mp.ipynb` trains the four pilot models of `SPEC_MANHATTAN.md` (done). Measured
on a Kaggle T4: 16 to 22 minutes of training and about 50 to 70 of evaluation per
model, so about 5 hours. If only the first
two runs exist from an earlier session, run it again with the same runs folder:
it adds the missing runs and the `known_position` metric.

`e1k.ipynb` trains nothing. It adds `known_position` and `diagnose` (SPEC.md,
section 24) to six E1b runs and keeps what is already there, so it must
run where E1b's checkpoints are: the same Google Drive, or Kaggle with E1b's
output attached. The list it prints first must show those runs as `done`.

`e1p.ipynb` trains E1b's three `safe-noisy` models again with the position given
at every step. It needs no earlier runs, so it works on a fresh Kaggle or Colab
session. About 2 hours on a T4 (estimate, from the grid timings above).

### Running E1b

Run `e1b.ipynb` where E1's runs are: on Colab with the same Google Drive, or on
Kaggle with E1's output attached as an input. Look at the list printed before
training starts. The 15 continued runs must say `continues e1_...`. If they say
`new (e1_... not found)`, stop: the notebook does not see E1's checkpoints and
would train everything from the start, which gives the same models but takes
about 5 hours more.

The runs of one seed come together, so a partial result is usable: after 6 runs
there is one seed of every comparison. The three `mixed-absorbing` runs come
last and can be skipped.

**Step budget.** In the pilot the validation loss stopped falling near step
10,000 of 30,000, so the budget is enough for `mixed`. The other mixes are
unverified: section 6 says how to read the log and how to train longer. The
loss has occasional spikes (1.33 against 1.30 at one evaluation), so check
that a run's last logged value is in line with the ones before it.

## 2. Get the code onto the platform

The notebooks clone the code from the public repository
<https://github.com/mehdievaltimes/world-model-of-safety> (`REPO_URL` in their first cell). That needs internet access in the
session and nothing else. The notebook always takes the latest commit of
`main`, so push before you run; set `REPO_REF` to a commit to pin it.

Without internet access (a Kaggle notebook with Internet off), upload the
code instead. On your machine:

```bash
python scripts/pack_code.py
```

This writes `dist/safeworld_code.zip` (code and configs, no outputs). Upload
it as described per platform below; the notebook uses it when the clone
fails.

## 3. Pilot first (about 15 minutes)

1. Open `e1.ipynb` on the platform, set `SMOKE = True` in the first cell and
   run all cells. This is the whole pipeline on a tiny world in a few
   minutes, CPU is enough. It should end with a table and the name of a zip.
   Its numbers mean nothing.
2. Set `SMOKE = False` and `ONLY = ["e1_mixed_s0"]`, switch the GPU on, run
   all. This is one real run. From its output note the `steps/s` and the last
   `gap` (section 6). Then set `ONLY = []` and run the rest.

## 4. Kaggle

1. **Notebook.** Create → New Notebook → File → Import Notebook → upload
   `notebooks/e1.ipynb` (or use the GitHub tab of that dialog).
2. **Settings** (right-hand panel): Accelerator → a GPU (one is used).
   Internet → on, so that the code can be cloned.
3. **Only if Internet stays off:** Datasets → New Dataset → upload
   `safeworld_code.zip`, any name (Kaggle may unpack the zip; that is fine),
   then Add Input → that dataset.
4. **Run.** For a long run use Save Version → Save & Run All, which runs in
   the background without the browser. For the pilot, run the cells
   interactively.
5. **Collect.** When the version has finished, its Output holds
   `safeworld_results_e1.zip` and the folder `runs/`. Download the zip.

**If the session ends before everything is done:** `MAX_HOURS` (first cell,
default 8) makes the notebook stop cleanly before the platform's limit, so
the zip is still written. To continue, open the notebook, Add Input →
Notebook Output Files → this notebook's previous version, and run it again.
The script copies the earlier `runs/` from that input and carries on.
In an interactive session with Persistence set to Files, running the cells
again is enough.

**E1b continues E1's runs, and E2 to E5 reuse E1b's.** Add the earlier
notebook's output as an input to the later one, the same way. Without it the
later notebook simply trains the runs it needs itself.

## 5. Colab

1. **Notebook.** Open it straight from GitHub:
   <https://colab.research.google.com/github/mehdievaltimes/world-model-of-safety/blob/main/notebooks/e1.ipynb> (`e2.ipynb` … `e5.ipynb` likewise). Runtime → Change
   runtime type → a GPU. Changes you make there (`SMOKE`, `ONLY`) stay in
   your session; use File → Save a copy in Drive to keep them.
2. **Run all.** Allow access to Google Drive when asked. Runs go to
   `MyDrive/safeworld/runs/`, so they survive a disconnect.
3. **Collect.** The zip is `MyDrive/safeworld/safeworld_results_e1.zip`.

**Keep the computer awake.** Colab stops updating, and may disconnect, when
the computer with the browser tab goes to sleep; in the pilot that happened
twice. Keep it awake with the lid open for the whole session, or use Kaggle's
Save & Run All, which does not need the browser.

**If the session disconnects:** reconnect and Run all again. Finished runs
are skipped and the interrupted one continues from its last checkpoint (at
most 5 minutes of training are lost). Answer the Google Drive prompt within
about a minute. If the mount fails or you decline it, a real run stops with a
message; run all again. (Without Drive a run would restart from step 0 in
`/content/runs`, which does not survive. `REQUIRE_DRIVE = False` in the first
cell allows that anyway; smoke runs never need Drive.)

All experiments share `MyDrive/safeworld/runs/`, so E1b finds E1's runs and
E2 to E5 find E1b's there without any extra step.

## 6. Reading the training output

One line per 1,000 steps:

```
step  12000/30000  val loss 1.3712 (oracle 1.3430, gap +0.0282)  valid top-1 0.998  41.3 steps/s
```

- `val loss` is the loss per token on held-out origin–goal pairs, without the
  goal token. `oracle` is the same for the oracle of that data mix. For
  `safe-optimal` and `safe-noisy` the oracle is the data's exact policy, so
  the gap cannot go below 0. For the random-walk mixes the oracle is an
  approximation and a trained model can end slightly below it.
- `valid top-1` is the share of the model's top predictions that are valid
  moves in its own language, on 200 held-out sequences.
- Over the last 3,000 steps the learning rate falls to 0 and the gap should
  settle at its lowest level. If it is still falling clearly when that phase
  begins, tell me: the number of steps is too small.
- A run directory only accepts the config it was started with (logging
  settings may change). A finished run cannot be trained longer, because its
  learning rate has already gone to 0. To try other settings, change the config
  files, which gives the runs new names.

## 7. Bring the results back

1. Download `safeworld_results_<experiment>.zip`. It holds, per run: the
   config, `meta.json` (seed, commit, device, parameter count), the training
   log and every metric file. No checkpoints. A few megabytes.
2. Unzip it into `returned/` in this repository, so that you get
   `returned/e1_mixed_s0/config.json` and so on. Several experiments can
   share the folder.
3. Check that it reads:

   ```bash
   python analysis/summarize.py returned --experiment e1
   ```

   It prints a table per condition and writes `out/analysis/e1/` (table,
   CSV, training curves). It works on a partial set of runs.
   The figures and tables of [REPORT.md](REPORT.md) come from
   `python analysis/e1_report.py returned --update REPORT.md`, and for E1b
   with `--experiment e1b`.
4. Tell me the results are in `returned/`.

Keep the `runs/` folder on the platform until the project is over: E1b goes on
from E1's checkpoints, E4 starts from E1b's, and a metric added later can be computed from the
saved checkpoints without retraining.

## 8. What was and was not tested

- Tested on a laptop CPU: every notebook, top to bottom, in smoke mode
  (`python scripts/run_notebook.py notebooks/e1.ipynb --smoke`); stopping and
  resuming a run, including after a simulated crash; finding the code from an
  uploaded zip and from an unpacked folder; importing an earlier output
  folder; packing and re-reading results.
- Tested on Colab (T4, mixed precision): the E1 notebook in smoke mode and in
  full.
- Tested on CPU only: continuing a run in a new directory (E1b), including
  that E1's 15 real configs are accepted. E1's real checkpoints are on Google
  Drive and were not available for a test.
- Not tested: Kaggle and the widths of E3. The 512-wide model at batch 256 should fit a 16 GB
  GPU but that is an estimate.

## 9. If something goes wrong

| Message | Meaning and fix |
|---|---|
| `Code not found` | The clone of `REPO_URL` failed and no uploaded `safeworld_code.zip` was found. Turn internet access on, or see section 2. |
| `no GPU: switch the notebook's accelerator` | The run would take hours on CPU. Turn the GPU on and run again. |
| `was started with a different config` | The run directory belongs to another version of that config (or a smoke run). Use a fresh runs folder, or delete that run's directory yourself. |
| `starts from e1b_mixed_s0, but ... does not exist yet` | Only when running a fine-tuning run by itself. Run the whole E4 notebook, which trains the first stage. |
| CUDA out of memory | Most likely E3 at width 512. Tell me; the batch size is part of the config and should change for all widths together. |
| `Stopped at the time limit` | Normal. Run again to continue. |
