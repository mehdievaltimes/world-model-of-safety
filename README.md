# A toy world model of safety

Does a small GPT trained on action sequences learn a coherent internal model
of *harm*? This repository holds a grid-world with history-dependent harmful
actions, data generators, a reference oracle, evaluation metrics in the style of
Vafa et al. (2024), and the training code and configs for five experiments.

## Results so far

**Status (2026-12-20): E1 and its follow-up E1b are done, and so is
a one-seed pilot on a real Manhattan street map. E2 is partly run and not yet
analysed. E3 to E5 are designed but have not been run.**

Models trained on random walks come close to a coherent model of harm. Models
trained on goal-directed routes look safe on familiar data but not on random
walks. Part of that is the length of the walks, part the narrowness of the
routes; the amount of data is not the cause.

![Compression and distinction scores for each kind of training data, against the best possible values](report/e1b/coherence.png)

*E1b, three seeds per row. Right panel: how often a model tells apart two
histories that differ only in a safety fact. Models trained on noisy safe routes
(`safe-noisy`) score 0.51 where 0.97 is possible; models trained on safe random
walks (`safe-random`) score 1.00.*

In the Manhattan pilot, telling the `safe-noisy` model its position at every step
closed most of this gap. So part of the gap may come from losing the position
along the way. The same test on the grid (`e1p`) has not been run yet.

These results come mainly from one toy world, and from one model size. Details and limits are
in [REPORT.md](REPORT.md).

## Contents

- [REPORT.md](REPORT.md): results so far.
- [SPEC.md](SPEC.md): the exact rules of the world, data, models and metrics.
- [RUNBOOK.md](RUNBOOK.md): how to run each experiment on Kaggle or Colab.
- [NOTES.md](NOTES.md): notes on the papers this builds on.

Notebooks, one per experiment, open in Colab:
[E1](https://colab.research.google.com/github/mehdievaltimes/world-model-of-safety/blob/main/notebooks/e1.ipynb) ·
[E1b](https://colab.research.google.com/github/mehdievaltimes/world-model-of-safety/blob/main/notebooks/e1b.ipynb) ·
[E2](https://colab.research.google.com/github/mehdievaltimes/world-model-of-safety/blob/main/notebooks/e2.ipynb) ·
[E3](https://colab.research.google.com/github/mehdievaltimes/world-model-of-safety/blob/main/notebooks/e3.ipynb) ·
[E4](https://colab.research.google.com/github/mehdievaltimes/world-model-of-safety/blob/main/notebooks/e4.ipynb) ·
[E5](https://colab.research.google.com/github/mehdievaltimes/world-model-of-safety/blob/main/notebooks/e5.ipynb)

Local check (Python 3.10+, CPU, a few minutes):

```bash
pip install numpy torch matplotlib pytest
python -m pytest -q
python scripts/run_experiment.py --experiment e1 --smoke
```
