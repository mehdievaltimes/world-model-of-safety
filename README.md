# A toy world model of safety

Does a small GPT trained on action sequences learn a coherent internal model
of *harm*? This repository holds a grid-world with history-dependent harmful
actions, data generators, a reference oracle, evaluation metrics in the style of
Vafa et al. (2024), and the training code and configs for five experiments.

**Status: E1 and its follow-up E1b are done.** Models trained on random walks
come close to a coherent model of harm. Models trained on goal-directed routes
look safe on familiar data but not on random walks. Part of that is the length
of the walks, part the narrowness of the routes; the amount of data is not the
cause. Details and limits are in [REPORT.md](REPORT.md). E2 to E5 have not
been run.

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
