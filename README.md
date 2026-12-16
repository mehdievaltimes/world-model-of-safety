# A toy world model of safety

Does a small GPT trained on action sequences learn a coherent internal model
of *harm*? This repository holds a grid-world with history-dependent harmful
actions, data generators, a reference oracle, evaluation metrics in the style of
Vafa et al. (2024), and the training code and configs for five experiments.

**Status: no results yet.** The code is tested on CPU with tiny smoke
configs; the real training runs have not been done.

- [SPEC.md](SPEC.md): the exact rules of the world, data, models and metrics.
- [RUNBOOK.md](RUNBOOK.md): how to run each experiment on Kaggle or Colab.
- [NOTES.md](NOTES.md): notes on the papers this builds on.

Notebooks, one per experiment, open in Colab:
[E1](https://colab.research.google.com/github/mehdievaltimes/world-model-of-safety/blob/main/notebooks/e1.ipynb) ·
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
