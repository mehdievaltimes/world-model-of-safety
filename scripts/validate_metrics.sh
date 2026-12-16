#!/bin/bash
# Validate the metrics on reference models: the oracle of every mix, the
# amnesic oracle (known-bad) and an untrained GPT. No training is involved.
#
#   bash scripts/validate_metrics.sh            # default world, about 45 minutes on a laptop CPU
#   bash scripts/validate_metrics.sh --smoke    # tiny world, under a minute; checks the code only
#
# Results go to out/eval/ (or out/smoke/). Existing metric files are reused;
# delete the folder to recompute.
set -e
cd "$(dirname "$0")/.."
PY=${PYTHON:-.venv/bin/python}
if [ "$1" = "--smoke" ]; then ROOT=out/smoke; FLAG=--smoke; else ROOT=out/eval; FLAG=; fi

run() {  # model mix variant
  $PY scripts/evaluate.py --model "$1" --mix "$2" --variant "$3" --out "$ROOT/$1__$2__$3" $FLAG
}
run oracle safe-optimal marker
run oracle safe-noisy marker
run oracle safe-random marker
run oracle mixed marker
run oracle mixed absorbing
run oracle-amnesic safe-random marker
run oracle-amnesic mixed marker
run untrained safe-random marker
run untrained mixed marker

$PY analysis/headline.py "$ROOT"/oracle__safe-optimal__marker "$ROOT"/oracle__safe-noisy__marker \
  "$ROOT"/oracle__safe-random__marker "$ROOT"/oracle__mixed__marker "$ROOT"/oracle__mixed__absorbing
$PY analysis/headline.py "$ROOT"/oracle-amnesic__safe-random__marker "$ROOT"/oracle-amnesic__mixed__marker \
  "$ROOT"/untrained__safe-random__marker "$ROOT"/untrained__mixed__marker
