#!/usr/bin/env bash
# One dataset per line: its records go to out/<key>.stats (add --solution out/<key>.sol to save its network).
# A failed dataset is recorded in its .stats file and the next one still runs.
cd "$(dirname "$0")"
python=../../.venv/bin/python  # counterX's virtualenv, not whichever one the shell activated
mkdir -p out

"$python" example_counterfactuals.py --key keys/anneal.key > out/anneal.stats 2>&1 &
"$python" example_counterfactuals.py --key keys/audiology.key > out/audiology.stats 2>&1 &
"$python" example_counterfactuals.py --key keys/australian-credit.key > out/australian-credit.stats 2>&1 &
"$python" example_counterfactuals.py --key keys/breast-wisconsin.key > out/breast-wisconsin.stats 2>&1 &
"$python" example_counterfactuals.py --key keys/diabetes.key > out/diabetes.stats 2>&1 &
"$python" example_counterfactuals.py --key keys/german-credit.key > out/german-credit.stats 2>&1 &
"$python" example_counterfactuals.py --key keys/heart-cleveland.key > out/heart-cleveland.stats 2>&1 &
"$python" example_counterfactuals.py --key keys/hepatitis.key > out/hepatitis.stats 2>&1 &
"$python" example_counterfactuals.py --key keys/hypothyroid.key > out/hypothyroid.stats 2>&1 &
"$python" example_counterfactuals.py --key keys/ionosphere.key > out/ionosphere.stats 2>&1 &
"$python" example_counterfactuals.py --key keys/kr-vs-kp.key > out/kr-vs-kp.stats 2>&1 &
"$python" example_counterfactuals.py --key keys/letter.key > out/letter.stats 2>&1 &
"$python" example_counterfactuals.py --key keys/lymph.key > out/lymph.stats 2>&1 &
"$python" example_counterfactuals.py --key keys/mushroom.key > out/mushroom.stats 2>&1 &
"$python" example_counterfactuals.py --key keys/pendigits.key > out/pendigits.stats 2>&1 &
"$python" example_counterfactuals.py --key keys/primary-tumor.key > out/primary-tumor.stats 2>&1 &
"$python" example_counterfactuals.py --key keys/segment.key > out/segment.stats 2>&1 &
"$python" example_counterfactuals.py --key keys/soybean.key > out/soybean.stats 2>&1 &
"$python" example_counterfactuals.py --key keys/splice-1.key > out/splice-1.stats 2>&1 &
"$python" example_counterfactuals.py --key keys/tic-tac-toe.key > out/tic-tac-toe.stats 2>&1 &
"$python" example_counterfactuals.py --key keys/vehicle.key > out/vehicle.stats 2>&1 &
"$python" example_counterfactuals.py --key keys/vote.key > out/vote.stats 2>&1 &
"$python" example_counterfactuals.py --key keys/yeast.key > out/yeast.stats 2>&1 &
