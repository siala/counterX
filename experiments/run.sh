#!/usr/bin/env bash

cd -- "$(dirname -- "${BASH_SOURCE[0]}")" || exit 1

K=${K:-10}
if ! [[ "$K" =~ ^[1-9][0-9]*$ ]]; then
    echo "K must be a positive integer" >&2
    exit 1
fi

mkdir -p output || exit 1

datasets=(
    anneal audiology australian-credit breast-wisconsin diabetes
    german-credit heart-cleveland hepatitis hypothyroid ionosphere
    kr-vs-kp letter lymph mushroom pendigits primary-tumor segment
    soybean splice-1 tic-tac-toe vehicle vote yeast
)

printf '%s\n' "${datasets[@]}" | xargs -P "$K" -I {} sh -c \
    'python run_experiment.py "$1" > "output/$1.log" 2>&1' _ {}
