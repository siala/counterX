#!/usr/bin/env bash
# Run example_counterfactuals.py on every key in keys/, at most k at a time.
# Each key's records go to out/<key>.stats; a failed key is recorded there and the others still run.
cd "$(dirname "$0")"
python=../../.venv/bin/python  # counterX's virtualenv, not whichever one the shell activated
k=8                            # how many keys run in parallel
mkdir -p out

for key in keys/*.key; do
    name=$(basename "$key" .key)
    # macOS bash 3.2 has no "wait -n": wait for a free slot by counting the running jobs.
    while [ "$(jobs -rp | wc -l)" -ge "$k" ]; do
        sleep 1
    done
    "$python" example_counterfactuals.py --key "$key" > "out/$name.stats" 2>&1 &
done
wait  # return only when every key has finished
