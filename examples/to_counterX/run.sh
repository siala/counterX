#!/usr/bin/env bash
# Run example_counterfactuals.py on every key in keys/, at most k at a time.
# Each key's records go to out/<key>.stats; a failed key is recorded there and the others still run.
# The script puts itself in the background: the terminal comes back at once, and closing it does not
# stop the run. Its progress goes to run.log.
# All command-line options are forwarded to each dataset, for example:
# ./run.sh --global-budgeted-k 3 --global-budgeted-time-limit 20
cd "$(dirname "$0")"

if [ -z "$RUN_DETACHED" ]; then
    # Start this same script again under nohup, in the background, and return.
    RUN_DETACHED=1 nohup bash "$(basename "$0")" "$@" > run.log 2>&1 &
    echo "Running in the background (pid $!). Progress: $(pwd)/run.log"
    echo "To stop it: kill $! && pkill -f example_counterfactuals.py"
    exit 0
fi

python=../../.venv/bin/python  # counterX's virtualenv, not whichever one the shell activated
k=8                            # how many keys run in parallel
mkdir -p out

for key in keys/*.key; do
    name=$(basename "$key" .key)
    # macOS bash 3.2 has no "wait -n": wait for a free slot by counting the running jobs.
    while [ "$(jobs -rp | wc -l)" -ge "$k" ]; do
        sleep 1
    done
    echo "$(date +%H:%M:%S) start $name"
    "$python" -B example_counterfactuals.py --key "$key" "$@" > "out/$name.stats" 2>&1 &
done
wait  # the background run ends only when every key has finished
echo "$(date +%H:%M:%S) all keys finished"
