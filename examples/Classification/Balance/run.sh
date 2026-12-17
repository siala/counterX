#!/usr/bin/env bash
set -euo pipefail

script_dir=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
project_dir=$(cd "$script_dir/../../.." && pwd)

# Use nn2 in place, with counterX's virtualenv and CP Optimizer.
nn2_dir=${NN2_ROOT:-"$HOME/git/nn2"}
if [[ ! -f "$nn2_dir/lib/experiment.py" ]]; then
    echo "nn2 not found: $nn2_dir/lib/experiment.py (set NN2_ROOT)" >&2
    exit 1
fi

clean_path=
IFS=: read -ra path_entries <<< "$PATH"
for entry in "${path_entries[@]}"; do
    [[ -f "$entry/../pyvenv.cfg" ]] || clean_path+=${clean_path:+:}$entry
done
PATH=$clean_path
source "$project_dir/.venv/bin/activate"

python=${PYTHON:-python}
status=0
for key in "$script_dir"/*.key; do
    key_name=${key##*/}
    log="$script_dir/out_${key_name%.key}.log"
    echo "Training ${key_name%.key}: $log"
    if ! "$python" -B "$nn2_dir/lib/experiment.py" --key "$key" "$@" > "$log" 2>&1; then
        echo "Training failed for $key_name; see $log" >&2
        status=1
    fi
done
exit "$status"
