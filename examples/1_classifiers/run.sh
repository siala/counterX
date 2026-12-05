#!/usr/bin/env bash
set -euo pipefail

script_dir=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
project_dir=$(cd "$script_dir/../.." && pwd)

# nn2 is used in place from its own checkout, not copied into counterX.
nn2_dir=${NN2_ROOT:-"$HOME/git/nn2"}
if [[ ! -f "$nn2_dir/lib/experiment.py" ]]; then
    echo "nn2 not found: $nn2_dir/lib/experiment.py (set NN2_ROOT)" >&2
    exit 1
fi

# Use only counterX's virtualenv: drop any other virtualenv from PATH (such as
# one activated by the shell profile), so nothing can fall back to it.
clean_path=
IFS=: read -ra path_entries <<< "$PATH"
for entry in "${path_entries[@]}"; do
    [[ -f "$entry/../pyvenv.cfg" ]] || clean_path+=${clean_path:+:}$entry
done
PATH=$clean_path
source "$project_dir/.venv/bin/activate"

python=${PYTHON:-python}
for key in "$script_dir"/*.key; do
    key_name=${key##*/}
    "$python" -B "$nn2_dir/lib/experiment.py" --key "$key" "$@" > "$script_dir/out_${key_name%.key}.log" 2>&1
done
