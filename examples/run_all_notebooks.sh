#!/usr/bin/env bash
set -euo pipefail

# Maximum concurrent notebooks. Edit 8 here, or run with K=4 ./run_all_notebooks.sh.
K="${K:-8}"

# Run from any directory. Override PYTHON or NN2_ROOT if needed.
examples_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
project_root="$(cd -- "$examples_dir/.." && pwd)"
export NN2_ROOT="${NN2_ROOT:-"$project_root/../nn2"}"
python_bin="${PYTHON:-python}"

dry_run=false
case "${1:-}" in
  --dry-run) dry_run=true ;;
  -h|--help)
    printf 'Usage: %s [--dry-run]\n' "$0"
    printf 'Launches examples/*/*.ipynb alphabetically, with up to K notebooks in parallel (default 8).\n'
    printf 'Set K=4 to change concurrency. Outputs are saved in place.\n'
    printf 'On failure, stops launching new notebooks and waits for active notebooks to finish.\n'
    printf 'Defaults to python from PATH; override the interpreter with PYTHON.\n'
    printf 'Set NN2_ROOT to override the nn2 checkout location (default ../nn2).\n'
    exit 0
    ;;
  '') ;;
  *) printf 'Unknown argument: %s\n' "$1" >&2; exit 2 ;;
esac
if (( $# > 1 )); then
  printf 'Expected at most one argument. Use --help for usage.\n' >&2
  exit 2
fi

if [[ ! "$K" =~ ^[1-9][0-9]*$ ]]; then
  printf 'K must be a positive integer; got: %s\n' "$K" >&2
  exit 2
fi

export LC_ALL=C
shopt -s nullglob
notebooks=("$examples_dir"/*/*.ipynb)
if (( ${#notebooks[@]} == 0 )); then
  printf 'No notebooks found under %s.\n' "$examples_dir" >&2
  exit 1
fi

if [[ "$dry_run" == false ]]; then
  if ! python_bin="$(command -v "$python_bin")"; then
    printf 'Python not found. Set PYTHON to the interpreter with the notebook dependencies.\n' >&2
    exit 1
  fi
  python_bin="$(cd -- "$(dirname -- "$python_bin")" && pwd)/$(basename -- "$python_bin")"
  if [[ ! -f "$NN2_ROOT/lib/solver.py" ]]; then
    printf 'Missing %s/lib/solver.py. Set NN2_ROOT to the nn2 checkout.\n' "$NN2_ROOT" >&2
    exit 1
  fi
  export NN2_ROOT="$(cd -- "$NN2_ROOT" && pwd)"
  # The python3 kernelspec uses `python`; keep it in the chosen environment.
  export PATH="$(dirname -- "$python_bin"):$PATH"
  "$python_bin" -c 'import nbconvert, ipykernel'
fi

if [[ "$dry_run" == true ]]; then
  for index in "${!notebooks[@]}"; do
    notebook="${notebooks[$index]}"
    printf '[%d/%d] %s\n' "$((index + 1))" "${#notebooks[@]}" "${notebook#"$examples_dir/"}"
  done
  printf '\nDry run: %d notebooks, up to %s in parallel; nothing executed.\n' "${#notebooks[@]}" "$K"
  exit 0
fi

# Python's subprocess scheduler also works with macOS's Bash 3.2 (no wait -n).
exec "$python_bin" - "$K" "${notebooks[@]}" <<'PY'
import signal
import subprocess
import sys
import time
from pathlib import Path

parallelism = int(sys.argv[1])
notebooks = sys.argv[2:]
# Full-dataset cells can exceed Jupyter's default timeout. Solver limits
# remain controlled by each notebook and its <dataset>.key.
command = [
    sys.executable, "-m", "nbconvert", "--execute", "--to", "notebook", "--inplace",
    "--ExecutePreprocessor.kernel_name=python3", "--ExecutePreprocessor.timeout=-1",
]
active = {}
next_index = 0
failure_status = 0
completed = 0
print(f"Running {len(notebooks)} notebooks with K={parallelism}.", flush=True)

try:
    while active or next_index < len(notebooks):
        # Reap all completed jobs before deciding whether to launch more.
        for process, name in list(active.items()):
            status = process.poll()
            if status is None:
                continue
            del active[process]
            if status:
                failure_status = failure_status or (status if status > 0 else 128 - status)
                print(f"Failed: {name} (exit {status}). No more notebooks will be launched.",
                      file=sys.stderr, flush=True)
            else:
                completed += 1
                print(f"Completed: {name}", flush=True)

        if failure_status:
            if not active:
                break
        else:
            while len(active) < parallelism and next_index < len(notebooks):
                notebook = notebooks[next_index]
                name = str(Path(notebook).relative_to(Path(notebook).parents[1]))
                print(f"[{next_index + 1}/{len(notebooks)}] Starting: {name}", flush=True)
                try:
                    process = subprocess.Popen([*command, notebook])
                except OSError as error:
                    failure_status = 1
                    print(f"Could not start {name}: {error}", file=sys.stderr, flush=True)
                    break
                active[process] = name
                next_index += 1
        if active:
            time.sleep(0.1)
except KeyboardInterrupt:
    print("Interrupted; stopping active notebooks.", file=sys.stderr, flush=True)
    for process in active:
        if process.poll() is None:
            process.send_signal(signal.SIGINT)
    for process in active:
        try:
            process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()
    sys.exit(130)

if failure_status:
    print(f"Batch stopped: {completed}/{len(notebooks)} notebooks completed successfully.",
          file=sys.stderr, flush=True)
    sys.exit(failure_status)
print(f"Successfully executed all {completed} notebooks.", flush=True)
PY
