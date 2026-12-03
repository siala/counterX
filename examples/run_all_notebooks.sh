#!/usr/bin/env bash
set -euo pipefail

# Run from any directory. Override PYTHON or NN2_ROOT if needed.
examples_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
project_root="$(cd -- "$examples_dir/.." && pwd)"
export NN2_ROOT="${NN2_ROOT:-"$project_root/../nn2"}"
python_bin="${PYTHON:-"$NN2_ROOT/.venv/bin/python"}"

dry_run=false
case "${1:-}" in
  --dry-run) dry_run=true ;;
  -h|--help)
    printf 'Usage: %s [--dry-run]\n' "$0"
    printf 'Runs examples/*/*.ipynb alphabetically, saves outputs in place, and stops on failure.\n'
    printf 'Defaults to nn2/.venv/bin/python; override with PYTHON or NN2_ROOT.\n'
    exit 0
    ;;
  '') ;;
  *) printf 'Unknown argument: %s\n' "$1" >&2; exit 2 ;;
esac
if (( $# > 1 )); then
  printf 'Expected at most one argument. Use --help for usage.\n' >&2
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

for index in "${!notebooks[@]}"; do
  notebook="${notebooks[$index]}"
  printf '\n[%d/%d] %s\n' "$((index + 1))" "${#notebooks[@]}" "${notebook#"$examples_dir/"}"
  if [[ "$dry_run" == true ]]; then
    continue
  fi
  # Full-dataset cells can exceed Jupyter's default timeout. Solver limits
  # remain controlled by the notebook and its example.key.
  if "$python_bin" -m nbconvert --execute --to notebook --inplace \
      --ExecutePreprocessor.kernel_name=python3 \
      --ExecutePreprocessor.timeout=-1 "$notebook"; then
    printf 'Completed: %s\n' "${notebook#"$examples_dir/"}"
  else
    status=$?
    printf 'Failed: %s (exit %d). Stopping.\n' "$notebook" "$status" >&2
    exit "$status"
  fi
done

if [[ "$dry_run" == true ]]; then
  printf '\nDry run: listed %d notebooks; nothing executed.\n' "${#notebooks[@]}"
else
  printf '\nSuccessfully executed all %d notebooks.\n' "${#notebooks[@]}"
fi
