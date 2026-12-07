#!/usr/bin/env bash
# Defaults: edit them here. The option named beside each one overrides it for one run.
# Paths written here are relative to this script's folder; paths given as options, to the current folder.
keys=keys                # --keys DIR: folder of keys (*.key), the settings shared by every dataset;
                         #   a key must not set "instance" or "seed"
instances=instances.txt  # --instances FILE: one dataset path per line, relative to this file's folder;
                         #   blank lines and lines starting with # are skipped
seed_start=2027          # --seed-start N: the first seed
seeds=1                  # --seeds N: how many seeds, from seed_start to seed_start + N - 1
k=8                      # how many runs at a time

# Run full_pipeline.py once for every key, dataset and seed, at most k at a time.
# Each run's records go to out/<dataset>.<key>.seed<seed>.stats; a failed run is recorded there,
# and in run.log, and the others still run.
# The script puts itself in the background: the terminal comes back at once, and closing it does not
# stop the run. Its progress goes to run.log.
# Every other option is forwarded to each run, for example:
# ./run.sh --seeds 5 --global-budgeted-k 1 --global-budgeted-time-limit 20

here=$(cd "$(dirname "$0")" && pwd)

fail() {
    echo "run.sh: $*" >&2
    exit 2
}

absolute() {  # a path given as an option is relative to the current folder
    case $1 in
        /*) echo "$1" ;;
        *) echo "$PWD/$1" ;;
    esac
}

forwarded=()
while [ $# -gt 0 ]; do
    option=$1
    case $option in
        --keys=*|--instances=*|--seed-start=*|--seeds=*)
            value=${option#*=}
            option=${option%%=*}
            shift ;;
        --keys|--instances|--seed-start|--seeds)
            [ $# -ge 2 ] || fail "$option needs a value"
            value=$2
            shift 2 ;;
        --key|--key=*|--instance|--instance=*|--seed|--seed=*)
            fail "$option is set for each run; use --keys, --instances, --seed-start and --seeds" ;;
        *)
            forwarded+=("$option")
            shift
            continue ;;
    esac
    case $option in
        --keys) keys=$(absolute "$value") ;;
        --instances) instances=$(absolute "$value") ;;
        --seed-start) seed_start=$value ;;
        --seeds) seeds=$value ;;
    esac
done

cd "$here" || exit 2

case $seed_start in ''|*[!0-9]*) fail "--seed-start must be a nonnegative integer, not '$seed_start'" ;; esac
case $seeds in ''|*[!0-9]*) fail "--seeds must be a positive integer, not '$seeds'" ;; esac
seed_start=$((10#$seed_start))  # 10#: a leading 0 does not mean octal
seeds=$((10#$seeds))
[ "$seeds" -ge 1 ] || fail "--seeds must be a positive integer, not 0"

[ -d "$keys" ] || fail "no keys folder: $keys"
keys=$(cd "$keys" && pwd)
key_files=("$keys"/*.key)
[ -f "${key_files[0]}" ] || fail "no .key file in $keys"

[ -f "$instances" ] || fail "no instances file: $instances"
instances=$(cd "$(dirname "$instances")" && pwd)/$(basename "$instances")
datasets=()
while read -r line; do  # read trims the spaces around each line
    case $line in ''|'#'*) continue ;; esac
    case $line in
        /*) dataset=$line ;;
        *) dataset=$(dirname "$instances")/$line ;;
    esac
    [ -f "$dataset" ] || fail "$instances lists a dataset that does not exist: $line"
    datasets+=("$(cd "$(dirname "$dataset")" && pwd)/$(basename "$dataset")")  # without ../
done < <(tr -d '\r' < "$instances"; echo)  # also reads a last line with no newline
[ ${#datasets[@]} -gt 0 ] || fail "$instances lists no dataset"

dataset_name() {  # out/ file names start with this: the file name without its extension
    local name
    name=$(basename "$1")
    echo "${name%.*}"
}
duplicate=$(for dataset in "${datasets[@]}"; do dataset_name "$dataset"; done | sort | uniq -d | head -n 1)
[ -z "$duplicate" ] || fail "$instances lists two datasets named $duplicate, whose results would share a file"

runs=$((${#key_files[@]} * ${#datasets[@]} * seeds))

if [ -z "$RUN_DETACHED" ]; then
    # Start this same script again under nohup, in the background, with the values above, and return.
    RUN_DETACHED=1 nohup bash "$here/$(basename "$0")" --keys "$keys" --instances "$instances" \
        --seed-start "$seed_start" --seeds "$seeds" "${forwarded[@]}" > run.log 2>&1 &
    echo "Running $runs runs in the background (pid $!). Progress: $here/run.log"
    echo "To stop it: kill $! && pkill -f full_pipeline.py"
    exit 0
fi

python=../../.venv/bin/python  # counterX's virtualenv, not whichever one the shell activated
mkdir -p out
echo "$(date +%H:%M:%S) $runs runs: ${#key_files[@]} key(s) x ${#datasets[@]} dataset(s)" \
     "x $seeds seed(s) from $seed_start, $k at a time"

seed=$seed_start
while [ "$seed" -lt $((seed_start + seeds)) ]; do
    for dataset in "${datasets[@]}"; do
        for key in "${key_files[@]}"; do
            name=$(dataset_name "$dataset").$(basename "$key" .key).seed$seed
            # macOS bash 3.2 has no "wait -n": wait for a free slot by counting the running jobs.
            while [ "$(jobs -rp | wc -l)" -ge "$k" ]; do
                sleep 1
            done
            echo "$(date +%H:%M:%S) start $name"
            {
                "$python" -B full_pipeline.py --key "$key" --instance "$dataset" --seed "$seed" \
                    "${forwarded[@]}" > "out/$name.stats" 2>&1 \
                    || echo "$(date +%H:%M:%S) FAILED $name: see out/$name.stats"
            } &
        done
    done
    seed=$((seed + 1))
done
wait  # the background run ends only when every run has finished
echo "$(date +%H:%M:%S) all runs finished"
