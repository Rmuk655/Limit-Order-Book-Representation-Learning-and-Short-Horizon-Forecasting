#!/bin/bash
# TransLOB runs on a GPU machine without SLURM: one worker per GPU slot, run i goes to slot i mod #slots.
#   mkdir -p logs && nohup bash scripts/run_translob.sh > logs/translob_driver.log 2>&1 &
# Options (environment variables):
#   GPUS="0 2"   GPUs to use (default: every GPU with < FREE_MB MiB in use)
#   PER_GPU=3    runs at once per GPU (default 3; TransLOB is small)
#   PY=...       Python interpreter (default: .venv/bin/python if present, else python3)
# Finished runs are skipped, so starting it again only redoes runs that failed.
set -uo pipefail
cd "$(dirname "$0")/.."
PY="${PY:-$( [ -x .venv/bin/python ] && echo .venv/bin/python || echo python3 )}"
python() { "$PY" "$@"; }
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4

FREE_MB="${FREE_MB:-2000}"
GPUS="${GPUS:-$(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits \
                 | awk -F', ' -v m="$FREE_MB" '$2 < m {printf "%s ", $1}')}"
PER_GPU="${PER_GPU:-3}"
[ -z "$GPUS" ] && { echo "no free GPU (all use >= ${FREE_MB} MiB); set GPUS=... to choose"; exit 1; }

N=$(python scripts/train_translob.py --list | wc -l)
mkdir -p logs
slots=()
for g in $GPUS; do for _ in $(seq 1 "$PER_GPU"); do slots+=("$g"); done; done
S=${#slots[@]}
echo "$(date)  $N TransLOB runs on GPU slots: ${slots[*]}"

for s in $(seq 0 $((S - 1))); do
  (
    for i in $(seq "$s" "$S" $((N - 1))); do
      log="logs/translob_run${i}.log"
      echo "$(date)  GPU ${slots[$s]}  start run $i  -> $log"
      if CUDA_VISIBLE_DEVICES=${slots[$s]} python scripts/train_translob.py --index "$i" > "$log" 2>&1; then
        echo "$(date)  run $i done"
      else
        echo "$(date)  run $i FAILED (see $log)"
      fi
    done
  ) &
done
wait
python scripts/train_translob.py --summarize > logs/translob_summary.txt 2>&1
echo "$(date)  all done; summary in logs/translob_summary.txt"
