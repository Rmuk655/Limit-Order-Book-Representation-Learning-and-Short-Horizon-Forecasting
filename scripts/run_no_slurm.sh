#!/bin/bash
# Run the CNN experiment runs on a GPU machine without SLURM: one worker per GPU slot, each works through
# its share of the runs (run i goes to slot i mod #slots). Survives logout when started with nohup:
#   mkdir -p logs && nohup bash scripts/run_no_slurm.sh > logs/driver.log 2>&1 &
# Options (environment variables):
#   GPUS="0 2"        GPUs to use (default: every GPU with < FREE_MB MiB in use)
#   PER_GPU=2         runs at once per GPU (default 1)
#   EXPS="e7"         experiments (default: e5 e6b e7)
# Finished runs are skipped, so starting it again only redoes runs that failed.
set -uo pipefail
cd "$(dirname "$0")/.."
source .venv/bin/activate

EXPS="${EXPS:-e5 e6b e7}"
FREE_MB="${FREE_MB:-2000}"
GPUS="${GPUS:-$(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits \
                 | awk -F', ' -v m="$FREE_MB" '$2 < m {printf "%s ", $1}')}"
PER_GPU="${PER_GPU:-1}"
[ -z "$GPUS" ] && { echo "no free GPU (all use >= ${FREE_MB} MiB); set GPUS=... to choose"; exit 1; }

N=$(python scripts/run_cnn_experiments.py --exp $EXPS --list | tail -1 | awk '{print $1}')
tag=$(echo $EXPS | tr ' ' '-')
mkdir -p logs
slots=()
for g in $GPUS; do for _ in $(seq 1 "$PER_GPU"); do slots+=("$g"); done; done
S=${#slots[@]}
echo "$(date)  $N runs ($EXPS) on GPU slots: ${slots[*]}"

for s in $(seq 0 $((S - 1))); do
  (
    for i in $(seq "$s" "$S" $((N - 1))); do
      log="logs/${tag}_run${i}.log"
      echo "$(date)  GPU ${slots[$s]}  start run $i  -> $log"
      if CUDA_VISIBLE_DEVICES=${slots[$s]} python scripts/run_cnn_experiments.py --exp $EXPS --index "$i" > "$log" 2>&1; then
        echo "$(date)  run $i done"
      else
        echo "$(date)  run $i FAILED (see $log)"
      fi
    done
  ) &
done
wait
python scripts/run_cnn_experiments.py --exp $EXPS --summarize > logs/summary.txt 2>&1
echo "$(date)  all done; summary in logs/summary.txt"
