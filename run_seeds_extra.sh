#!/usr/bin/env bash
# Extra (third) seeds, queued behind run_seeds.sh. Run from ~/lob:
#   nohup bash run_seeds_extra.sh > logs/run_seeds_extra.log 2>&1 &
# Waits until run_seeds.sh finishes stage 1, then fills free slots only: never more than MAXJOBS
# of my python jobs at once (GPUs 0 and 1 only, 2 threads per job, niced).
set -u
cd "$(dirname "$0")"
mkdir -p logs results/seeds_extra
R=results/seeds_extra
MAXJOBS=6; GPUS=(0 1); n=0
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 PYTHONPATH="$PWD/src:${PYTHONPATH:-}"
P="nice -n 10 python3"
PAT='python3 (reproduce_setup2|run_q2_fi2010|run_rq3|run_class_balance|lobster_transfer_combined|visualize_all_attributions)'

echo "[$(date +%T)] waiting for run_seeds.sh stage 1"
until grep -q "stage 1 done" logs/run_seeds.log 2>/dev/null; do sleep 60; done

running () { pgrep -u "$USER" -f "$PAT" | wc -l; }
launch () {  # $1=job name  $2=command string
  while [ "$(running)" -ge "$MAXJOBS" ]; do sleep 20; done
  local gpu=${GPUS[$((n % ${#GPUS[@]}))]}; n=$((n+1))
  ( export CUDA_VISIBLE_DEVICES=$gpu
    echo "[$(date +%T)] start $1 on gpu$gpu"
    eval "$2"; rc=$?
    echo "[$(date +%T)] end $1 (exit $rc)" ) > logs/$1.log 2>&1 &
  echo "[$(date +%T)] launched $1 gpu$gpu"
  sleep 20   # let the process appear in pgrep before the next check
}

B="cd deeplob_captum_bundle &&"
for h in 10 20 50; do
  launch setup2_s126_h$h "$B $P reproduce_setup2.py --seed 126 --horizons $h --data-dir ../data/processed --out-dir ../$R/setup2_s126_h$h"
done
launch q2_s126 "$B $P run_q2_fi2010.py --seed 126 --data-dir ../data/processed --out-dir ../$R/q2_fi2010_s126"
s=1237
launch released_s$s "$P run_rq3_released_horizon_local.py --seeds $s --out-dir $R/released_horizon_s$s"
launch horizonk_s$s "$P run_rq3_horizon_local.py --seed $s --horizon 50 --k-values 5 10 20 50 --out-dir $R/horizon_k_s$s"
launch threshold_s$s "$P run_rq3_local.py --seed $s --norm train --out-dir $R/threshold_q_s$s"
launch threshold_h10rel_s$s "$P run_rq3_local.py --seed $s --norm released --horizon 10 --out-dir $R/threshold_q_h10_released_s$s"
launch classbal_s$s "$P run_class_balance_sensitivity.py --condition all --seed $s --out-dir $R/class_balance_s$s"

# stage 2: wait for the three setup2 horizons, merge, then lobster + captum
while pgrep -u "$USER" -f 'reproduce_setup2.py --seed 126' > /dev/null; do sleep 30; done
mkdir -p $R/setup2_s126
for h in 10 20 50; do cp -r $R/setup2_s126_h$h/. $R/setup2_s126/ 2>/dev/null; done
launch lobster_s45 "$B $P lobster_transfer_combined.py --seed 45 --data-dir ../data/raw/lobster --checkpoint-dir ../$R/setup2_s126 --source-train-file ../data/processed/Train_Dst_NoAuction_DecPre_CF_7.npy --out-dir ../$R/lobster_s45"
launch captum_s126 "$B $P visualize_all_attributions.py --data-dir ../data/processed --checkpoint-dir ../$R/setup2_s126 --out-dir ../$R/captum_s126"
wait
echo "EXTRA ALL DONE"
