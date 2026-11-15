#!/usr/bin/env bash
# Multi-seed reruns on the institute server. Run from ~/lob:
#   nohup bash run_seeds.sh > logs/run_seeds.log 2>&1 &
# Rules respected: GPUs 0 and 1 only, at most NSLOT jobs at once, 2 CPU threads per job, niced.
# Jobs start in listed order (longest first) as soon as a slot frees up; each job logs to logs/<name>.log.
set -u
cd "$(dirname "$0")"
mkdir -p logs results/seeds
R=results/seeds
GPUS=(0 1); PER_GPU=3; NSLOT=$(( ${#GPUS[@]} * PER_GPU ))
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 PYTHONPATH="$PWD/src:${PYTHONPATH:-}"
P="nice -n 10 python3"
declare -a pid

launch () {  # $1=job name  $2=command string
  while true; do
    for i in $(seq 0 $((NSLOT-1))); do
      if [ -z "${pid[$i]:-}" ] || ! kill -0 "${pid[$i]}" 2>/dev/null; then
        local gpu=${GPUS[$((i % ${#GPUS[@]}))]}
        ( export CUDA_VISIBLE_DEVICES=$gpu
          echo "[$(date +%T)] start $1 on gpu$gpu"
          eval "$2"; rc=$?
          echo "[$(date +%T)] end $1 (exit $rc)" ) > logs/$1.log 2>&1 &
        pid[$i]=$!
        echo "[$(date +%T)] launched $1 -> slot $i gpu$gpu"
        return
      fi
    done
    sleep 10
  done
}

B="cd deeplob_captum_bundle &&"
# ---- stage 1: independent jobs, longest first ----
for s in 124 125; do for h in 10 20 50; do
  launch setup2_s${s}_h$h "$B $P reproduce_setup2.py --seed $s --horizons $h --data-dir ../data/processed --out-dir ../$R/setup2_s${s}_h$h"
done; done
for s in 124 125; do
  launch q2_s$s "$B $P run_q2_fi2010.py --seed $s --data-dir ../data/processed --out-dir ../$R/q2_fi2010_s$s"
done
for s in 1235 1236; do
  launch released_s$s "$P run_rq3_released_horizon_local.py --seeds $s --out-dir $R/released_horizon_s$s"
  launch horizonk_s$s "$P run_rq3_horizon_local.py --seed $s --horizon 50 --k-values 5 10 20 50 --out-dir $R/horizon_k_s$s"
  launch threshold_s$s "$P run_rq3_local.py --seed $s --norm train --out-dir $R/threshold_q_s$s"
  launch threshold_h10rel_s$s "$P run_rq3_local.py --seed $s --norm released --horizon 10 --out-dir $R/threshold_q_h10_released_s$s"
  launch classbal_s$s "$P run_class_balance_sensitivity.py --condition all --seed $s --out-dir $R/class_balance_s$s"
done
wait
echo "[$(date +%T)] stage 1 done"

# ---- stage 2: needs the setup2 checkpoints (merge the per-horizon dirs first) ----
for s in 124 125; do
  mkdir -p $R/setup2_s$s
  for h in 10 20 50; do cp -r $R/setup2_s${s}_h$h/. $R/setup2_s$s/ 2>/dev/null; done
done
launch lobster_s43 "$B $P lobster_transfer_combined.py --seed 43 --data-dir ../data/raw/lobster --checkpoint-dir ../$R/setup2_s124 --source-train-file ../data/processed/Train_Dst_NoAuction_DecPre_CF_7.npy --out-dir ../$R/lobster_s43"
launch lobster_s44 "$B $P lobster_transfer_combined.py --seed 44 --data-dir ../data/raw/lobster --checkpoint-dir ../$R/setup2_s125 --source-train-file ../data/processed/Train_Dst_NoAuction_DecPre_CF_7.npy --out-dir ../$R/lobster_s44"
launch captum_s124 "$B $P visualize_all_attributions.py --data-dir ../data/processed --checkpoint-dir ../$R/setup2_s124 --out-dir ../$R/captum_s124"
launch captum_s125 "$B $P visualize_all_attributions.py --data-dir ../data/processed --checkpoint-dir ../$R/setup2_s125 --out-dir ../$R/captum_s125"
wait
echo "ALL DONE"
