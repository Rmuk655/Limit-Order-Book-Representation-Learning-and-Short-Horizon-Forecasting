#!/bin/bash
# CNN runs of experiments 5, 6b and 7: one SLURM array task = one training run (21 runs, see
#   python scripts/run_cnn_experiments.py --list).
# Submit from the repo root on the server:
#   mkdir -p logs && sbatch scripts/slurm/cnn_exp5to7.sbatch
# Only some experiments, e.g. stock transfer:  sbatch --array=0-14 --export=ALL,EXPS=e7 scripts/slurm/cnn_exp5to7.sbatch
# Checkpoints + metrics: results/cnn_experiments/<exp>/<run>/{best.pt,metrics.json}. Finished runs are skipped,
# so resubmitting the same array only redoes failed runs.
#SBATCH --job-name=cnn_e5-7
#SBATCH --array=0-20%4            # %4 = at most 4 runs at once; raise it if the server has more free GPUs
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --output=logs/%x_%A_%a.out
#SBATCH --error=logs/%x_%A_%a.err
##SBATCH --partition=gpu           # uncomment and set if the server needs a partition (check with: sinfo)

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/../..}"

# Python environment: the venv made by scripts/slurm/setup_server.sh (set VENV to use another one)
VENV="${VENV:-$PWD/.venv}"
source "$VENV/bin/activate"

EXPS="${EXPS:-e5 e6b e7}"
export PYTHONUNBUFFERED=1

echo "host $(hostname)  task ${SLURM_ARRAY_TASK_ID}  exps: $EXPS  start $(date)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true
python scripts/run_cnn_experiments.py --exp $EXPS --index "$SLURM_ARRAY_TASK_ID"
echo "done $(date)"
