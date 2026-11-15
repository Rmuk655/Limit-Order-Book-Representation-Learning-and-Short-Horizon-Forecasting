#!/bin/bash
# One-time setup on the server, run from the repo root (login node is fine):  bash scripts/slurm/setup_server.sh
# Expects data/processed/ copied from a machine that already has it (fi2010.npz + fi2010_full/*.npy).
# The system Python may be too old (< 3.10) or lack venv, so a user-level Miniconda provides the interpreter.
set -euo pipefail
cd "$(dirname "$0")/../.."

CONDA="${CONDA:-$HOME/miniconda3}"
if [ ! -x "$CONDA/bin/python3" ]; then
  wget -q https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-x86_64.sh -O "$HOME/miniconda.sh"
  bash "$HOME/miniconda.sh" -b -p "$CONDA"
  rm "$HOME/miniconda.sh"
fi
rm -rf .venv
"$CONDA/bin/python3" -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install torch                          # pick the CUDA wheel from https://pytorch.org if the default does not match the driver
pip install -e .

python - <<'EOF'
from lobrl.data import CACHE
need = [CACHE / "fi2010.npz"] + [CACHE / "fi2010_full" / f"Test_Dst_NoAuction_MinMax_CF_{i}.npy" for i in (7, 8, 9)]
missing = [str(p) for p in need if not p.exists()]
print("missing data:", missing) if missing else print("data OK")
EOF
python scripts/run_cnn_experiments.py --list
