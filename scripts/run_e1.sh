#!/usr/bin/env bash
# Preliminary experiment queue (midterm): E1 baselines + E2 level ablation on FI-2010.
# Reduced budget (10 epochs, patience 3) so it fits on a laptop GPU in ~5 h.
set -e
cd "$(dirname "$0")/.."
CFG=configs/fi2010_deeplob.yaml
B="epochs=10 patience=3"

python scripts/baselines.py
python scripts/train.py --config $CFG --set $B model=deeplob horizon=10
python scripts/train.py --config $CFG --set $B model=lstm    horizon=10
python scripts/train.py --config $CFG --set $B model=mlp     horizon=10
python scripts/train.py --config $CFG --set $B model=deeplob horizon=50
python scripts/train.py --config $CFG --set $B model=deeplob horizon=100
for L in 1 2 5; do
  python scripts/train.py --config $CFG --set $B model=deeplob horizon=10 levels=$L
done
