#!/bin/bash
# The released models: both trained on all five conditions (training set P4 of the paper).
# Expects the caches in data/ (see train/README.md); writes runs/plane and runs/ar.
# About 3.3 h + 5.7 h on an RTX 4060 Ti.
set -e
cd "$(dirname "$0")/.."
CASES="data/U20 data/U10 data/U30 data/H0.67 data/H1.5"   # first case: reference of the checkpoint
python -u train/train_plane.py --caches $CASES --out runs/plane | tee runs_plane.log
python -u train/train_ar.py    --caches $CASES --out runs/ar --resume | tee runs_ar.log
echo "done: inflowmatch generate ... --plane runs/plane/final.pt --ar runs/ar/best.pt"
